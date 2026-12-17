"""Phase 3: Help Centre parser, hybrid retriever, grounded Q&A, and strict abstention."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from nushop.config import CACHE_DIR, HELP_CENTRE_DIR
from nushop.llm_client import LLMClient
from nushop.models import HelpAnswer, HelpSection


_QUERY_SYNONYMS: Dict[str, List[str]] = {
    "shipping": ["delivery", "deliver", "ship"],
    "ship": ["delivery", "deliver", "shipping"],
    "fee": ["charges", "charge", "cost", "free"],
    "fees": ["charges", "charge", "cost"],
    "cost": ["charges", "price", "fee"],
    "torn": ["damaged", "wrong", "claim"],
    "broken": ["damaged", "claim"],
    "defective": ["damaged", "wrong", "claim"],
    "refund": ["refunds", "return", "returns"],
    "exchange": ["exchanging", "size", "returns"],
    "arrive": ["delivery", "timelines", "days"],
    "cancel": ["cancelling", "dispatch"],
    "cod": ["cash", "delivery", "payment"],
}


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _expand_query_tokens(text: str) -> List[str]:
    tokens = _tokenize(text)
    expanded = list(tokens)
    for tok in tokens:
        expanded.extend(_QUERY_SYNONYMS.get(tok, []))
    return expanded


def _slugify_heading(heading: str) -> str:
    slug = heading.strip().lower()
    slug = re.sub(r"[^a-z0-9\s-]", "", slug)
    slug = re.sub(r"\s+", "-", slug).strip("-")
    return slug


def parse_help_article(path: Path) -> Tuple[Dict[str, object], List[HelpSection]]:
    """Parse markdown article with YAML frontmatter into section records."""
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"Help article missing YAML frontmatter: {path}")

    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"Invalid YAML frontmatter in {path}")

    meta = yaml.safe_load(parts[1]) or {}
    body = parts[2].strip()

    article_id = str(meta["article_id"])
    title = str(meta["title"])
    url = str(meta["url"]).rstrip("/")
    last_updated = str(meta.get("last_updated", ""))
    version = int(meta.get("version", 1))
    status = str(meta.get("status", "current")).strip().lower()
    superseded_by = meta.get("superseded_by")

    # Split on level-2 markdown headings (## ...)
    sections: List[HelpSection] = []
    heading_matches = list(re.finditer(r"^##\s+(.+)$", body, flags=re.MULTILINE))
    if not heading_matches:
        sections.append(
            HelpSection(
                article_id=article_id,
                title=title,
                url=url,
                last_updated=last_updated,
                version=version,
                status=status,
                superseded_by=str(superseded_by) if superseded_by else None,
                section_heading=title,
                anchor="",
                citation_url=url,
                content=body,
            )
        )
        return meta, sections

    for i, m in enumerate(heading_matches):
        heading = m.group(1).strip()
        start = m.end()
        end = heading_matches[i + 1].start() if i + 1 < len(heading_matches) else len(body)
        content = body[start:end].strip()
        anchor = _slugify_heading(heading)
        citation_url = f"{url}#{anchor}" if anchor else url
        sections.append(
            HelpSection(
                article_id=article_id,
                title=title,
                url=url,
                last_updated=last_updated,
                version=version,
                status=status,
                superseded_by=str(superseded_by) if superseded_by else None,
                section_heading=heading,
                anchor=anchor,
                citation_url=citation_url,
                content=content,
            )
        )
    return meta, sections


def load_current_help_sections(help_dir: Path = HELP_CENTRE_DIR) -> Tuple[List[HelpSection], List[str]]:
    """Load only status=='current' help sections and record skipped non-current article IDs."""
    current_sections: List[HelpSection] = []
    skipped_ids: List[str] = []
    for path in sorted(help_dir.glob("*.md")):
        meta, sections = parse_help_article(path)
        if str(meta.get("status", "current")).strip().lower() != "current":
            skipped_ids.append(str(meta.get("article_id", path.name)))
            continue
        current_sections.extend(sections)
    return current_sections, skipped_ids


_HELP_QA_SYSTEM_PROMPT = """You are NuShop's Help Desk assistant. Answer the shopper's question using ONLY the provided Help Centre sections.

Rules:
1. Do NOT invent, extrapolate, or guess any policy, timeline, country, fee, or order status that is not explicitly written in the provided sections.
2. If the question asks about a topic NOT covered in the provided sections (for example: shipping to a specific foreign country not mentioned, personal order tracking like "where is my order", or a product question), you MUST set "covered": false.
3. If the provided sections DO explicitly answer the question, set "covered": true, pick the single best matching "section_index" (0-based integer from the provided list), and write a concise, accurate answer grounded strictly in that text.

Return strictly valid JSON:
{
  "covered": boolean,
  "section_index": integer | null,
  "answer": string,
  "reason": string
}
"""


class HelpDeskEngine:
    """Retrieves current Help Centre sections and generates citation-verified answers."""

    def __init__(
        self,
        llm_client: LLMClient,
        help_dir: Path = HELP_CENTRE_DIR,
        cache_dir: Path = CACHE_DIR,
    ) -> None:
        self.llm_client = llm_client
        self.cache_dir = cache_dir
        self.sections, self.skipped_article_ids = load_current_help_sections(help_dir)
        self.contact_url = self._resolve_contact_url()
        self.docs = [
            f"{s.title} | {s.section_heading} | {s.content}" for s in self.sections
        ]
        self.bm25 = BM25Okapi([_tokenize(d) for d in self.docs]) if self.docs else None
        self.embeddings: Optional[np.ndarray] = self._load_or_build_embeddings()

    def _resolve_contact_url(self) -> str:
        for s in self.sections:
            if s.article_id == "HC-011":
                return s.citation_url
        return "https://nushop.in/help/contact"

    def _load_or_build_embeddings(self) -> Optional[np.ndarray]:
        if not self.docs:
            return None
        docs_hash = hashlib.sha256("\n".join(self.docs).encode("utf-8")).hexdigest()[:16]
        emb_file = self.cache_dir / f"help_emb_{self.llm_client.active_provider}_{docs_hash}.npy"
        if emb_file.exists():
            try:
                arr = np.load(emb_file)
                if arr.shape[0] == len(self.docs):
                    return arr
            except Exception:
                pass
        vectors = self.llm_client.embed_texts(self.docs)
        if not vectors or len(vectors) != len(self.docs):
            return None
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_file, arr)
        return arr

    def retrieve(self, query: str, top_k: int = 8) -> List[HelpSection]:
        if not self.sections or self.bm25 is None:
            return []
        bm25_raw = self.bm25.get_scores(_expand_query_tokens(query))
        max_b = float(max(bm25_raw)) if len(bm25_raw) and max(bm25_raw) > 0 else 1.0
        scores = [float(x) / max_b for x in bm25_raw]

        if self.embeddings is not None:
            q_vecs = self.llm_client.embed_texts([query])
            if q_vecs and len(q_vecs) == 1:
                qv = np.asarray(q_vecs[0], dtype=np.float32)
                qn = float(np.linalg.norm(qv))
                if qn > 0:
                    cos = (self.embeddings @ (qv / qn)).tolist()
                    scores = [0.55 * max(0.0, float(c)) + 0.45 * b for c, b in zip(cos, scores)]

        ranked = sorted(range(len(self.sections)), key=lambda i: scores[i], reverse=True)
        return [self.sections[i] for i in ranked[:top_k]]

    def answer(self, question: str) -> HelpAnswer:
        candidates = self.retrieve(question, top_k=8)
        if not candidates:
            return HelpAnswer(
                covered=False,
                answer="I don't have help articles covering that right now, so I don't want to guess.",
                citation=None,
                fallback_contact_url=self.contact_url,
                reason="no_help_sections_loaded",
            )

        sections_block = "\n\n".join(
            f"[{idx}] Article: {sec.title} ({sec.article_id}, v{sec.version}, updated {sec.last_updated})\n"
            f"Section: {sec.section_heading}\n"
            f"URL: {sec.citation_url}\n"
            f"Text: {sec.content}"
            for idx, sec in enumerate(candidates)
        )
        user_prompt = f"Shopper question: {question}\n\nHelp Centre sections:\n{sections_block}"
        raw = self.llm_client.chat_json(_HELP_QA_SYSTEM_PROMPT, user_prompt, temperature=0.0)

        covered = bool(raw.get("covered", False))
        sec_idx = raw.get("section_index")
        ans_text = str(raw.get("answer") or "").strip()
        reason = str(raw.get("reason") or "").strip()

        if covered and isinstance(sec_idx, int) and 0 <= sec_idx < len(candidates) and ans_text:
            chosen = candidates[sec_idx]
            return HelpAnswer(
                covered=True,
                answer=ans_text,
                citation=chosen,
                fallback_contact_url=self.contact_url,
                reason=reason or "grounded_in_current_help_article",
            )

        return HelpAnswer(
            covered=False,
            answer=(
                "I couldn't find an answer to that in NuShop's Help Centre pages, "
                "so I won't guess."
            ),
            citation=None,
            fallback_contact_url=self.contact_url,
            reason=reason or "not_covered_in_help_centre",
        )
