"""Deterministic variant-level catalog search, ranking, and honest constraint relaxation."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from nushop.config import CACHE_DIR
from nushop.llm_client import LLMClient
from nushop.models import (
    EnrichedProduct,
    EnrichedVariant,
    HardConstraints,
    MatchedVariant,
    ParsedIntent,
    RelaxationGroup,
    SearchResult,
)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _product_card_text(p: EnrichedProduct) -> str:
    attrs = {**p.inferred_attributes, **p.attributes}
    colors = sorted(
        {
            str(v.options.get("color") or v.inferred_options.get("color"))
            for v in p.variants
            if (v.options.get("color") or v.inferred_options.get("color"))
        }
    )
    parts = [
        p.title,
        p.brand or "",
        p.category or "",
        p.gender or "",
        " ".join(f"{k} {val}" for k, val in attrs.items()),
        " ".join(colors),
        p.sanitized_description,
    ]
    return " ".join(x for x in parts if x).strip()


def merged_options(v: EnrichedVariant) -> Dict[str, Any]:
    return {**v.inferred_options, **v.options}


def merged_attrs(p: EnrichedProduct) -> Dict[str, Any]:
    return {**p.inferred_attributes, **p.attributes}


def compute_category_medians(products: Sequence[EnrichedProduct]) -> Dict[str, float]:
    """Compute median variant price per category for relative constraints like 'not expensive'."""
    buckets: Dict[str, List[int]] = {}
    all_prices: List[int] = []
    for p in products:
        cat = p.category or "unknown"
        for v in p.variants:
            buckets.setdefault(cat, []).append(v.price)
            all_prices.append(v.price)
    medians = {cat: float(median(vals)) for cat, vals in buckets.items() if vals}
    medians["_global"] = float(median(all_prices)) if all_prices else 0.0
    return medians


def normalize_constraints_for_catalog(hard: HardConstraints) -> HardConstraints:
    """Normalize common shopper phrasing (e.g., trouser size '32' -> waist 32)."""
    data = hard.model_dump()
    if data.get("category") == "Trousers":
        if data.get("size") and data.get("waist") is None:
            m = re.fullmatch(r"w?(\d{2})", str(data["size"]).strip(), flags=re.IGNORECASE)
            if m:
                data["waist"] = int(m.group(1))
                data["size"] = None
        elif data.get("waist") is not None:
            data["size"] = None
    if data.get("size"):
        data["size"] = str(data["size"]).strip().upper()
    return HardConstraints(**data)


def variant_matches_hard(
    product: EnrichedProduct,
    variant: EnrichedVariant,
    hard: HardConstraints,
    in_stock_only: bool,
    category_medians: Dict[str, float],
    avoid_flashy: bool = False,
) -> bool:
    """Return True iff every active hard constraint holds on this exact variant."""
    opts = merged_options(variant)
    attrs = merged_attrs(product)

    if in_stock_only and variant.stock <= 0:
        return False

    if hard.category and product.category != hard.category:
        return False
    if hard.gender and product.gender != hard.gender:
        return False
    if hard.brand and (product.brand or "").lower() != hard.brand.lower():
        return False

    if hard.color:
        v_color = str(opts.get("color") or "").lower()
        if v_color != hard.color.lower():
            return False

    if hard.size:
        v_size = str(opts.get("size") or "").upper()
        if v_size != hard.size.upper():
            return False

    if hard.waist is not None:
        v_waist = opts.get("waist")
        if v_waist is None or int(v_waist) != hard.waist:
            return False

    if hard.inseam is not None:
        v_inseam = opts.get("inseam")
        if v_inseam is None or int(v_inseam) != hard.inseam:
            return False

    if hard.max_price is not None and variant.price > hard.max_price:
        return False
    if hard.min_price is not None and variant.price < hard.min_price:
        return False

    if hard.relative_price == "not_expensive":
        cat_key = product.category or "_global"
        threshold = category_medians.get(cat_key, category_medians["_global"])
        if variant.price > threshold:
            return False

    str_checks = (
        ("material", hard.material),
        ("sleeve", hard.sleeve),
        ("fit", hard.fit),
        ("cut", hard.cut),
        ("pattern", hard.pattern),
        ("work", hard.work),
        ("embellishment", hard.embellishment),
        ("occasion", hard.occasion),
        ("rise", hard.rise),
        ("length", hard.length),
    )
    for field_name, expected in str_checks:
        if expected:
            actual = attrs.get(field_name)
            if actual is None or str(actual).lower() != expected.lower():
                return False

    if hard.pockets is not None:
        actual_pockets = attrs.get("pockets")
        if actual_pockets is None or int(actual_pockets) != hard.pockets:
            return False

    if hard.excluded_traits or avoid_flashy:
        searchable = " ".join(
            [
                product.title,
                product.sanitized_description,
                " ".join(f"{k}:{v}" for k, v in attrs.items()),
            ]
        ).lower()
        for trait in hard.excluded_traits:
            t_low = trait.lower().strip()
            if t_low and re.search(rf"\b{re.escape(t_low)}\b", searchable):
                return False
        if avoid_flashy:
            emb = str(attrs.get("embellishment") or "").lower()
            if emb in ("sequin", "beaded") or "sequin" in searchable or "beaded" in searchable:
                return False

    return True


class CatalogSearchEngine:
    """Hybrid BM25 + optional dense embedding ranker backed by strict variant filtering."""

    def __init__(
        self,
        products: List[EnrichedProduct],
        llm_client: Optional[LLMClient] = None,
        cache_dir: Path = CACHE_DIR,
    ) -> None:
        self.products = products
        self.category_medians = compute_category_medians(products)
        self.cards = [_product_card_text(p) for p in products]
        self.bm25 = BM25Okapi([_tokenize(c) for c in self.cards])
        self.llm_client = llm_client
        self.cache_dir = cache_dir
        self.embeddings: Optional[np.ndarray] = self._load_or_build_embeddings()

    def _load_or_build_embeddings(self) -> Optional[np.ndarray]:
        if self.llm_client is None:
            return None
        cards_hash = hashlib.sha256("\n".join(self.cards).encode("utf-8")).hexdigest()[:16]
        provider_tag = f"{self.llm_client.active_provider}_{cards_hash}"
        emb_file = self.cache_dir / f"catalog_emb_{provider_tag}.npy"
        if emb_file.exists():
            try:
                arr = np.load(emb_file)
                if arr.shape[0] == len(self.products):
                    return arr
            except Exception:
                pass

        vectors = self.llm_client.embed_texts(self.cards)
        if not vectors or len(vectors) != len(self.products):
            return None
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_file, arr)
        return arr

    def _semantic_scores(self, query_text: str) -> List[float]:
        bm25_raw = self.bm25.get_scores(_tokenize(query_text))
        max_b = float(max(bm25_raw)) if len(bm25_raw) and max(bm25_raw) > 0 else 1.0
        bm25_norm = [float(x) / max_b for x in bm25_raw]

        if self.embeddings is not None and self.llm_client is not None:
            q_vecs = self.llm_client.embed_texts([query_text])
            if q_vecs and len(q_vecs) == 1:
                qv = np.asarray(q_vecs[0], dtype=np.float32)
                qn = float(np.linalg.norm(qv))
                if qn > 0:
                    cos = (self.embeddings @ (qv / qn)).tolist()
                    return [0.55 * max(0.0, float(c)) + 0.45 * b for c, b in zip(cos, bm25_norm)]
        return bm25_norm

    def _filter_variants(
        self,
        hard: HardConstraints,
        in_stock_only: bool,
        intent: ParsedIntent,
        product_scores: List[float],
    ) -> List[MatchedVariant]:
        """Collect all qualifying variants, scored and grouped to top variant per product."""
        best_per_product: Dict[str, MatchedVariant] = {}

        for idx, product in enumerate(self.products):
            attrs = merged_attrs(product)
            base_score = product_scores[idx]
            if intent.soft.occasion_group:
                occ = str(attrs.get("occasion") or "").lower()
                if occ in [x.lower() for x in intent.soft.occasion_group]:
                    base_score += 0.6
                elif occ:
                    base_score -= 0.2
            if intent.soft.avoid_flashy:
                work = str(attrs.get("work") or "").lower()
                emb = str(attrs.get("embellishment") or "").lower()
                if emb in ("none", "") and work in ("plain", "printed", ""):
                    base_score += 0.2

            for variant in product.variants:
                if not variant_matches_hard(
                    product,
                    variant,
                    hard,
                    in_stock_only=in_stock_only,
                    category_medians=self.category_medians,
                    avoid_flashy=intent.soft.avoid_flashy,
                ):
                    continue

                opts = merged_options(variant)
                mv = MatchedVariant(
                    product_id=product.product_id,
                    title=product.title,
                    brand=product.brand,
                    category=product.category,
                    sku=variant.sku,
                    options=opts,
                    attributes=attrs,
                    mrp=variant.mrp,
                    price=variant.price,
                    stock=variant.stock,
                    score=round(base_score, 4),
                )

                existing = best_per_product.get(product.product_id)
                if existing is None:
                    best_per_product[product.product_id] = mv
                else:
                    if intent.soft.sort_by == "price_asc":
                        if (mv.price, mv.sku) < (existing.price, existing.sku):
                            best_per_product[product.product_id] = mv
                    elif (mv.score, -mv.price) > (existing.score, -existing.price):
                        best_per_product[product.product_id] = mv

        grouped = list(best_per_product.values())
        if intent.soft.sort_by == "price_asc" or hard.relative_price == "not_expensive":
            grouped.sort(key=lambda m: (m.price, -m.score, m.sku))
        elif intent.soft.sort_by == "price_desc":
            grouped.sort(key=lambda m: (-m.price, -m.score, m.sku))
        else:
            grouped.sort(key=lambda m: (-m.score, m.price, m.sku))
        return grouped

    def search(
        self,
        intent: ParsedIntent,
        in_stock_only_default: bool = True,
        include_relaxations: bool = True,
        max_relaxation_options: int = 2,
    ) -> SearchResult:
        """Execute strict variant search, plus explicit single-constraint relaxations if empty."""
        hard = normalize_constraints_for_catalog(intent.hard)
        in_stock_only = (
            hard.in_stock_only if hard.in_stock_only is not None else in_stock_only_default
        )

        semantic_query = " ".join(
            [intent.raw_message]
            + intent.soft.keywords
            + (intent.soft.occasion_group or [])
        ).strip()
        product_scores = self._semantic_scores(semantic_query)

        exact = self._filter_variants(hard, in_stock_only, intent, product_scores)

        if intent.soft.occasion_group and not hard.occasion and exact:
            group_low = {g.lower() for g in intent.soft.occasion_group}
            group_hits = [
                m for m in exact if str(m.attributes.get("occasion") or "").lower() in group_low
            ]
            if group_hits:
                exact = group_hits

        oos_matches: List[MatchedVariant] = []
        if in_stock_only:
            all_stock = self._filter_variants(hard, False, intent, product_scores)
            oos_matches = [m for m in all_stock if m.stock <= 0]

        applied = intent.active_constraint_labels(in_stock_default=in_stock_only_default)

        if exact or not include_relaxations:
            return SearchResult(
                exact_matches=exact,
                total_exact_count=len(exact),
                out_of_stock_exact_matches=oos_matches,
                relaxations=[],
                applied_constraints=applied,
            )

        relaxations = self._build_relaxations(
            hard=hard,
            in_stock_only=in_stock_only,
            intent=intent,
            product_scores=product_scores,
            max_options=max_relaxation_options,
        )
        return SearchResult(
            exact_matches=[],
            total_exact_count=0,
            out_of_stock_exact_matches=oos_matches,
            relaxations=relaxations,
            applied_constraints=applied,
        )

    def _build_relaxations(
        self,
        hard: HardConstraints,
        in_stock_only: bool,
        intent: ParsedIntent,
        product_scores: List[float],
        max_options: int,
    ) -> List[RelaxationGroup]:
        """Try dropping one hard constraint at a time and name exactly what was relaxed."""
        if max_options <= 0:
            return []

        candidates: List[Tuple[str, str, HardConstraints, bool]] = []
        if hard.color:
            c = hard.model_copy(update={"color": None})
            candidates.append((f"color = {hard.color}", f"Changed/dropped color ({hard.color})", c, in_stock_only))
        if hard.max_price is not None:
            c = hard.model_copy(update={"max_price": None})
            candidates.append((f"price <= {hard.max_price}", f"Removed budget cap (<= ₹{hard.max_price})", c, in_stock_only))
        if in_stock_only:
            candidates.append(("stock > 0", "Included currently out-of-stock variants", hard, False))
        if hard.material:
            c = hard.model_copy(update={"material": None})
            candidates.append((f"material = {hard.material}", f"Relaxed material ({hard.material})", c, in_stock_only))
        if hard.occasion:
            c = hard.model_copy(update={"occasion": None})
            candidates.append((f"occasion = {hard.occasion}", f"Relaxed occasion ({hard.occasion})", c, in_stock_only))
        if hard.size:
            c = hard.model_copy(update={"size": None})
            candidates.append((f"size = {hard.size}", f"Relaxed size ({hard.size})", c, in_stock_only))
        if hard.waist is not None:
            c = hard.model_copy(update={"waist": None})
            candidates.append((f"waist = {hard.waist}", f"Relaxed waist ({hard.waist})", c, in_stock_only))
        if hard.inseam is not None:
            c = hard.model_copy(update={"inseam": None})
            candidates.append((f"inseam = {hard.inseam}", f"Relaxed inseam ({hard.inseam})", c, in_stock_only))
        if hard.sleeve:
            c = hard.model_copy(update={"sleeve": None})
            candidates.append((f"sleeve = {hard.sleeve}", f"Relaxed sleeve ({hard.sleeve})", c, in_stock_only))
        if hard.embellishment:
            c = hard.model_copy(update={"embellishment": None})
            candidates.append((f"embellishment = {hard.embellishment}", f"Relaxed embellishment ({hard.embellishment})", c, in_stock_only))

        groups: List[RelaxationGroup] = []
        for label, explanation, relaxed_hard, relaxed_stock in candidates:
            matches = self._filter_variants(relaxed_hard, relaxed_stock, intent, product_scores)
            if matches:
                if label.startswith("price <="):
                    matches = sorted(matches, key=lambda m: (m.price, -m.score, m.sku))
                groups.append(
                    RelaxationGroup(
                        relaxed_constraints=[label],
                        explanation=explanation,
                        matches=matches[:3],
                    )
                )
            if len(groups) >= max_options:
                break
        return groups
