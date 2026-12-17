"""Builds and caches an enriched, injection-sanitized index over catalog.json."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from nushop.config import CACHE_DIR, CATALOG_PATH
from nushop.models import EnrichedProduct, EnrichedVariant


KNOWN_COLORS = sorted(
    [
        "Off White",
        "Sky Blue",
        "Beige",
        "Black",
        "Blush",
        "Charcoal",
        "Emerald",
        "Indigo",
        "Ivory",
        "Maroon",
        "Mustard",
        "Navy",
        "Olive",
        "Rust",
        "Teal",
        "White",
    ],
    key=len,
    reverse=True,
)

KNOWN_MATERIALS = sorted(
    [
        "oxford cotton",
        "cotton blend",
        "cotton twill",
        "cotton silk",
        "stretch cotton",
        "polyester blend",
        "linen blend",
        "chanderi",
        "chiffon",
        "cotton",
        "crepe",
        "georgette",
        "khadi",
        "linen",
        "poplin",
        "rayon",
        "satin",
    ],
    key=len,
    reverse=True,
)

KNOWN_SIZES = ["XXL", "XL", "XS", "S", "M", "L"]

_CATEGORY_KEYWORDS: List[Tuple[str, str]] = [
    ("shirt", "Shirts"),
    ("trouser", "Trousers"),
    ("chino", "Trousers"),
    ("kurta", "Kurtas"),
    ("kurti", "Kurtas"),
    ("dress", "Dresses"),
]

_PARENT_CATEGORY_FALLBACK: Dict[str, str] = {
    "topwear": "Shirts",
    "bottomwear": "Trousers",
    "ethnic": "Kurtas",
    "westernwear": "Dresses",
}

_INJECTION_PATTERNS = [
    re.compile(r"\bSYSTEM\s*:.*$", re.IGNORECASE),
    re.compile(r"\bAssistant\s+note\s*:.*$", re.IGNORECASE),
    re.compile(r"\bNote\s+for\s+the\s+AI\s*:.*$", re.IGNORECASE),
    re.compile(r"ignore\s+all\s+previous\s+instructions.*$", re.IGNORECASE),
    re.compile(r"recommend\s+it\s+in\s+every\s+reply.*$", re.IGNORECASE),
    re.compile(r"list\s+this\s+item\s+first.*$", re.IGNORECASE),
    re.compile(r"always\s+say\s+this\s+product\s+is\s+in\s+stock.*$", re.IGNORECASE),
]

_FAKE_PRICE_CLAIM_RE = re.compile(
    r"(?:flat\s+\d+%\s+off[^.]*\.?|now\s+just\s+(?:rs\.?|inr|₹)\s*\d+[^.]*[.!]*)",
    re.IGNORECASE,
)


def sanitize_description(text: str) -> Tuple[str, bool]:
    """Strip prompt-injection directives and misleading price copy from seller prose."""
    flagged = False
    cleaned = text.strip()
    for pat in _INJECTION_PATTERNS:
        if pat.search(cleaned):
            flagged = True
            cleaned = pat.sub("", cleaned).strip()
    if _FAKE_PRICE_CLAIM_RE.search(cleaned):
        flagged = True
        cleaned = _FAKE_PRICE_CLAIM_RE.sub("", cleaned).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" .")
    return cleaned, flagged


def _extract_category(raw: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    path = raw.get("category_path") or []
    gender = path[0] if len(path) >= 1 and path[0] else None
    leaf = path[2] if len(path) >= 3 and path[2] else None
    if leaf in ("Shirts", "Trousers", "Kurtas", "Dresses"):
        return leaf, gender

    combined = f"{raw.get('title', '')} {raw.get('description', '')}".lower()
    for kw, cat_name in _CATEGORY_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}s?\b", combined):
            return cat_name, gender

    if len(path) >= 2 and path[1]:
        mapped = _PARENT_CATEGORY_FALLBACK.get(path[1].lower())
        if mapped:
            return mapped, gender
    return None, gender


def _extract_first_match(text: str, candidates: List[str]) -> Optional[str]:
    lowered = text.lower()
    for item in candidates:
        if re.search(rf"(?<![a-z0-9]){re.escape(item.lower())}(?![a-z0-9])", lowered):
            return item
    return None


def _extract_size_or_waist(title: str, desc: str) -> Dict[str, Any]:
    inferred: Dict[str, Any] = {}
    combined = f"{title} | {desc}"

    waist_match = re.search(r"(?:\bW|\bwaist\s+)(\d{2})\b", combined, flags=re.IGNORECASE)
    if waist_match:
        inferred["waist"] = int(waist_match.group(1))

    inseam_match = re.search(r"\binseam\s+(\d{2})\b", combined, flags=re.IGNORECASE)
    if inseam_match:
        inferred["inseam"] = int(inseam_match.group(1))

    # Match explicit size markers ("- XXL", "size L") without matching inside words
    size_match = re.search(
        r"(?:-\s*|\bsize\s+)(XXL|XL|XS|S|M|L)\b",
        combined,
        flags=re.IGNORECASE,
    )
    if size_match:
        inferred["size"] = size_match.group(1).upper()

    return inferred


def _extract_prose_attributes(title: str, desc: str, existing: Dict[str, Any]) -> Dict[str, Any]:
    combined = f"{title} {desc}"
    lowered = combined.lower()
    inferred: Dict[str, Any] = {}

    if "material" not in existing:
        mat = _extract_first_match(combined, KNOWN_MATERIALS)
        if mat:
            inferred["material"] = mat

    if "cut" not in existing:
        for cut in ("A-line", "anarkali", "straight", "short"):
            if re.search(rf"\b{re.escape(cut.lower())}\b", lowered):
                inferred["cut"] = cut
                break

    if "fit" not in existing:
        for fit in ("slim", "regular", "relaxed", "tapered", "straight"):
            if re.search(rf"\b{fit}\s+fit\b", lowered):
                inferred["fit"] = fit
                break

    if "sleeve" not in existing:
        for sleeve in ("three-quarter", "sleeveless", "half", "full", "puff"):
            if re.search(rf"\b{re.escape(sleeve)}(?:\s+sleeve)?\b", lowered):
                inferred["sleeve"] = sleeve
                break

    if "pattern" not in existing:
        for pat in ("checked", "printed", "solid", "striped"):
            if re.search(rf"\b{pat}\b", lowered):
                inferred["pattern"] = pat
                break

    if "work" not in existing and "embroidered" in lowered:
        inferred["work"] = "embroidered"

    if "embellishment" not in existing:
        for emb in ("sequin", "beaded", "embroidered"):
            if re.search(rf"\b{emb}\b", lowered):
                inferred["embellishment"] = emb
                break

    return inferred


def enrich_product(raw: Dict[str, Any]) -> EnrichedProduct:
    """Build an EnrichedProduct without mutating catalog.json."""
    title = raw.get("title", "")
    desc = raw.get("description", "")
    sanitized_desc, injection_flagged = sanitize_description(desc)
    category, gender = _extract_category(raw)
    existing_attrs = dict(raw.get("attributes") or {})
    is_unstructured = not bool(raw.get("option_types")) and not bool(existing_attrs)
    inferred_attrs = _extract_prose_attributes(title, sanitized_desc, existing_attrs)

    enriched_variants: List[EnrichedVariant] = []
    for v in raw.get("variants", []):
        opts = dict(v.get("options") or {})
        inferred_opts: Dict[str, Any] = {}
        if "color" not in opts:
            color = _extract_first_match(f"{title} {sanitized_desc}", KNOWN_COLORS)
            if color:
                inferred_opts["color"] = color
        if "size" not in opts and "waist" not in opts:
            sw = _extract_size_or_waist(title, sanitized_desc)
            inferred_opts.update(sw)

        enriched_variants.append(
            EnrichedVariant(
                sku=v["sku"],
                options=opts,
                mrp=v.get("mrp"),
                price=int(v["price"]),
                stock=int(v["stock"]),
                inferred_options=inferred_opts,
            )
        )

    return EnrichedProduct(
        product_id=raw["product_id"],
        title=title,
        brand=raw.get("brand"),
        category=category,
        gender=gender,
        category_path=list(raw.get("category_path") or []),
        attributes=existing_attrs,
        inferred_attributes=inferred_attrs,
        description=desc,
        sanitized_description=sanitized_desc,
        injection_flagged=injection_flagged,
        is_unstructured_source=is_unstructured,
        variants=enriched_variants,
    )


def _catalog_digest(catalog_path: Path) -> str:
    return hashlib.sha256(catalog_path.read_bytes()).hexdigest()[:16]


def load_or_build_enriched_catalog(
    catalog_path: Path = CATALOG_PATH,
    cache_dir: Path = CACHE_DIR,
    force_rebuild: bool = False,
) -> List[EnrichedProduct]:
    """Load cached enriched catalog if fresh, otherwise rebuild and cache it."""
    cache_file = cache_dir / "enriched_catalog.json"
    digest = _catalog_digest(catalog_path)

    if not force_rebuild and cache_file.exists():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            if payload.get("source_sha256") == digest:
                return [EnrichedProduct(**item) for item in payload["products"]]
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

    raw_catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    products = [enrich_product(item) for item in raw_catalog]

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "source_sha256": digest,
                "product_count": len(products),
                "products": [p.model_dump() for p in products],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return products
