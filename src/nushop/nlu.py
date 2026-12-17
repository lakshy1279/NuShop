"""Phase 1: LLM-backed NLU with strict schema validation and normalization."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from nushop.catalog_enrichment import KNOWN_COLORS, KNOWN_MATERIALS
from nushop.llm_client import LLMClient
from nushop.models import HardConstraints, ParsedIntent, Route, SoftPreferences


_CATEGORY_MAP = {
    "shirt": "Shirts",
    "shirts": "Shirts",
    "trouser": "Trousers",
    "trousers": "Trousers",
    "pant": "Trousers",
    "pants": "Trousers",
    "chino": "Trousers",
    "chinos": "Trousers",
    "kurta": "Kurtas",
    "kurtas": "Kurtas",
    "kurti": "Kurtas",
    "kurtis": "Kurtas",
    "dress": "Dresses",
    "dresses": "Dresses",
}

_COLOR_LOOKUP = {c.lower(): c for c in KNOWN_COLORS}
_COLOR_LOOKUP.update({"off-white": "Off White", "offwhite": "Off White", "skyblue": "Sky Blue"})

_MATERIAL_LOOKUP = {m.lower(): m for m in KNOWN_MATERIALS}


_NLU_SYSTEM_PROMPT = """You are the query understanding module for NuShop, an online clothing store selling Men's Shirts, Men's Trousers, Women's Kurtas, and Women's Dresses.
Convert the shopper's message into a single strict JSON object. Never guess constraints that were not stated. Use null for any unstated field (absent != 0).

Allowed JSON schema:
{
  "route": "product_search" | "help_desk" | "out_of_scope" | "greeting_or_feedback" | "ambiguous_followup",
  "is_followup_delta": boolean,
  "clear_previous_filters": boolean,
  "help_topic": string | null,
  "reasoning_note": string | null,
  "hard": {
    "category": "Shirts" | "Trousers" | "Kurtas" | "Dresses" | null,
    "gender": "Men" | "Women" | null,
    "brand": string | null,
    "color": string | null,
    "size": "XS" | "S" | "M" | "L" | "XL" | "XXL" | null,
    "waist": integer | null,
    "inseam": integer | null,
    "max_price": integer | null,
    "min_price": integer | null,
    "relative_price": "not_expensive" | "budget" | null,
    "material": string | null,
    "sleeve": "full" | "half" | "puff" | "sleeveless" | "three-quarter" | null,
    "fit": "regular" | "relaxed" | "slim" | "straight" | "tapered" | null,
    "cut": "A-line" | "anarkali" | "short" | "straight" | null,
    "pattern": "checked" | "printed" | "solid" | "striped" | null,
    "work": "embroidered" | "plain" | "printed" | null,
    "embellishment": "beaded" | "embroidered" | "none" | "sequin" | null,
    "occasion": "casual" | "daily" | "festive" | "formal" | "office" | "party" | "smart casual" | "wedding" | null,
    "rise": "high" | "low" | "mid" | null,
    "length": "ankle" | "calf" | "knee" | "maxi" | "midi" | "mini" | null,
    "pockets": integer | null,
    "in_stock_only": boolean | null,
    "excluded_traits": string[]
  },
  "soft": {
    "sort_by": "price_asc" | "price_desc" | "relevance" | null,
    "occasion_group": string[] | null,
    "avoid_flashy": boolean,
    "keywords": string[]
  }
}

Routing & parsing rules:
1. "product_search": any clothing search, browsing, style/occasion request, or follow-up refining a previous product search.
2. "help_desk": store policy, shipping, delivery charges/timelines, returns, size exchanges, refunds, cancelling orders, payments/COD, coupons, damaged items, size guides, or order-tracking questions ("where is my order", "do you ship to X").
3. "out_of_scope": requests for non-clothing items (groceries, electronics, milk, etc.).
4. "greeting_or_feedback": greetings ("hi", "hello") or customer complaints/feedback ("delivery person was rude").
5. "ambiguous_followup": follow-up phrases ("is this available in XL", "any in blue") ONLY when no prior search context is provided. If prior context IS provided, use "product_search" with "is_followup_delta": true.
6. Explicit constraints vs moods:
   - Explicit named attributes (e.g. "formal trousers", "formal shirt", "cotton kurta", "sequin dress", "half sleeve", "size L", "waist 34", "under 1500", "not embroidered") go in "hard".
   - For "not the expensive ones", set "hard.relative_price": "not_expensive" and "soft.sort_by": "price_asc".
   - For "cheapest", set "soft.sort_by": "price_asc".
   - For negations like "not embroidered" or "without sequins", add the trait word to "hard.excluded_traits" (e.g. ["embroidered"]).
   - For open-ended vibes like "something for a wedding, not too flashy" (without a specific product category), do NOT force a single hard.occasion; instead set "soft.occasion_group": ["wedding", "festive"] and "soft.avoid_flashy": true.
   - Set "soft.avoid_flashy": true ONLY when the shopper explicitly asks for something not flashy / subtle / understated / plain; otherwise ALWAYS set "soft.avoid_flashy": false.
   - For trouser sizes like "trousers in 32" or "waist 32", set "hard.waist": 32 and keep "hard.size": null (trousers never use S/M/L/XL).
   - Valid colors: Beige, Black, Blush, Charcoal, Emerald, Indigo, Ivory, Maroon, Mustard, Navy, Off White, Olive, Rust, Sky Blue, Teal, White.
   - Valid materials: chanderi, chiffon, cotton, cotton blend, cotton silk, cotton twill, crepe, georgette, khadi, linen, linen blend, oxford cotton, polyester blend, poplin, rayon, satin, stretch cotton.
   - Only set "hard.gender" when the shopper explicitly says "men", "men's", "boys", "women", "women's", or "ladies". Never infer gender from "shirt", "kurta", or "dress" alone.
   - If the shopper explicitly mentions "in stock" or "available", set "hard.in_stock_only": true; otherwise leave it null.
"""


def _normalize_hard(raw_hard: Dict[str, Any]) -> HardConstraints:
    cleaned: Dict[str, Any] = dict(raw_hard or {})

    cat = cleaned.get("category")
    if isinstance(cat, str):
        cleaned["category"] = _CATEGORY_MAP.get(
            cat.strip().lower(),
            cat if cat in ("Shirts", "Trousers", "Kurtas", "Dresses") else None,
        )
    elif cat is not None:
        cleaned["category"] = None

    gender = cleaned.get("gender")
    if isinstance(gender, str):
        g_low = gender.strip().lower()
        if g_low in ("men", "man", "male", "mens", "men's", "boys"):
            cleaned["gender"] = "Men"
        elif g_low in ("women", "woman", "female", "womens", "women's", "ladies", "girls"):
            cleaned["gender"] = "Women"
        else:
            cleaned["gender"] = None
    elif gender is not None:
        cleaned["gender"] = None

    rel = cleaned.get("relative_price")
    if rel not in ("not_expensive", "budget", None):
        cleaned["relative_price"] = None

    iso = cleaned.get("in_stock_only")
    if isinstance(iso, str):
        cleaned["in_stock_only"] = iso.strip().lower() in ("true", "yes", "1")
    elif not isinstance(iso, bool):
        cleaned["in_stock_only"] = None

    color = cleaned.get("color")
    if isinstance(color, str):
        c_low = color.strip().lower()
        cleaned["color"] = _COLOR_LOOKUP.get(c_low, color.strip().title()) if c_low else None

    mat = cleaned.get("material")
    if isinstance(mat, str):
        m_low = mat.strip().lower()
        cleaned["material"] = _MATERIAL_LOOKUP.get(m_low, m_low) if m_low else None

    size = cleaned.get("size")
    if size is not None:
        s_str = str(size).strip().upper()
        if re.fullmatch(r"W?\d{2}", s_str) and cleaned.get("waist") is None:
            cleaned["waist"] = int(re.sub(r"\D", "", s_str))
            cleaned["size"] = None
        elif s_str in ("XS", "S", "M", "L", "XL", "XXL"):
            cleaned["size"] = s_str
        else:
            cleaned["size"] = None

    for int_field in ("waist", "inseam", "max_price", "min_price", "pockets"):
        val = cleaned.get(int_field)
        if val is not None:
            try:
                parsed = int(float(val))
                cleaned[int_field] = parsed if parsed > 0 else None
            except (ValueError, TypeError):
                cleaned[int_field] = None

    for str_field in (
        "sleeve",
        "fit",
        "cut",
        "pattern",
        "work",
        "embellishment",
        "occasion",
        "rise",
        "length",
    ):
        val = cleaned.get(str_field)
        if isinstance(val, str):
            v = val.strip().lower()
            if str_field == "cut" and v == "a-line":
                cleaned[str_field] = "A-line"
            else:
                cleaned[str_field] = v if v else None

    excl = cleaned.get("excluded_traits")
    if isinstance(excl, list):
        cleaned["excluded_traits"] = [str(x).strip().lower() for x in excl if str(x).strip()]
    else:
        cleaned["excluded_traits"] = []

    return HardConstraints(**cleaned)


def parse_message(
    message: str,
    llm_client: LLMClient,
    prior_intent: Optional[ParsedIntent] = None,
) -> ParsedIntent:
    """Parse a single shopper message into a validated ParsedIntent."""
    context_block = "Prior conversation state: NONE (single standalone message)."
    if prior_intent is not None and prior_intent.route == Route.PRODUCT_SEARCH:
        labels = prior_intent.active_constraint_labels(in_stock_default=False)
        context_block = (
            "Prior conversation state (shopper is continuing this product search):\n"
            f"- Previous message: {prior_intent.raw_message}\n"
            f"- Active filters: {', '.join(labels) if labels else 'none'}\n"
            "If this new message refines, adds, or changes filters (e.g. 'then show white', "
            "'under 1200', 'actually in waist 30', 'any in beige'), set route='product_search' "
            "and is_followup_delta=true, outputting ONLY the newly stated/changed fields."
        )

    user_prompt = f"{context_block}\n\nShopper message: {message}"
    raw = llm_client.chat_json(_NLU_SYSTEM_PROMPT, user_prompt, temperature=0.0)

    route_str = str(raw.get("route", "product_search")).strip().lower()
    try:
        route = Route(route_str)
    except ValueError:
        route = Route.PRODUCT_SEARCH

    # Guard: ambiguous_followup only makes sense when no prior search exists
    if prior_intent is None and route == Route.PRODUCT_SEARCH:
        low = message.lower().strip()
        if re.search(r"\b(this|that|it)\b", low) and not any(
            kw in low for kw in ("shirt", "trouser", "chino", "kurta", "kurti", "dress")
        ):
            hard_probe = _normalize_hard(raw.get("hard") or {})
            if not hard_probe.category and not hard_probe.material and not hard_probe.occasion:
                route = Route.AMBIGUOUS_FOLLOWUP

    hard = _normalize_hard(raw.get("hard") or {})
    soft_raw = dict(raw.get("soft") or {})
    if not isinstance(soft_raw.get("keywords"), list):
        soft_raw["keywords"] = []
    if soft_raw.get("occasion_group") is not None and not isinstance(soft_raw["occasion_group"], list):
        soft_raw["occasion_group"] = None
    if soft_raw.get("sort_by") not in ("price_asc", "price_desc", "relevance", None):
        soft_raw["sort_by"] = None
    soft_raw["avoid_flashy"] = bool(soft_raw.get("avoid_flashy") or False)
    soft = SoftPreferences(**soft_raw)

    return ParsedIntent(
        raw_message=message,
        route=route,
        hard=hard,
        soft=soft,
        help_topic=raw.get("help_topic"),
        is_followup_delta=bool(raw.get("is_followup_delta", False)) and prior_intent is not None,
        clear_previous_filters=bool(raw.get("clear_previous_filters", False)),
        parser_source=f"{llm_client.active_provider}:{llm_client.active_model}",
        reasoning_note=raw.get("reasoning_note"),
    )
