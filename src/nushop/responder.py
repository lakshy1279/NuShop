"""Response formatter honoring assistant_config.yaml without ever altering facts."""

from __future__ import annotations

from typing import Dict, List, Optional

from nushop.config import AssistantBehaviorConfig
from nushop.models import (
    HelpAnswer,
    MatchedVariant,
    ParsedIntent,
    Route,
    SearchResult,
)


_PERSONA_GREETINGS: Dict[str, Dict[str, str]] = {
    "en": {
        "warm_helpful": "Hi! I can help you find shirts, trousers, kurtas, or dresses by size, color, fabric, or budget — or answer NuShop delivery and return policy questions.",
        "brisk_minimal": "NuShop Assistant ready. Ask for clothing (category, size, color, budget) or store policies.",
        "stylist_advisor": "Welcome to NuShop! Tell me the occasion, silhouette, fabric, or budget you have in mind, and I'll curate exact in-stock matches.",
    },
    "hi": {
        "warm_helpful": "नमस्ते! मैं आपको साइज़, रंग, फ़ैब्रिक या बजट के हिसाब से शर्ट, ट्राउज़र, कुर्ता या ड्रेस ढूँढने और डिलीवरी/रिटर्न नीतियों के जवाब देने में मदद कर सकता हूँ।",
        "brisk_minimal": "NuShop असिस्टेंट तैयार है। कपड़े (साइज़, रंग, बजट) या स्टोर पॉलिसी के बारे में पूछें।",
        "stylist_advisor": "NuShop में स्वागत है! अपनी पसंद का अवसर, स्टाइल, फ़ैब्रिक या बजट बताएं, मैं सही इन-स्टॉक विकल्प दिखाऊँगा।",
    },
    "hinglish": {
        "warm_helpful": "Hi! Main aapko size, color, fabric ya budget ke hisaab se shirts, trousers, kurtas ya dresses dhoondhne mein aur NuShop policies ke answers dene mein help kar sakta hoon.",
        "brisk_minimal": "NuShop Assistant ready hai. Kapde (size, color, budget) ya delivery/return policy poochein.",
        "stylist_advisor": "NuShop mein welcome! Apna occasion, fabric ya budget batayein, main exact in-stock options shortlist karta hoon.",
    },
}

_COPY: Dict[str, Dict[str, str]] = {
    "en": {
        "understood": "UNDERSTOOD AS",
        "no_exact": "No variant satisfies all of those constraints.",
        "oos_note": "Note: {n} matching variant(s) exist in the catalog but are currently out of stock (e.g. {sku} at {cur}{price}).",
        "relax_header": "Closest alternatives if you relax one constraint:",
        "exact_header_warm": "Here are the matching in-stock options:",
        "exact_header_brisk": "Matching variants:",
        "exact_header_stylist": "Curated matches that meet every requirement:",
        "more_note": "...and {n} more qualifying option(s).",
        "answered_from": "ANSWERED FROM",
        "not_in_help": "NOTHING FOUND IN HELP CENTRE",
        "contact_route": "Support can help directly at: {url}",
        "out_of_scope": "NuShop only sells apparel (shirts, trousers, kurtas, and dresses) and doesn't carry that item.",
        "feedback_reply": "I'm sorry to hear about that experience. Please share the details with our support team so they can follow up right away: {url}",
        "ambiguous_reply": "Which item are you referring to? Please include the product or category (for example, 'navy cotton shirt in XL').",
        "in_stock_label": "{stock} in stock",
        "out_of_stock_label": "Out of stock",
    },
    "hi": {
        "understood": "समझा गया (UNDERSTOOD AS)",
        "no_exact": "इन सभी शर्तों को पूरा करने वाला कोई वेरिएंट उपलब्ध नहीं है।",
        "oos_note": "नोट: कैटलॉग में {n} मिलते-जुलते वेरिएंट हैं, लेकिन वे अभी स्टॉक में नहीं हैं (जैसे {sku}, {cur}{price})।",
        "relax_header": "एक शर्त में छूट देने पर सबसे करीबी विकल्प:",
        "exact_header_warm": "आपकी सभी शर्तों के अनुसार उपलब्ध विकल्प:",
        "exact_header_brisk": "उपलब्ध वेरिएंट:",
        "exact_header_stylist": "आपकी पसंद और सभी शर्तों के अनुसार चुने गए विकल्प:",
        "more_note": "...और {n} अन्य उपलब्ध विकल्प।",
        "answered_from": "स्रोत (ANSWERED FROM)",
        "not_in_help": "हेल्प सेंटर में जानकारी नहीं मिली",
        "contact_route": "कृपया हमारी सपोर्ट टीम से संपर्क करें: {url}",
        "out_of_scope": "NuShop केवल कपड़े (शर्ट, ट्राउज़र, कुर्ता, ड्रेस) बेचता है — यह आइटम हमारे स्टोर में उपलब्ध नहीं है।",
        "feedback_reply": "इस असुविधा के लिए खेद है। कृपया इसकी जानकारी हमारी सपोर्ट टीम को दें: {url}",
        "ambiguous_reply": "आप किस प्रोडक्ट के बारे में पूछ रहे हैं? कृपया प्रोडक्ट या कैटेगरी का नाम भी लिखें।",
        "in_stock_label": "{stock} स्टॉक में",
        "out_of_stock_label": "स्टॉक समाप्त",
    },
    "hinglish": {
        "understood": "UNDERSTOOD AS",
        "no_exact": "In sabhi constraints ko match karne wala koi variant available nahi hai.",
        "oos_note": "Note: Catalog mein {n} matching variant(s) hain par abhi out of stock hain (jaise {sku}, {cur}{price}).",
        "relax_header": "Agar aap ek constraint relax karein toh closest options:",
        "exact_header_warm": "Aapke constraints ke hisaab se exact matching options:",
        "exact_header_brisk": "Matching variants:",
        "exact_header_stylist": "Aapki requirements ke liye curated exact matches:",
        "more_note": "...aur {n} aur matching option(s).",
        "answered_from": "ANSWERED FROM",
        "not_in_help": "NOTHING FOUND IN HELP CENTRE",
        "contact_route": "Support team se confirm karein: {url}",
        "out_of_scope": "NuShop sirf clothing (shirts, trousers, kurtas, dresses) sell karta hai — yeh item store mein nahi hai.",
        "feedback_reply": "Is experience ke liye sorry. Please details humari support team ko share karein taaki woh turant help kar sakein: {url}",
        "ambiguous_reply": "Aap kis product ki baat kar rahe hain? Please product ya category bhi mention karein (jaise 'navy shirt in XL').",
        "in_stock_label": "{stock} in stock",
        "out_of_stock_label": "Out of stock",
    },
}


def _currency_symbol(currency: str) -> str:
    return "₹" if currency.upper() == "INR" else f"{currency} "


def _format_variant_line(
    v: MatchedVariant,
    cfg: AssistantBehaviorConfig,
    copy: Dict[str, str],
) -> str:
    cur = _currency_symbol(cfg.currency)
    opt_parts = [f"{k}: {val}" for k, val in v.options.items()]
    opt_str = " · ".join(opt_parts) if opt_parts else "standard"
    stock_str = (
        copy["in_stock_label"].format(stock=v.stock)
        if v.stock > 0
        else copy["out_of_stock_label"]
    )
    mrp_str = f" (MRP {cur}{v.mrp})" if v.mrp and v.mrp > v.price else ""

    if cfg.verbosity == "terse":
        return f"- {v.title} [{opt_str}] — {cur}{v.price} | {stock_str} | SKU: {v.sku}"

    attr_keys = ("material", "fit", "cut", "sleeve", "pattern", "occasion", "work", "embellishment")
    attr_parts = [f"{k}={v.attributes[k]}" for k in attr_keys if v.attributes.get(k)]
    if cfg.verbosity == "detailed" and attr_parts:
        return (
            f"- {v.title} (ID: {v.product_id})\n"
            f"  Variant: {opt_str} | SKU: {v.sku}\n"
            f"  Price: {cur}{v.price}{mrp_str} | Stock: {stock_str}\n"
            f"  Details: {', '.join(attr_parts)}"
        )

    brief_attrs = " · ".join(str(v.attributes[k]) for k in ("material", "fit", "occasion") if v.attributes.get(k))
    detail_suffix = f" ({brief_attrs})" if brief_attrs else ""
    return (
        f"- {v.title}{detail_suffix}\n"
        f"  {opt_str} · {cur}{v.price}{mrp_str} · {stock_str} · SKU: {v.sku}"
    )


def format_response(
    intent: ParsedIntent,
    cfg: AssistantBehaviorConfig,
    search_result: Optional[SearchResult] = None,
    help_answer: Optional[HelpAnswer] = None,
    contact_url: str = "https://nushop.in/help/contact",
) -> str:
    """Render deterministic facts wrapped in persona/language/verbosity-aware prose."""
    lang = cfg.language if cfg.language in _COPY else "en"
    copy = _COPY[lang]
    cur = _currency_symbol(cfg.currency)
    lines: List[str] = []

    if cfg.show_reasoning:
        if intent.route == Route.PRODUCT_SEARCH:
            tags = intent.active_constraint_labels(in_stock_default=cfg.in_stock_only_default)
            lines.append(f"[{copy['understood']}] route={intent.route.value} | " + (", ".join(tags) if tags else "open browse"))
        else:
            topic = f" | topic={intent.help_topic}" if intent.help_topic else ""
            lines.append(f"[{copy['understood']}] route={intent.route.value}{topic}")

    if intent.route == Route.GREETING_OR_FEEDBACK:
        low = intent.raw_message.lower()
        if any(w in low for w in ("rude", "complaint", "bad", "worst", "late", "damaged", "broken")):
            lines.append(copy["feedback_reply"].format(url=contact_url))
        else:
            lines.append(_PERSONA_GREETINGS[lang][cfg.persona])
        return "\n".join(lines)

    if intent.route == Route.OUT_OF_SCOPE:
        lines.append(copy["out_of_scope"])
        return "\n".join(lines)

    if intent.route == Route.AMBIGUOUS_FOLLOWUP:
        lines.append(copy["ambiguous_reply"])
        return "\n".join(lines)

    if intent.route == Route.HELP_DESK and help_answer is not None:
        if help_answer.covered and help_answer.citation is not None:
            cit = help_answer.citation
            lines.append(help_answer.answer)
            lines.append("")
            lines.append(f"[{copy['answered_from']}]")
            lines.append(f"  Article: {cit.title} ({cit.article_id} · v{cit.version} · updated {cit.last_updated})")
            lines.append(f"  Section: {cit.section_heading}")
            lines.append(f"  Link: {cit.citation_url}")
        else:
            lines.append(f"[{copy['not_in_help']}]")
            lines.append(help_answer.answer)
            lines.append(copy["contact_route"].format(url=help_answer.fallback_contact_url))
        return "\n".join(lines)

    if intent.route == Route.PRODUCT_SEARCH and search_result is not None:
        if search_result.exact_matches:
            header_key = {
                "warm_helpful": "exact_header_warm",
                "brisk_minimal": "exact_header_brisk",
                "stylist_advisor": "exact_header_stylist",
            }[cfg.persona]
            if cfg.verbosity != "terse":
                lines.append(copy[header_key])
            shown = search_result.exact_matches[: cfg.max_results]
            for item in shown:
                lines.append(_format_variant_line(item, cfg, copy))
            remaining = search_result.total_exact_count - len(shown)
            if remaining > 0 and cfg.verbosity != "terse":
                lines.append(copy["more_note"].format(n=remaining))
            return "\n".join(lines)

        # Honest empty result + explicit relaxation
        lines.append(copy["no_exact"])
        if search_result.out_of_stock_exact_matches:
            first_oos = search_result.out_of_stock_exact_matches[0]
            lines.append(
                copy["oos_note"].format(
                    n=len(search_result.out_of_stock_exact_matches),
                    sku=first_oos.sku,
                    cur=cur,
                    price=first_oos.price,
                )
            )
        if cfg.include_relaxations and search_result.relaxations:
            lines.append("")
            lines.append(copy["relax_header"])
            for grp in search_result.relaxations[: cfg.max_relaxation_options]:
                lines.append(f"* {grp.explanation}:")
                for item in grp.matches[: cfg.max_results]:
                    lines.append("  " + _format_variant_line(item, cfg, copy).replace("\n  ", "\n    "))
        return "\n".join(lines)

    lines.append(copy["ambiguous_reply"])
    return "\n".join(lines)
