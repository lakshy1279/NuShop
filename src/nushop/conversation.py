"""Multi-turn conversation state manager for follow-up constraint refinement."""

from __future__ import annotations

from typing import Optional

from nushop.models import HardConstraints, ParsedIntent, Route, SoftPreferences


def merge_intents(prior: Optional[ParsedIntent], delta: ParsedIntent) -> ParsedIntent:
    """Merge a follow-up delta intent onto a prior product-search intent."""
    if (
        prior is None
        or prior.route != Route.PRODUCT_SEARCH
        or delta.route != Route.PRODUCT_SEARCH
        or delta.clear_previous_filters
        or not delta.is_followup_delta
    ):
        return delta

    prior_hard = prior.hard.model_dump()
    delta_hard = delta.hard.model_dump()

    if delta.hard.category and prior.hard.category and delta.hard.category != prior.hard.category:
        return delta

    merged_hard = dict(prior_hard)
    for key, val in delta_hard.items():
        if key == "excluded_traits":
            if val:
                existing = list(merged_hard.get("excluded_traits") or [])
                for item in val:
                    if item not in existing:
                        existing.append(item)
                merged_hard["excluded_traits"] = existing
        elif val is not None:
            merged_hard[key] = val

    merged_soft = SoftPreferences(
        sort_by=delta.soft.sort_by or prior.soft.sort_by,
        occasion_group=delta.soft.occasion_group or prior.soft.occasion_group,
        avoid_flashy=delta.soft.avoid_flashy or prior.soft.avoid_flashy,
        keywords=list(dict.fromkeys(prior.soft.keywords + delta.soft.keywords)),
    )

    return ParsedIntent(
        raw_message=f"{prior.raw_message} -> {delta.raw_message}",
        route=Route.PRODUCT_SEARCH,
        hard=HardConstraints(**merged_hard),
        soft=merged_soft,
        is_followup_delta=True,
        parser_source=delta.parser_source,
        reasoning_note=delta.reasoning_note,
    )


class ConversationSession:
    """Holds per-conversation active product-search state across turns."""

    def __init__(self) -> None:
        self.last_product_intent: Optional[ParsedIntent] = None

    def reset(self) -> None:
        self.last_product_intent = None

    def apply_turn(self, intent: ParsedIntent) -> ParsedIntent:
        merged = merge_intents(self.last_product_intent, intent)
        if merged.route == Route.PRODUCT_SEARCH:
            self.last_product_intent = merged
        return merged
