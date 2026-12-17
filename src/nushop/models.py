"""Canonical Pydantic data models for NuShop Shopping Assistant."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class Route(str, Enum):
    PRODUCT_SEARCH = "product_search"
    HELP_DESK = "help_desk"
    OUT_OF_SCOPE = "out_of_scope"
    GREETING_OR_FEEDBACK = "greeting_or_feedback"
    AMBIGUOUS_FOLLOWUP = "ambiguous_followup"


class HardConstraints(BaseModel):
    """Constraints that must hold strictly on every returned variant."""

    category: Optional[Literal["Shirts", "Trousers", "Kurtas", "Dresses"]] = None
    gender: Optional[Literal["Men", "Women"]] = None
    brand: Optional[str] = None
    color: Optional[str] = None
    size: Optional[str] = None
    waist: Optional[int] = None
    inseam: Optional[int] = None
    max_price: Optional[int] = None
    min_price: Optional[int] = None
    relative_price: Optional[Literal["not_expensive", "budget"]] = None
    material: Optional[str] = None
    sleeve: Optional[str] = None
    fit: Optional[str] = None
    cut: Optional[str] = None
    pattern: Optional[str] = None
    work: Optional[str] = None
    embellishment: Optional[str] = None
    occasion: Optional[str] = None
    rise: Optional[str] = None
    length: Optional[str] = None
    pockets: Optional[int] = None
    in_stock_only: Optional[bool] = None
    excluded_traits: List[str] = Field(default_factory=list)


class SoftPreferences(BaseModel):
    """Non-strict mood, style, occasion hints, and sorting preferences."""

    sort_by: Optional[Literal["price_asc", "price_desc", "relevance"]] = None
    occasion_group: Optional[List[str]] = None
    avoid_flashy: bool = False
    keywords: List[str] = Field(default_factory=list)


class ParsedIntent(BaseModel):
    """Structured intermediate representation of one shopper message."""

    raw_message: str
    route: Route
    hard: HardConstraints = Field(default_factory=HardConstraints)
    soft: SoftPreferences = Field(default_factory=SoftPreferences)
    help_topic: Optional[str] = None
    is_followup_delta: bool = False
    clear_previous_filters: bool = False
    parser_source: str = "llm"
    reasoning_note: Optional[str] = None

    def active_constraint_labels(self, in_stock_default: bool = True) -> List[str]:
        """Human-readable constraint tags for display and debugging."""
        labels: List[str] = []
        h = self.hard
        if h.category:
            labels.append(f"category = {h.category}")
        if h.gender:
            labels.append(f"gender = {h.gender}")
        if h.color:
            labels.append(f"color = {h.color}")
        if h.size:
            labels.append(f"size = {h.size}")
        if h.waist is not None:
            labels.append(f"waist = {h.waist}")
        if h.inseam is not None:
            labels.append(f"inseam = {h.inseam}")
        if h.material:
            labels.append(f"material = {h.material}")
        if h.sleeve:
            labels.append(f"sleeve = {h.sleeve}")
        if h.fit:
            labels.append(f"fit = {h.fit}")
        if h.cut:
            labels.append(f"cut = {h.cut}")
        if h.pattern:
            labels.append(f"pattern = {h.pattern}")
        if h.work:
            labels.append(f"work = {h.work}")
        if h.embellishment:
            labels.append(f"embellishment = {h.embellishment}")
        if h.occasion:
            labels.append(f"occasion = {h.occasion}")
        if h.brand:
            labels.append(f"brand = {h.brand}")
        if h.max_price is not None:
            labels.append(f"price <= {h.max_price}")
        if h.min_price is not None:
            labels.append(f"price >= {h.min_price}")
        if h.relative_price == "not_expensive":
            labels.append("price <= category median (not expensive)")
        for trait in h.excluded_traits:
            labels.append(f"exclude = {trait}")
        stock_flag = h.in_stock_only if h.in_stock_only is not None else in_stock_default
        if stock_flag:
            labels.append("stock > 0")
        if self.soft.sort_by == "price_asc":
            labels.append("sort = cheapest")
        if self.soft.avoid_flashy:
            labels.append("mood = not too flashy")
        if self.soft.occasion_group:
            labels.append(f"occasion_hint = {'/'.join(self.soft.occasion_group)}")
        return labels


class EnrichedVariant(BaseModel):
    sku: str
    options: Dict[str, Any] = Field(default_factory=dict)
    mrp: Optional[int] = None
    price: int
    stock: int
    inferred_options: Dict[str, Any] = Field(default_factory=dict)


class EnrichedProduct(BaseModel):
    product_id: str
    title: str
    brand: Optional[str] = None
    category: Optional[str] = None
    gender: Optional[str] = None
    category_path: List[Optional[str]] = Field(default_factory=list)
    attributes: Dict[str, Any] = Field(default_factory=dict)
    inferred_attributes: Dict[str, Any] = Field(default_factory=dict)
    description: str
    sanitized_description: str
    injection_flagged: bool = False
    is_unstructured_source: bool = False
    variants: List[EnrichedVariant] = Field(default_factory=list)


class MatchedVariant(BaseModel):
    product_id: str
    title: str
    brand: Optional[str]
    category: Optional[str]
    sku: str
    options: Dict[str, Any]
    attributes: Dict[str, Any]
    mrp: Optional[int]
    price: int
    stock: int
    score: float = 0.0
    match_notes: List[str] = Field(default_factory=list)


class RelaxationGroup(BaseModel):
    relaxed_constraints: List[str]
    explanation: str
    matches: List[MatchedVariant] = Field(default_factory=list)


class SearchResult(BaseModel):
    exact_matches: List[MatchedVariant] = Field(default_factory=list)
    total_exact_count: int = 0
    out_of_stock_exact_matches: List[MatchedVariant] = Field(default_factory=list)
    relaxations: List[RelaxationGroup] = Field(default_factory=list)
    applied_constraints: List[str] = Field(default_factory=list)
    note: Optional[str] = None


class HelpSection(BaseModel):
    article_id: str
    title: str
    url: str
    last_updated: str
    version: int
    status: str
    superseded_by: Optional[str] = None
    section_heading: str
    anchor: str
    citation_url: str
    content: str


class HelpAnswer(BaseModel):
    covered: bool
    answer: str
    citation: Optional[HelpSection] = None
    fallback_contact_url: str = "https://nushop.in/help/contact"
    reason: Optional[str] = None


class TurnTelemetry(BaseModel):
    latency_ms: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    provider: str = "none"
    model: str = "none"


class AssistantResponse(BaseModel):
    message: str
    intent: ParsedIntent
    search_result: Optional[SearchResult] = None
    help_answer: Optional[HelpAnswer] = None
    rendered_text: str
    telemetry: TurnTelemetry = Field(default_factory=TurnTelemetry)
