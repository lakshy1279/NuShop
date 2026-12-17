"""End-to-end NuShop Shopping Assistant orchestrator."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from nushop.catalog_enrichment import load_or_build_enriched_catalog
from nushop.catalog_search import CatalogSearchEngine
from nushop.config import (
    CACHE_DIR,
    CATALOG_PATH,
    DEFAULT_CONFIG_PATH,
    HELP_CENTRE_DIR,
    AssistantBehaviorConfig,
    load_behavior_config,
)
from nushop.conversation import ConversationSession
from nushop.help_desk import HelpDeskEngine
from nushop.llm_client import LLMClient
from nushop.models import AssistantResponse, Route, TurnTelemetry
from nushop.nlu import parse_message
from nushop.responder import format_response


class NuShopAssistant:
    """Coordinates NLU, deterministic catalog search, help desk QA, and response rendering."""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config_path: Path = DEFAULT_CONFIG_PATH,
        catalog_path: Path = CATALOG_PATH,
        help_dir: Path = HELP_CENTRE_DIR,
        cache_dir: Path = CACHE_DIR,
        force_rebuild_index: bool = False,
    ) -> None:
        self.config_path = config_path
        self.llm_client = llm_client or LLMClient()
        self.products = load_or_build_enriched_catalog(
            catalog_path=catalog_path,
            cache_dir=cache_dir,
            force_rebuild=force_rebuild_index,
        )
        self.search_engine = CatalogSearchEngine(
            products=self.products,
            llm_client=self.llm_client,
            cache_dir=cache_dir,
        )
        self.help_desk = HelpDeskEngine(
            llm_client=self.llm_client,
            help_dir=help_dir,
            cache_dir=cache_dir,
        )
        self.session = ConversationSession()

    def reset_session(self) -> None:
        self.session.reset()

    def handle_message(
        self,
        message: str,
        behavior_cfg: Optional[AssistantBehaviorConfig] = None,
    ) -> AssistantResponse:
        t0 = time.perf_counter()
        self.llm_client.reset_turn_usage()
        cfg = behavior_cfg or load_behavior_config(self.config_path)

        raw_intent = parse_message(
            message=message,
            llm_client=self.llm_client,
            prior_intent=self.session.last_product_intent,
        )
        intent = self.session.apply_turn(raw_intent)

        search_result = None
        help_answer = None
        if intent.route == Route.PRODUCT_SEARCH:
            search_result = self.search_engine.search(
                intent=intent,
                in_stock_only_default=cfg.in_stock_only_default,
                include_relaxations=cfg.include_relaxations,
                max_relaxation_options=cfg.max_relaxation_options,
            )
        elif intent.route == Route.HELP_DESK:
            help_answer = self.help_desk.answer(message)

        rendered = format_response(
            intent=intent,
            cfg=cfg,
            search_result=search_result,
            help_answer=help_answer,
            contact_url=self.help_desk.contact_url,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        u = self.llm_client.usage
        telemetry = TurnTelemetry(
            latency_ms=round(elapsed_ms, 1),
            llm_calls=u.llm_calls,
            prompt_tokens=u.prompt_tokens,
            completion_tokens=u.completion_tokens,
            estimated_cost_usd=round(u.estimated_cost_usd, 6),
            provider=u.provider,
            model=u.model,
        )
        return AssistantResponse(
            message=message,
            intent=intent,
            search_result=search_result,
            help_answer=help_answer,
            rendered_text=rendered,
            telemetry=telemetry,
        )
