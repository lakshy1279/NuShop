"""Runtime configuration loader for .env and assistant_config.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CATALOG_PATH = DATA_DIR / "catalog.json"
HELP_CENTRE_DIR = DATA_DIR / "help_centre"
CACHE_DIR = DATA_DIR / ".cache"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "assistant_config.yaml"


class AssistantBehaviorConfig(BaseModel):
    persona: Literal["warm_helpful", "brisk_minimal", "stylist_advisor"] = "warm_helpful"
    language: Literal["en", "hi", "hinglish"] = "en"
    verbosity: Literal["detailed", "normal", "terse"] = "normal"
    max_results: int = Field(default=3, ge=1, le=20)
    currency: str = "INR"
    show_reasoning: bool = True
    in_stock_only_default: bool = True
    include_relaxations: bool = True
    max_relaxation_options: int = Field(default=2, ge=0, le=5)


class ProviderSettings(BaseModel):
    llm_provider: str = "auto"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embed_model: str = "text-embedding-004"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_embed_model: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:latest"
    ollama_embed_model: str = ""
    timeout_seconds: float = 25.0
    max_retries: int = 3
    eval_sleep_seconds: float = 0.25


def load_behavior_config(path: Path | None = None) -> AssistantBehaviorConfig:
    """Load assistant_config.yaml dynamically so config edits apply immediately."""
    cfg_path = path or DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        return AssistantBehaviorConfig()
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return AssistantBehaviorConfig(**raw)


def load_provider_settings(env_path: Path | None = None) -> ProviderSettings:
    """Load environment variables from .env (if present) and OS env."""
    dotenv_file = env_path or (PROJECT_ROOT / ".env")
    if dotenv_file.exists():
        load_dotenv(dotenv_file, override=False)

    return ProviderSettings(
        llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        gemini_embed_model=os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        openai_embed_model=os.getenv("OPENAI_EMBED_MODEL", "").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:latest").strip(),
        ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "").strip(),
        timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "25")),
        max_retries=int(os.getenv("LLM_MAX_RETRIES", "3")),
        eval_sleep_seconds=float(os.getenv("EVAL_SLEEP_SECONDS", "0.25")),
    )
