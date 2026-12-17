"""Unified LLM and embedding client with fail-fast checks, retries, and telemetry."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from nushop.config import ProviderSettings, load_provider_settings


class ProviderUnavailableError(RuntimeError):
    """Raised when no LLM provider is configured or reachable."""


# Approximate USD per 1M tokens for common hosted defaults (0.0 for local/free tier)
_COST_PER_M_TOKENS: Dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


@dataclass
class UsageAccumulator:
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    provider: str = "none"
    model: str = "none"

    def record(self, provider: str, model: str, prompt_toks: int, comp_toks: int) -> None:
        self.llm_calls += 1
        self.provider = provider
        self.model = model
        self.prompt_tokens += prompt_toks
        self.completion_tokens += comp_toks
        if provider == "ollama":
            return
        in_rate, out_rate = _COST_PER_M_TOKENS.get(model, (0.0, 0.0))
        self.estimated_cost_usd += (prompt_toks * in_rate + comp_toks * out_rate) / 1_000_000.0


def _extract_json(text: str) -> Dict[str, Any]:
    """Parse JSON even if wrapped in markdown fences or preamble."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


@dataclass
class LLMClient:
    settings: ProviderSettings = field(default_factory=load_provider_settings)
    active_provider: str = field(init=False)
    active_model: str = field(init=False)
    usage: UsageAccumulator = field(default_factory=UsageAccumulator)

    def __post_init__(self) -> None:
        self.active_provider, self.active_model = self._resolve_provider()

    def _resolve_provider(self) -> tuple[str, str]:
        req = self.settings.llm_provider
        if req == "gemini":
            if not self.settings.gemini_api_key:
                raise ProviderUnavailableError(
                    "LLM_PROVIDER=gemini but GEMINI_API_KEY is empty. Set GEMINI_API_KEY in .env."
                )
            return "gemini", self.settings.gemini_model

        if req == "openai_compatible":
            if not self.settings.openai_api_key:
                raise ProviderUnavailableError(
                    "LLM_PROVIDER=openai_compatible but OPENAI_API_KEY is empty. Set OPENAI_API_KEY in .env."
                )
            return "openai_compatible", self.settings.openai_model

        if req == "ollama":
            self._assert_ollama_reachable()
            return "ollama", self.settings.ollama_model

        # Auto-detection order: Gemini -> OpenAI-compatible -> local Ollama
        if self.settings.gemini_api_key:
            return "gemini", self.settings.gemini_model
        if self.settings.openai_api_key:
            return "openai_compatible", self.settings.openai_model
        if self._is_ollama_reachable():
            return "ollama", self.settings.ollama_model

        raise ProviderUnavailableError(
            "No reachable LLM provider found. Set GEMINI_API_KEY or OPENAI_API_KEY in .env "
            f"(see .env.example), or start local Ollama at {self.settings.ollama_base_url}."
        )

    def _is_ollama_reachable(self) -> bool:
        try:
            resp = httpx.get(f"{self.settings.ollama_base_url}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def _assert_ollama_reachable(self) -> None:
        if not self._is_ollama_reachable():
            raise ProviderUnavailableError(
                f"Ollama is unreachable at {self.settings.ollama_base_url}. "
                "Start it with `ollama serve` or configure GEMINI_API_KEY / OPENAI_API_KEY in .env."
            )

    def reset_turn_usage(self) -> None:
        self.usage = UsageAccumulator(provider=self.active_provider, model=self.active_model)

    def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        """Execute a chat completion with retries and fail-fast connection errors."""
        last_err: Optional[Exception] = None
        for attempt in range(self.settings.max_retries):
            try:
                if self.active_provider == "gemini":
                    return self._gemini_chat(system_prompt, user_prompt, temperature, json_mode)
                if self.active_provider == "openai_compatible":
                    return self._openai_chat(system_prompt, user_prompt, temperature, json_mode)
                return self._ollama_chat(system_prompt, user_prompt, temperature, json_mode)
            except httpx.HTTPStatusError as exc:
                last_err = exc
                status = exc.response.status_code
                if status in (429, 500, 502, 503, 504) and attempt + 1 < self.settings.max_retries:
                    time.sleep(min(8.0, 1.5 * (2 ** attempt)))
                    continue
                raise ProviderUnavailableError(
                    f"Provider '{self.active_provider}' returned HTTP {status}: "
                    f"{exc.response.text[:300]}"
                ) from exc
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt + 1 < self.settings.max_retries:
                    time.sleep(1.0)
                    continue
                raise ProviderUnavailableError(
                    f"Provider '{self.active_provider}' is unreachable: {exc}"
                ) from exc

        raise ProviderUnavailableError(f"Provider '{self.active_provider}' failed: {last_err}")

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Execute a chat completion expecting a JSON object."""
        raw = self.chat_text(system_prompt, user_prompt, temperature=temperature, json_mode=True)
        try:
            return _extract_json(raw)
        except json.JSONDecodeError as exc:
            # One concise repair pass if the model emitted malformed JSON
            repair_prompt = (
                "Your previous output was not valid JSON. Return ONLY a single valid JSON object "
                "matching the requested schema, with no commentary.\n\nPrevious output:\n"
                + raw[:1500]
            )
            repaired = self.chat_text(
                "You output strictly valid JSON objects.",
                repair_prompt,
                temperature=0.0,
                json_mode=True,
            )
            try:
                return _extract_json(repaired)
            except json.JSONDecodeError:
                raise ValueError(f"Model failed to return valid JSON: {exc}; raw={raw[:300]}") from exc

    def _gemini_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.active_model}:generateContent"
        )
        gen_cfg: Dict[str, Any] = {"temperature": temperature}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        resp = httpx.post(
            url,
            params={"key": self.settings.gemini_api_key},
            json=payload,
            timeout=self.settings.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usageMetadata") or {}
        self.usage.record(
            "gemini",
            self.active_model,
            int(usage.get("promptTokenCount", 0)),
            int(usage.get("candidatesTokenCount", 0)),
        )
        candidates = data.get("candidates") or []
        if not candidates:
            raise ValueError(f"Gemini returned no candidates: {data}")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts).strip()

    def _openai_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        url = f"{self.settings.openai_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.active_model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        resp = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.settings.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        self.usage.record(
            "openai_compatible",
            self.active_model,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )
        return data["choices"][0]["message"]["content"].strip()

    def _ollama_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        url = f"{self.settings.ollama_base_url}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.active_model,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": 320},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"

        resp = httpx.post(url, json=payload, timeout=self.settings.timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
        self.usage.record(
            "ollama",
            self.active_model,
            int(data.get("prompt_eval_count", 0)),
            int(data.get("eval_count", 0)),
        )
        return (data.get("message") or {}).get("content", "").strip()

    def embed_texts(self, texts: List[str]) -> Optional[List[List[float]]]:
        """Return dense embeddings if supported & configured; otherwise None for BM25 fallback."""
        if not texts:
            return []
        try:
            if self.active_provider == "gemini" and self.settings.gemini_embed_model:
                return self._gemini_batch_embed(texts)
            if self.active_provider == "openai_compatible" and self.settings.openai_embed_model:
                return self._openai_embed(texts)
            if self.active_provider == "ollama" and self.settings.ollama_embed_model:
                return self._ollama_embed(texts)
        except Exception:
            return None
        return None

    def _gemini_batch_embed(self, texts: List[str]) -> List[List[float]]:
        model_path = f"models/{self.settings.gemini_embed_model}"
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:batchEmbedContents"
        vectors: List[List[float]] = []
        # Gemini batchEmbedContents accepts up to 100 requests per call
        for i in range(0, len(texts), 100):
            chunk = texts[i : i + 100]
            payload = {
                "requests": [
                    {"model": model_path, "content": {"parts": [{"text": t}]}}
                    for t in chunk
                ]
            }
            resp = httpx.post(
                url,
                params={"key": self.settings.gemini_api_key},
                json=payload,
                timeout=self.settings.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            vectors.extend(item["values"] for item in data["embeddings"])
        return vectors

    def _openai_embed(self, texts: List[str]) -> List[List[float]]:
        url = f"{self.settings.openai_base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        resp = httpx.post(
            url,
            headers=headers,
            json={"model": self.settings.openai_embed_model, "input": texts},
            timeout=self.settings.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        ordered = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in ordered]

    def _ollama_embed(self, texts: List[str]) -> List[List[float]]:
        url = f"{self.settings.ollama_base_url}/api/embed"
        resp = httpx.post(
            url,
            json={"model": self.settings.ollama_embed_model, "input": texts},
            timeout=self.settings.timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json()["embeddings"]
