"""Live Frontier LLM API client (OpenAI, Anthropic, Google Gemini) via httpx."""

from __future__ import annotations

import os
import re
import time
from typing import Any, Literal

import httpx

from healing_cypher.cypher.schema import GraphSchema
from healing_cypher.healing.schema_diff import SchemaDiffReport
from healing_cypher.models.zero_shot import (
    build_self_healing_repair_prompt,
    build_zero_shot_cypher_prompt,
)

ProviderName = Literal["openai", "anthropic", "gemini"]

# Approximate per-1M token USD pricing for cost reporting
_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "gemini-2.5-flash": (0.15, 0.60),
}


def strip_markdown_cypher(text: str) -> str:
    """Extract clean Cypher from raw LLM output that may contain markdown code blocks."""
    cleaned = text.strip()
    m = re.search(r"```(?:cypher)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
    return cleaned


class FrontierZeroShotClient:
    """Zero-shot & self-healing API client for Frontier LLMs over httpx."""

    def __init__(
        self,
        provider: ProviderName = "openai",
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.provider = provider
        self.model = model
        self.timeout_seconds = timeout_seconds
        env_var = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
        }[provider]
        self.api_key = api_key or os.getenv(env_var, "")

    def is_configured(self) -> bool:
        return bool(self.api_key.strip())

    def generate_cypher(self, question: str, schema: GraphSchema) -> tuple[str, dict[str, Any]]:
        prompt = build_zero_shot_cypher_prompt(question, schema)
        return self._call_provider(prompt)

    def repair_cypher(
        self,
        question: str,
        prev_cypher: str,
        diff: SchemaDiffReport,
        schema: GraphSchema,
        turn: int,
    ) -> tuple[str, dict[str, Any]]:
        del schema, turn
        prompt = build_self_healing_repair_prompt(
            question, prev_cypher, diff.feedback_prompt_block
        )
        return self._call_provider(prompt)

    def _call_provider(self, prompt: str) -> tuple[str, dict[str, Any]]:
        if not self.is_configured():
            raise RuntimeError(
                f"API key missing for provider '{self.provider}'. Set it in .env or environment."
            )
        t0 = time.perf_counter()
        if self.provider == "openai":
            text, in_tok, out_tok = self._call_openai(prompt)
        elif self.provider == "anthropic":
            text, in_tok, out_tok = self._call_anthropic(prompt)
        elif self.provider == "gemini":
            text, in_tok, out_tok = self._call_gemini(prompt)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported provider: {self.provider}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        in_rate, out_rate = _PRICING_PER_1M.get(self.model, (1.0, 3.0))
        cost_usd = (in_tok / 1_000_000.0) * in_rate + (out_tok / 1_000_000.0) * out_rate
        return strip_markdown_cypher(text), {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "latency_ms": latency_ms,
            "cost_usd": cost_usd,
        }

    def _call_openai(self, prompt: str) -> tuple[str, int, int]:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    def _call_anthropic(self, prompt: str) -> tuple[str, int, int]:
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 512,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["content"][0]["text"]
        usage = data.get("usage", {})
        return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))

    def _call_gemini(self, prompt: str) -> tuple[str, int, int]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}"
            f":generateContent?key={self.api_key}"
        )
        resp = httpx.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0},
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        meta = data.get("usageMetadata", {})
        return (
            text,
            int(meta.get("promptTokenCount", 0)),
            int(meta.get("candidatesTokenCount", 0)),
        )
