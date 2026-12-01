"""LLM providers behind one small async interface.

The rest of the code only calls `await llm.complete_json(system, user)`. Which provider answers
is decided by LLM_PROVIDER, so moving from a local model to a hosted one is a config change.

Why async: an LLM call is 1-3 s of waiting for another server. With `async`, the API waits
without holding a thread, so many questions can be waiting at once on one small server.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Protocol

import httpx

from app import config

log = logging.getLogger("app.llm")


@dataclass
class Completion:
    text: str  # the model's reply: a JSON object as text
    prompt_tokens: int = 0  # as counted by the provider (0 if it does not report usage)
    completion_tokens: int = 0  # includes the model's hidden reasoning tokens, if any


class QuotaExceeded(Exception):
    """The provider's quota is used up for longer than a web request should wait."""

    def __init__(self, retry_after_s: float):
        super().__init__(f"LLM quota used up, retry in {retry_after_s:.0f} s")
        self.retry_after_s = retry_after_s


class LLMClient(Protocol):
    name: str

    async def complete_json(self, system: str, user: str) -> Completion: ...


def _json_rejected(resp: httpx.Response) -> bool:
    try:
        return resp.json()["error"]["code"] == "json_validate_failed"
    except (ValueError, KeyError, TypeError):
        return False


class GroqClient:
    """Groq exposes an OpenAI-compatible chat completions API."""

    URL = "https://api.groq.com/openai/v1/chat/completions"
    DEFAULT_MODEL = "openai/gpt-oss-120b"
    MAX_RETRIES = 3
    MAX_WAIT_S = 30  # never keep a web request waiting longer than this per retry

    def __init__(
        self,
        api_key: str,
        model: str = "",
        timeout: float = 60,
        reasoning_effort: str = "",
        transport: httpx.AsyncBaseTransport | None = None,  # tests pass a fake one
    ):
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set (see .env.example)")
        self.api_key = api_key
        self.model = model or self.DEFAULT_MODEL
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort  # gpt-oss: "low" | "medium" | "high"; "" = default
        self.name = f"groq:{self.model}"
        self.transport = transport

    async def complete_json(self, system: str, user: str) -> Completion:
        # Free tier limits: 8,000 tokens/minute AND 200,000 tokens/day (about 70 questions).
        # On 429 Groq says how long to wait (Retry-After). A short wait (per-minute limit) is
        # worth it; a long one (daily limit) is not, so we stop at once and say so.
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as http:
            for attempt in range(self.MAX_RETRIES + 1):
                resp = await http.post(self.URL, headers=self._headers(), json=self._body(system, user))
                if resp.status_code != 429:
                    break
                wait = float(resp.headers.get("retry-after", 2**attempt))
                if wait > self.MAX_WAIT_S:
                    raise QuotaExceeded(wait)
                if attempt == self.MAX_RETRIES:
                    break
                log.warning(
                    "Groq rate limit, waiting %.0f s (retry %d/%d)", wait, attempt + 1, self.MAX_RETRIES
                )
                await asyncio.sleep(wait)
        if resp.status_code == 400 and _json_rejected(resp):
            # In JSON mode Groq checks the reply itself and, if it is not valid JSON, answers
            # 400 "json_validate_failed" instead of returning it. That is a bad reply from the
            # model, not a broken request: hand back what it wrote, so answer_question rejects
            # it like any other invalid reply and gives the model its second attempt.
            log.warning("Groq rejected the model's reply as invalid JSON")
            return Completion(resp.json()["error"].get("failed_generation") or "", 0, 0)
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        return Completion(
            data["choices"][0]["message"]["content"],
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
        )

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _body(self, system: str, user: str) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,  # same question -> (nearly) same answer; we want facts, not creativity
            "response_format": {"type": "json_object"},  # the API guarantees syntactically valid JSON
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body


class OllamaClient:
    """Local models through Ollama (https://ollama.com). Free and offline, but small models on a laptop."""

    DEFAULT_MODEL = "llama3.2:3b"

    def __init__(
        self,
        base_url: str,
        model: str = "",
        timeout: float = 180,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.transport = transport
        self.base_url = base_url.rstrip("/")
        self.model = model or self.DEFAULT_MODEL
        self.timeout = timeout
        self.name = f"ollama:{self.model}"

    async def complete_json(self, system: str, user: str) -> Completion:
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as http:
            resp = await http.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0},
                },
            )
        resp.raise_for_status()
        data = resp.json()
        return Completion(
            data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0)
        )


def get_llm() -> LLMClient:
    if config.LLM_PROVIDER == "groq":
        return GroqClient(config.GROQ_API_KEY, config.LLM_MODEL, reasoning_effort=config.LLM_REASONING_EFFORT)
    if config.LLM_PROVIDER == "ollama":
        return OllamaClient(config.OLLAMA_URL, config.LLM_MODEL)
    raise ValueError(f"unknown LLM_PROVIDER: {config.LLM_PROVIDER!r} (use 'groq' or 'ollama')")
