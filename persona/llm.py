"""Thin wrapper over the OpenAI SDK chat endpoint (used against Gemini's OpenAI-compatible API).

It does exactly three things on top of the SDK:
  1. per-model pacing so we stay under the free-tier RPM,
  2. at most ONE retry on HTTP 429, after the server-suggested delay (bounded),
  3. latency measurement for the audit log.
The SDK's own retries are disabled (max_retries=0) so that the retry budget is explicit here.
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Protocol

import openai

from persona.config import MAX_RETRY_DELAY_S, REQUEST_TIMEOUT_S, Settings

Message = dict[str, str]


class QuotaExceededError(RuntimeError):
    """A 429 that we did not (or could no longer) retry. Always a technical error."""


class EmptyResponseError(RuntimeError):
    """The model returned no text content (e.g. blocked or truncated)."""


@dataclass(frozen=True)
class CallMeta:
    model: str
    reasoning_effort: str | None
    latency_ms: int  # duration of the successful request only
    wait_ms: int  # time spent in pacing and retry sleeps (excluded from latency)
    rate_limit_retries: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChatResult:
    text: str
    meta: CallMeta


class ChatClient(Protocol):
    """What the Actor and Critic need from an LLM. Tests substitute a fake."""

    def chat(
        self,
        *,
        model: str,
        messages: list[Message],
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult: ...


_RETRY_PATTERNS = (
    re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s"),  # google.rpc.RetryInfo
    re.compile(r"retry in (\d+(?:\.\d+)?)\s*s", re.IGNORECASE),  # human-readable message
)


def suggested_retry_delay(error: openai.RateLimitError) -> float | None:
    """Server-suggested wait in seconds, from the Retry-After header or Gemini's RetryInfo."""
    header = error.response.headers.get("retry-after") if error.response is not None else None
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    text = f"{error.body} {error.message}"
    for pattern in _RETRY_PATTERNS:
        match = pattern.search(text)
        if match:
            return float(match.group(1))
    return None


def is_daily_quota(error: openai.RateLimitError) -> bool:
    """Gemini names the violated quota; a per-day quota will not recover within a retry."""
    return "PerDay" in f"{error.body} {error.message}"


class LLMClient:
    """Real ChatClient. One instance per app/script run, passed explicitly to actor and critic."""

    def __init__(
        self,
        settings: Settings,
        *,
        sdk_client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sdk = sdk_client or openai.OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            max_retries=0,
            timeout=REQUEST_TIMEOUT_S,
        )
        self._rpm = settings.rpm_by_model()
        self._sleep = sleep
        self._clock = clock
        self._next_allowed: dict[str, float] = {}

    def min_interval_s(self, model: str) -> float:
        return 60.0 / self._rpm.get(model, min(self._rpm.values()))

    def _pace(self, model: str) -> float:
        """Sleep until this model's next request slot; return seconds slept."""
        wait = self._next_allowed.get(model, 0.0) - self._clock()
        if wait > 0:
            self._sleep(wait)
            return wait
        return 0.0

    def _request(self, model: str, kwargs: dict[str, Any]) -> tuple[Any, float]:
        start = self._clock()
        self._next_allowed[model] = start + self.min_interval_s(model)
        response = self._sdk.chat.completions.create(**kwargs)
        return response, self._clock() - start

    def chat(
        self,
        *,
        model: str,
        messages: list[Message],
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult:
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        if response_format is not None:
            kwargs["response_format"] = response_format

        waited = self._pace(model)
        retries = 0
        try:
            response, elapsed = self._request(model, kwargs)
        except openai.RateLimitError as first:
            delay = suggested_retry_delay(first)
            if delay is None:
                delay = self.min_interval_s(model)
            if is_daily_quota(first) or delay > MAX_RETRY_DELAY_S:
                raise QuotaExceededError(
                    f"429 from {model}, not retried (daily quota or suggested wait {delay:.0f}s "
                    f"> {MAX_RETRY_DELAY_S:.0f}s): {first.message}"
                ) from first
            self._sleep(delay)
            waited += delay
            retries = 1
            try:
                response, elapsed = self._request(model, kwargs)
            except openai.RateLimitError as second:
                raise QuotaExceededError(
                    f"429 from {model} again after one retry ({delay:.0f}s): {second.message}"
                ) from second

        text = response.choices[0].message.content if response.choices else None
        if not text or not text.strip():
            finish = response.choices[0].finish_reason if response.choices else "no choices"
            raise EmptyResponseError(f"{model} returned no text (finish_reason={finish})")

        usage = getattr(response, "usage", None)
        meta = CallMeta(
            model=model,
            reasoning_effort=reasoning_effort,
            latency_ms=round(elapsed * 1000),
            wait_ms=round(waited * 1000),
            rate_limit_retries=retries,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )
        return ChatResult(text=text.strip(), meta=meta)
