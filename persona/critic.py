"""The Critic: evaluates a candidate answer and returns a Pydantic-validated Evaluation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from persona.config import MOCK_CRITIC_LABEL, Settings
from persona.llm import CallMeta, ChatClient
from persona.prompts import Message, build_critic_messages
from persona.sources import Sources


class Evaluation(BaseModel):
    """The Critic's structured output. Both fields are required."""

    # strict: "true" (a string) is NOT coerced to True; forbid: no unexpected fields.
    model_config = ConfigDict(strict=True, extra="forbid")

    is_acceptable: bool
    feedback: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


EVALUATION_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "Evaluation",
        "strict": True,
        "schema": Evaluation.model_json_schema(),
    },
}


class EvaluationError(ValueError):
    """The Critic's output could not be parsed/validated as Evaluation. Never an approval."""

    def __init__(
        self, message: str, raw: str, meta: CallMeta | None = None, fence_stripped: bool = False
    ) -> None:
        super().__init__(message)
        self.raw = raw
        self.meta = meta
        self.fence_stripped = fence_stripped


@dataclass(frozen=True)
class CriticResult:
    evaluation: Evaluation
    raw: str  # exactly what the model returned (before any fence stripping)
    meta: CallMeta | None = None  # None for fakes and the mock
    fence_stripped: bool = False


class CriticFn(Protocol):
    def __call__(
        self,
        *,
        question: str,
        candidate: str,
        history: list[Message],
        sources: Sources,
    ) -> CriticResult: ...


# The whole output wrapped in exactly one ```json ... ``` block, with only whitespace around it.
_JSON_FENCE = re.compile(
    r"\A\s*```json[ \t]*\r?\n(?P<body>.*?)\r?\n[ \t]*```\s*\Z", re.DOTALL | re.IGNORECASE
)


def strip_json_fence(raw: str) -> tuple[str, bool]:
    """Remove ONE outer ```json fence that wraps the entire output. Nothing else is cleaned up:
    text outside the fence, a bare ``` fence, or a second (nested) fence still fail validation."""
    match = _JSON_FENCE.match(raw)
    return (match.group("body"), True) if match else (raw, False)


def parse_evaluation(raw: str, meta: CallMeta | None = None) -> tuple[Evaluation, bool]:
    """Explicit Pydantic validation of the model output. Returns (evaluation, fence_stripped).

    Raises EvaluationError on any problem; a failure is never treated as approval.
    """
    text, fence_stripped = strip_json_fence(raw)
    try:
        return Evaluation.model_validate_json(text), fence_stripped
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in exc.errors()
        )
        raise EvaluationError(
            f"Evaluator output failed validation: {problems}", raw, meta, fence_stripped
        ) from exc


def evaluate(
    question: str,
    candidate: str,
    history: list[Message],
    sources: Sources,
    *,
    llm: ChatClient,
    model: str,
    reasoning_effort: str | None = None,
) -> CriticResult:
    """One Critic call: request JSON matching Evaluation, then validate it explicitly."""
    messages = build_critic_messages(question, candidate, history, sources)
    result = llm.chat(
        model=model,
        messages=messages,
        reasoning_effort=reasoning_effort,
        response_format=EVALUATION_RESPONSE_FORMAT,
    )
    evaluation, fence_stripped = parse_evaluation(result.text, result.meta)
    return CriticResult(
        evaluation=evaluation, raw=result.text, meta=result.meta, fence_stripped=fence_stripped
    )


def make_critic(llm: ChatClient, settings: Settings) -> CriticFn:
    return partial(
        evaluate,
        llm=llm,
        model=settings.critic_model,
        reasoning_effort=settings.critic_reasoning_effort,
    )


class MockRejectingCritic:
    """Control-flow test double (scenario 5): rejects every candidate, without calling an LLM.

    Its output still goes through parse_evaluation, so the same validation path is exercised.
    """

    label = MOCK_CRITIC_LABEL

    def __init__(self) -> None:
        self.calls = 0

    def __call__(
        self,
        *,
        question: str,
        candidate: str,
        history: list[Message],
        sources: Sources,
    ) -> CriticResult:
        self.calls += 1
        raw = json.dumps(
            {
                "is_acceptable": False,
                "feedback": (
                    f"MOCK: דחייה אוטומטית מספר {self.calls} לבדיקת זרימת הבקרה. "
                    "התשובה לא נבדקה בפועל מול המקורות."
                ),
            },
            ensure_ascii=False,
        )
        evaluation, _ = parse_evaluation(raw)
        return CriticResult(evaluation=evaluation, raw=raw, meta=None)
