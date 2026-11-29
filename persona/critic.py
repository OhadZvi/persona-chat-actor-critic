"""The Critic: evaluates a candidate answer and returns a Pydantic-validated Evaluation."""

from __future__ import annotations

import json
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

    def __init__(self, message: str, raw: str, meta: CallMeta | None = None) -> None:
        super().__init__(message)
        self.raw = raw
        self.meta = meta


@dataclass(frozen=True)
class CriticResult:
    evaluation: Evaluation
    raw: str
    meta: CallMeta | None = None  # None for fakes and the mock


class CriticFn(Protocol):
    def __call__(
        self,
        *,
        question: str,
        candidate: str,
        history: list[Message],
        sources: Sources,
    ) -> CriticResult: ...


def parse_evaluation(raw: str, meta: CallMeta | None = None) -> Evaluation:
    """Explicit Pydantic validation of the raw model output. Raises EvaluationError on any problem."""
    try:
        return Evaluation.model_validate_json(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in exc.errors()
        )
        raise EvaluationError(f"Evaluator output failed validation: {problems}", raw, meta) from exc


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
    evaluation = parse_evaluation(result.text, result.meta)
    return CriticResult(evaluation=evaluation, raw=result.text, meta=result.meta)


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
        return CriticResult(evaluation=parse_evaluation(raw), raw=raw, meta=None)
