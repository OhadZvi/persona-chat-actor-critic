"""The Actor: generates a candidate answer as the person, from sources + history (+ feedback)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Protocol

from persona.config import Settings
from persona.llm import CallMeta, ChatClient
from persona.prompts import Message, build_actor_messages
from persona.sources import Sources


@dataclass(frozen=True)
class ActorResult:
    text: str
    meta: CallMeta | None = None  # None for fakes in tests


class ActorFn(Protocol):
    def __call__(
        self,
        *,
        question: str,
        history: list[Message],
        sources: Sources,
        rejected: str | None,
        feedback: str | None,
    ) -> ActorResult: ...


def generate(
    question: str,
    history: list[Message],
    sources: Sources,
    rejected: str | None = None,
    feedback: str | None = None,
    *,
    llm: ChatClient,
    model: str,
    reasoning_effort: str | None = None,
) -> ActorResult:
    """One Actor call. On a revision, `rejected` and `feedback` are both set."""
    messages = build_actor_messages(question, history, sources, rejected, feedback)
    result = llm.chat(model=model, messages=messages, reasoning_effort=reasoning_effort)
    return ActorResult(text=result.text, meta=result.meta)


def make_actor(llm: ChatClient, settings: Settings) -> ActorFn:
    return partial(
        generate,
        llm=llm,
        model=settings.actor_model,
        reasoning_effort=settings.actor_reasoning_effort,
    )
