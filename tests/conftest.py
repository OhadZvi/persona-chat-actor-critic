"""Test doubles. Nothing here touches the network."""

from __future__ import annotations

import json
import socket
from typing import Any

import pytest

from persona.actor import ActorResult
from persona.critic import CriticResult, parse_evaluation
from persona.llm import CallMeta, ChatResult
from persona.sources import Source, Sources


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any test tries to open a network connection."""

    def guard(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Network access is not allowed in tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    monkeypatch.setattr(socket, "getaddrinfo", guard)


@pytest.fixture
def sources() -> Sources:
    return Sources(
        files=(
            Source("linkedin.txt", "*** SAMPLE PROFILE – FICTIONAL ***\nBackend Developer at Routely\nPython, Go"),
            Source("summary.txt", "*** SAMPLE PROFILE – FICTIONAL ***\nI like bouldering."),
        )
    )


MODELS = {"actor": "fake-actor", "actor_reasoning_effort": None, "critic": "fake-critic",
          "critic_reasoning_effort": None}


class FakeActor:
    """Returns scripted answers (or raises a scripted exception) and records every call."""

    def __init__(self, *outputs: str | Exception) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> ActorResult:
        self.calls.append(kwargs)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return ActorResult(text=out)


class FakeCritic:
    """Returns scripted raw evaluator outputs, validated through the real parse_evaluation."""

    def __init__(self, *outputs: str | tuple[bool, str] | Exception) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> CriticResult:
        self.calls.append(kwargs)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        raw = out if isinstance(out, str) else json.dumps(
            {"is_acceptable": out[0], "feedback": out[1]}, ensure_ascii=False
        )
        evaluation, fence_stripped = parse_evaluation(raw)
        return CriticResult(evaluation=evaluation, raw=raw, fence_stripped=fence_stripped)


def accept(feedback: str = "נתמך ב-linkedin.txt:2") -> tuple[bool, str]:
    return (True, feedback)


def reject(feedback: str) -> tuple[bool, str]:
    return (False, feedback)


class FakeChatClient:
    """Stands in for LLMClient: returns scripted text and records the messages it was sent."""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> ChatResult:
        self.calls.append(kwargs)
        meta = CallMeta(model=kwargs["model"], reasoning_effort=kwargs.get("reasoning_effort"),
                        latency_ms=5, wait_ms=0, retries=0, retry_reason=None)
        return ChatResult(text=self.texts.pop(0), meta=meta)
