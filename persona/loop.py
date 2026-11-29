"""The Actor–Critic loop for one user question (assignment Part C)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from persona.actor import ActorFn
from persona.config import MAX_ATTEMPTS
from persona.critic import CriticFn, Evaluation, EvaluationError
from persona.llm import QuotaExceededError
from persona.prompts import Message
from persona.sources import Sources


class Status(str, Enum):
    APPROVED = "APPROVED"
    EXHAUSTED = "EXHAUSTED"
    ERROR = "ERROR"


EXHAUSTED_MESSAGE = (
    "לא התקבלה תשובה מאושרת לשאלה זו במסגרת מגבלת {n} הניסיונות, ולכן לא מוצגת תשובה. "
    "אפשר לנסח את השאלה מחדש או לשאול שאלה אחרת."
)
ERROR_LLM_MESSAGE = (
    "אירעה שגיאה טכנית בפנייה למודל השפה, ולכן הטיפול בשאלה הופסק ולא מוצגת תשובה. "
    "אפשר לנסות שוב בעוד רגע."
)
ERROR_QUOTA_MESSAGE = (
    "חרגנו ממכסת הקריאות של מודל השפה, ולכן הטיפול בשאלה הופסק ולא מוצגת תשובה. "
    "אפשר לנסות שוב בעוד דקה (או מחר, אם המכסה היומית נוצלה)."
)
ERROR_EVALUATION_MESSAGE = (
    "אירעה שגיאה טכנית: פלט המעריך לא היה תקין, ולכן התשובה לא אושרה ולא מוצגת. "
    "אפשר לנסות לשאול שוב."
)


@dataclass
class TurnResult:
    """Two histories on purpose:
    - `history` is what the LLMs see next time: user questions + APPROVED answers only.
      EXHAUSTED/ERROR turns are left out, so a refusal or error text never becomes "something I said".
    - `display_turn` is what the chat UI appends for every turn, whatever the status:
      the user's question and the message shown (approved answer, or the exhausted/error notice).
    """

    status: Status
    shown_to_user: str  # the approved answer, or the Hebrew exhausted/error message
    history: list[Message]  # LLM conversation history to use for the next question
    display_turn: list[Message]  # [user question, shown message] for the visible chat
    audit: dict[str, Any] = field(default_factory=dict)


def _error_message(exc: Exception) -> str:
    if isinstance(exc, EvaluationError):
        return ERROR_EVALUATION_MESSAGE
    if isinstance(exc, QuotaExceededError):
        return ERROR_QUOTA_MESSAGE
    return ERROR_LLM_MESSAGE


def run_turn(
    question: str,
    history: list[Message],
    sources: Sources,
    *,
    actor: ActorFn,
    critic: CriticFn,
    models: dict[str, Any],
    scenario_id: str | None = None,
    forced_first_draft: str | None = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> TurnResult:
    """Generate -> evaluate -> (approve | revise with feedback | stop). The counter is local to this call.

    `history` holds only user questions and approved answers; it is never mutated. On APPROVED the
    returned history has the new question/answer pair appended; otherwise it is returned unchanged
    (see TurnResult for how the UI still shows EXHAUSTED/ERROR turns).
    """
    started = time.perf_counter()
    audit: dict[str, Any] = {
        "scenario_id": scenario_id,
        "question": question,
        "end_status": None,
        "models": models,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "forced_first_draft": forced_first_draft is not None,
        "final_shown_to_user": None,
        "attempts": [],
    }

    def finish(status: Status, shown: str, new_history: list[Message]) -> TurnResult:
        audit["end_status"] = status.value
        audit["final_shown_to_user"] = shown
        audit["total_duration_ms"] = round((time.perf_counter() - started) * 1000)
        display_turn = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": shown},
        ]
        return TurnResult(
            status=status,
            shown_to_user=shown,
            history=new_history,
            display_turn=display_turn,
            audit=audit,
        )

    def fail(attempt: dict[str, Any], stage: str, exc: Exception) -> TurnResult:
        attempt["evaluation_completed"] = False
        attempt["error"] = f"{stage} failed: {type(exc).__name__}: {exc}"
        if isinstance(exc, EvaluationError):
            attempt["raw_evaluator_output"] = exc.raw
            attempt["fence_stripped"] = exc.fence_stripped
            attempt["critic_call"] = exc.meta.to_dict() if exc.meta else None
        return finish(Status.ERROR, _error_message(exc), list(history))

    rejected: str | None = None
    feedback: str | None = None

    for number in range(1, max_attempts + 1):
        attempt: dict[str, Any] = {"attempt_number": number}
        audit["attempts"].append(attempt)

        # 1. Generate (or inject the controlled flawed draft for scenario 4).
        if number == 1 and forced_first_draft is not None:
            candidate = forced_first_draft
            attempt["candidate_source"] = "forced_first_draft"
            attempt["actor_call"] = None
        else:
            attempt["candidate_source"] = "actor" if rejected is None else "actor_revision"
            try:
                actor_result = actor(
                    question=question,
                    history=list(history),
                    sources=sources,
                    rejected=rejected,
                    feedback=feedback,
                )
            except Exception as exc:  # any LLM/SDK failure is a technical error
                attempt["candidate_answer"] = None
                return fail(attempt, "actor", exc)
            candidate = actor_result.text
            attempt["actor_call"] = actor_result.meta.to_dict() if actor_result.meta else None
        attempt["candidate_answer"] = candidate

        # 2. Evaluate, with explicit validation inside the critic (parse_evaluation).
        try:
            critic_result = critic(
                question=question, candidate=candidate, history=list(history), sources=sources
            )
            evaluation = critic_result.evaluation
            if not isinstance(evaluation, Evaluation):
                raise EvaluationError(
                    f"critic returned {type(evaluation).__name__}, not Evaluation", raw=repr(evaluation)
                )
        except Exception as exc:
            return fail(attempt, "critic", exc)

        attempt["evaluation_completed"] = True
        attempt["evaluation"] = evaluation.model_dump()
        attempt["fence_stripped"] = critic_result.fence_stripped
        attempt["critic_call"] = critic_result.meta.to_dict() if critic_result.meta else None

        # 3. Branch on the validated boolean only.
        if evaluation.is_acceptable:
            new_history = [
                *history,
                {"role": "user", "content": question},
                {"role": "assistant", "content": candidate},
            ]
            return finish(Status.APPROVED, candidate, new_history)

        # 4. Rejected: the next attempt gets this answer and its feedback.
        rejected, feedback = candidate, evaluation.feedback

    # 5. Every attempt was rejected: never show a rejected draft.
    return finish(Status.EXHAUSTED, EXHAUSTED_MESSAGE.format(n=max_attempts), list(history))
