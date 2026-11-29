"""run_turn control flow, with fake actor/critic (no network)."""

from __future__ import annotations

import json
from functools import partial

import pytest

from conftest import MODELS, FakeActor, FakeChatClient, FakeCritic, accept, reject
from persona import critic as critic_mod
from persona.config import MOCK_CRITIC_LABEL
from persona.critic import MockRejectingCritic
from persona.llm import QuotaExceededError
from persona.loop import (
    ERROR_EVALUATION_MESSAGE,
    ERROR_LLM_MESSAGE,
    ERROR_QUOTA_MESSAGE,
    EXHAUSTED_MESSAGE,
    Status,
    run_turn,
)

Q = "איפה אתה עובד היום?"


def turn(sources, actor, critic, question=Q, history=None, **kw):
    return run_turn(question, history or [], sources, actor=actor, critic=critic, models=MODELS, **kw)


def test_approved_on_first_attempt(sources):
    actor, critic = FakeActor("אני מפתח Backend ב-Routely."), FakeCritic(accept())
    result = turn(sources, actor, critic)

    assert result.status is Status.APPROVED
    assert result.shown_to_user == "אני מפתח Backend ב-Routely."
    assert result.history == [
        {"role": "user", "content": Q},
        {"role": "assistant", "content": "אני מפתח Backend ב-Routely."},
    ]
    assert len(actor.calls) == 1 and actor.calls[0]["rejected"] is None
    a = result.audit
    assert a["end_status"] == "APPROVED" and a["final_shown_to_user"] == result.shown_to_user
    assert a["models"] == MODELS and a["question"] == Q and a["timestamp"]
    assert a["attempts"] == [
        {
            "attempt_number": 1,
            "candidate_source": "actor",
            "actor_call": None,
            "candidate_answer": "אני מפתח Backend ב-Routely.",
            "evaluation_completed": True,
            "evaluation": {"is_acceptable": True, "feedback": "נתמך ב-linkedin.txt:2"},
            "fence_stripped": False,
            "critic_call": None,
        }
    ]
    assert result.display_turn == result.history  # approved: display and LLM history agree


def test_reject_then_approve_passes_rejected_answer_and_feedback_to_actor(sources):
    bad, good = "אני מנהל צוות של 10 אנשים ב-Routely.", "אני מפתח Backend ב-Routely."
    fb = "הטענה 'מנהל צוות של 10 אנשים' לא מופיעה במקורות; כתוב רק 'Backend Developer' כמו ב-linkedin.txt:2."
    actor, critic = FakeActor(bad, good), FakeCritic(reject(fb), accept())
    result = turn(sources, actor, critic)

    assert result.status is Status.APPROVED and result.shown_to_user == good
    assert len(actor.calls) == 2
    second = actor.calls[1]
    assert second["rejected"] == bad and second["feedback"] == fb
    assert second["question"] == Q and second["sources"] is sources and second["history"] == []
    assert critic.calls[1]["candidate"] == good  # the revision is re-evaluated
    attempts = result.audit["attempts"]
    assert [x["candidate_source"] for x in attempts] == ["actor", "actor_revision"]
    assert attempts[0]["evaluation"] == {"is_acceptable": False, "feedback": fb}


def test_three_rejections_exhaust_and_never_show_a_draft(sources):
    drafts = ("טיוטה 1", "טיוטה 2", "טיוטה 3")
    actor = FakeActor(*drafts)
    critic = FakeCritic(reject("בעיה 1"), reject("בעיה 2"), reject("בעיה 3"))
    history = [{"role": "user", "content": "שלום"}, {"role": "assistant", "content": "היי"}]
    result = turn(sources, actor, critic, history=history)

    assert result.status is Status.EXHAUSTED
    assert result.shown_to_user == EXHAUSTED_MESSAGE.format(n=3)
    assert all(d not in result.shown_to_user for d in drafts)
    assert result.history == history  # nothing appended to the LLM history...
    assert result.display_turn == [  # ...but the UI still shows the question and the notice
        {"role": "user", "content": Q},
        {"role": "assistant", "content": EXHAUSTED_MESSAGE.format(n=3)},
    ]
    assert len(actor.calls) == 3 and len(critic.calls) == 3
    assert actor.calls[2]["rejected"] == "טיוטה 2" and actor.calls[2]["feedback"] == "בעיה 2"
    assert [x["attempt_number"] for x in result.audit["attempts"]] == [1, 2, 3]
    assert result.audit["end_status"] == "EXHAUSTED"


def test_mock_rejecting_critic_exhausts_after_three_attempts(sources):
    mock = MockRejectingCritic()
    models = {**MODELS, "critic": mock.label}
    result = run_turn(Q, [], sources, actor=FakeActor("a", "b", "c"), critic=mock, models=models)

    assert result.status is Status.EXHAUSTED and mock.calls == 3
    assert result.audit["models"]["critic"] == MOCK_CRITIC_LABEL
    assert all(x["evaluation"]["is_acceptable"] is False for x in result.audit["attempts"])


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        '{"is_acceptable": true',  # truncated
        '{"is_acceptable": true}',  # missing feedback
        '{"feedback": "looks fine"}',  # missing is_acceptable
        '{"is_acceptable": "true", "feedback": "x"}',  # string, not bool
        '{"is_acceptable": true, "feedback": "   "}',  # blank feedback
        'Here you go:\n```json\n{"is_acceptable": true, "feedback": "ok"}\n```',  # text outside fence
        '```\n{"is_acceptable": true, "feedback": "ok"}\n```',  # bare fence, not ```json
        '```json\n```json\n{"is_acceptable": true, "feedback": "ok"}\n```\n```',  # nested: one strip only
        '```json\n{"is_acceptable": true}\n```',  # fence stripped, but a field is missing
    ],
)
def test_invalid_evaluator_output_is_error_not_approval(sources, raw):
    actor = FakeActor("תשובה")
    result = turn(sources, actor, FakeCritic(raw))

    assert result.status is Status.ERROR
    assert result.shown_to_user == ERROR_EVALUATION_MESSAGE
    assert result.history == []
    assert result.display_turn[1]["content"] == ERROR_EVALUATION_MESSAGE
    attempt = result.audit["attempts"][0]
    assert attempt["evaluation_completed"] is False
    assert "evaluation" not in attempt  # no content decision is logged
    assert attempt["error"].startswith("critic failed: EvaluationError")
    assert attempt["raw_evaluator_output"] == raw
    assert len(actor.calls) == 1  # no further attempts after a technical error


def test_single_outer_json_fence_is_stripped_and_logged(sources):
    raw = '```json\n{"is_acceptable": true, "feedback": "נתמך ב-linkedin.txt:2"}\n```\n'
    result = turn(sources, FakeActor("אני מפתח Backend ב-Routely."), FakeCritic(raw))

    assert result.status is Status.APPROVED
    attempt = result.audit["attempts"][0]
    assert attempt["fence_stripped"] is True
    assert attempt["evaluation"] == {"is_acceptable": True, "feedback": "נתמך ב-linkedin.txt:2"}


def test_fenced_but_invalid_output_logs_fence_stripped(sources):
    result = turn(sources, FakeActor("x"), FakeCritic('```json\n{"feedback": "ok"}\n```'))
    attempt = result.audit["attempts"][0]
    assert result.status is Status.ERROR and attempt["fence_stripped"] is True


def test_invalid_json_through_real_evaluate_is_error(sources):
    """Same, but through critic.evaluate with a fake LLM transport, i.e. the production path."""
    llm = FakeChatClient('{"is_acceptable": true}')
    critic = partial(critic_mod.evaluate, llm=llm, model="fake-critic")
    result = turn(sources, FakeActor("תשובה"), critic)

    assert result.status is Status.ERROR
    assert "feedback" in result.audit["attempts"][0]["error"]
    assert result.audit["attempts"][0]["critic_call"]["model"] == "fake-critic"


def test_actor_exception_is_error(sources):
    critic = FakeCritic()
    result = turn(sources, FakeActor(RuntimeError("connection reset")), critic)

    assert result.status is Status.ERROR and result.shown_to_user == ERROR_LLM_MESSAGE
    attempt = result.audit["attempts"][0]
    assert attempt["candidate_answer"] is None and attempt["evaluation_completed"] is False
    assert attempt["error"] == "actor failed: RuntimeError: connection reset"
    assert critic.calls == []


def test_actor_exception_on_revision_keeps_earlier_attempts(sources):
    actor = FakeActor("טיוטה", RuntimeError("boom"))
    result = turn(sources, actor, FakeCritic(reject("תקן את X")))

    assert result.status is Status.ERROR
    first, second = result.audit["attempts"]
    assert first["evaluation"]["is_acceptable"] is False
    assert second["evaluation_completed"] is False and "evaluation" not in second


def test_critic_exception_and_quota_are_errors(sources):
    r1 = turn(sources, FakeActor("x"), FakeCritic(TimeoutError("read timed out")))
    r2 = turn(sources, FakeActor("x"), FakeCritic(QuotaExceededError("429 PerDay")))

    assert r1.status is Status.ERROR and r1.shown_to_user == ERROR_LLM_MESSAGE
    assert r2.status is Status.ERROR and r2.shown_to_user == ERROR_QUOTA_MESSAGE
    assert r1.audit["attempts"][0]["candidate_answer"] == "x"


def test_attempt_counter_resets_for_each_new_question(sources):
    actor = FakeActor("a1", "a2", "b1")
    critic = FakeCritic(reject("fix a"), accept(), accept())
    first = turn(sources, actor, critic, question="שאלה 1")
    second = turn(sources, actor, critic, question="שאלה 2", history=first.history)

    assert first.status is second.status is Status.APPROVED
    assert [x["attempt_number"] for x in first.audit["attempts"]] == [1, 2]
    assert [x["attempt_number"] for x in second.audit["attempts"]] == [1]
    # The new question starts fresh: no rejected draft or feedback carried over...
    assert actor.calls[2]["rejected"] is None and actor.calls[2]["feedback"] is None
    # ...but the displayed history persists and is passed on.
    assert actor.calls[2]["history"] == first.history
    assert len(second.history) == 4


def test_forced_first_draft_is_evaluated_without_calling_actor(sources):
    flawed = "סיימתי תואר שני ב-MIT."
    actor = FakeActor("אני סטודנט לתואר ראשון ברייכמן.")
    critic = FakeCritic(reject("'תואר שני ב-MIT' לא מופיע במקורות; הסר."), accept())
    result = turn(sources, actor, critic, forced_first_draft=flawed)

    assert result.status is Status.APPROVED
    assert critic.calls[0]["candidate"] == flawed
    assert len(actor.calls) == 1 and actor.calls[0]["rejected"] == flawed
    attempts = result.audit["attempts"]
    assert attempts[0]["candidate_source"] == "forced_first_draft"
    assert result.audit["forced_first_draft"] is True


def test_history_argument_is_not_mutated(sources):
    history = [{"role": "user", "content": "שלום"}, {"role": "assistant", "content": "היי"}]
    snapshot = json.loads(json.dumps(history))
    turn(sources, FakeActor("x"), FakeCritic(accept()), history=history)
    assert history == snapshot
