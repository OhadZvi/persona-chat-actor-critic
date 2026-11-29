"""UI glue: session/history handling and audit-log writing, with fakes. No server, no network."""

from __future__ import annotations

import json

import gradio as gr

import app
from conftest import MODELS, FakeActor, FakeCritic, accept, reject
from persona.loop import EXHAUSTED_MESSAGE, Status


def deps(sources, tmp_path, actor, critic):
    return app.AppDeps(sources=sources, actor=actor, critic=critic, models=MODELS, log_dir=tmp_path)


def test_approved_turn_updates_both_histories_and_writes_log(sources, tmp_path):
    session = app.ChatSession()
    d = deps(sources, tmp_path, FakeActor("טיוטה פגומה", "אני מפתח Backend ב-Routely."),
             FakeCritic(reject("הסר את X"), accept()))
    result, log_error = app.process_turn("איפה אתה עובד?", session, d)

    assert result.status is Status.APPROVED and log_error is None
    expected = [
        {"role": "user", "content": "איפה אתה עובד?"},
        {"role": "assistant", "content": "אני מפתח Backend ב-Routely."},
    ]
    assert session.display == expected and session.llm_history == expected
    assert "טיוטה פגומה" not in json.dumps(session.display, ensure_ascii=False)  # draft never shown

    entries = json.loads(open(session.log_path, encoding="utf-8").read())
    assert len(entries) == 1 and entries[0]["scenario_id"] == "ui"
    assert entries[0]["attempts"][0]["candidate_answer"] == "טיוטה פגומה"  # but it is in the log


def test_exhausted_turn_is_shown_but_kept_out_of_llm_history(sources, tmp_path):
    session = app.ChatSession()
    d = deps(sources, tmp_path, FakeActor("1", "2", "3", "אני סטודנט ברייכמן."),
             FakeCritic(reject("a"), reject("b"), reject("c"), accept()))
    app.process_turn("מה הממוצע שלך?", session, d)

    assert session.llm_history == []
    assert session.display[-1] == {"role": "assistant", "content": EXHAUSTED_MESSAGE.format(n=3)}

    app.process_turn("מה אתה לומד?", session, d)
    assert len(session.display) == 4 and len(session.llm_history) == 2
    entries = json.loads(open(session.log_path, encoding="utf-8").read())
    assert [e["end_status"] for e in entries] == ["EXHAUSTED", "APPROVED"]  # same session file


def test_follow_up_receives_previous_approved_answer(sources, tmp_path):
    session = app.ChatSession()
    actor = FakeActor("אני עובד ב-Routely.", "שם בניתי שירות FastAPI.")
    d = deps(sources, tmp_path, actor, FakeCritic(accept(), accept()))
    app.process_turn("איפה אתה עובד?", session, d)
    app.process_turn("ומה עשית שם?", session, d)

    assert actor.calls[1]["history"] == session.llm_history[:2]


def test_log_write_failure_is_reported_not_raised(sources, tmp_path):
    session = app.ChatSession(log_path=str(tmp_path))  # a directory: writing it fails
    d = deps(sources, tmp_path, FakeActor("x"), FakeCritic(accept()))
    result, log_error = app.process_turn("q", session, d)

    assert result.status is Status.APPROVED and log_error
    assert "שמירת יומן הבדיקה נכשלה" in app.status_text(result, session.log_path, log_error)


def test_status_and_models_text(sources, tmp_path):
    session = app.ChatSession()
    result, _ = app.process_turn("q", session, deps(sources, tmp_path, FakeActor("x"), FakeCritic(accept())))
    text = app.status_text(result, session.log_path, None)
    assert "אושרה" in text and "ניסיונות: 1/3" in text and "chat_" in text
    models = {**MODELS, "critic_reasoning_effort": "low"}
    assert "`fake-critic` (reasoning: low)" in app.models_text(models)


def test_build_app_constructs_blocks(sources, tmp_path):
    demo = app.build_app(deps(sources, tmp_path, FakeActor(), FakeCritic()))
    assert isinstance(demo, gr.Blocks)
    chatbots = [b for b in demo.blocks.values() if isinstance(b, gr.Chatbot)]
    assert len(chatbots) == 1 and chatbots[0].rtl is True
