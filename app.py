"""Gradio chat UI (Hebrew, RTL) on top of the Actor–Critic loop.

Run:  python app.py   (or: uv run python app.py)  ->  http://127.0.0.1:7860

The visible chat shows only user questions and what was actually delivered: the approved answer, or the
Hebrew exhausted/error notice. Drafts, rejections and feedback go only to the audit log
(logs/chat_<session>.json); the collapsed "audit log" panel below the chat shows the last turn's entry for review.
"""

from __future__ import annotations

import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

import gradio as gr

from persona.actor import ActorFn, make_actor
from persona.audit_log import append_entry
from persona.config import LOGS_DIR, MAX_ATTEMPTS, ConfigError, load_settings
from persona.critic import CriticFn, make_critic
from persona.llm import LLMClient
from persona.loop import Status, TurnResult, run_turn
from persona.prompts import Message
from persona.sources import Sources, load_sources

EXAMPLES = [
    "מה אתה לומד, ואיפה?",
    "במה אתה עובד היום?",
    "ומה עשית שם בנוסף?",
    "ספר על פרויקט ShiftSwap.",
    "מה הממוצע שלך בתואר?",
]

STATUS_LABELS = {
    Status.APPROVED: "✅ התשובה אושרה על ידי המעריך",
    Status.EXHAUSTED: "⛔ לא התקבלה תשובה מאושרת (מוצו הניסיונות)",
    Status.ERROR: "⚠️ שגיאה טכנית",
}

CSS = """
.rtl-block { direction: rtl; text-align: right; }
footer { display: none !important; }
"""


@dataclass
class ChatSession:
    """Per-browser-session state (held in gr.State, so each tab gets its own copy)."""

    llm_history: list[Message] = field(default_factory=list)  # questions + APPROVED answers only
    display: list[Message] = field(default_factory=list)  # everything the user saw
    log_path: str | None = None


@dataclass(frozen=True)
class AppDeps:
    sources: Sources
    actor: ActorFn
    critic: CriticFn
    models: dict[str, Any]
    log_dir: Path = LOGS_DIR


def new_log_path(log_dir: Path) -> str:
    return str(log_dir / f"chat_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.json")


def process_turn(question: str, session: ChatSession, deps: AppDeps) -> tuple[TurnResult, str | None]:
    """Run one question through the loop, update the session, write the audit entry.

    Returns the TurnResult and an error string if the audit log could not be written.
    """
    result = run_turn(
        question,
        session.llm_history,
        deps.sources,
        actor=deps.actor,
        critic=deps.critic,
        models=deps.models,
        scenario_id="ui",
    )
    session.llm_history = result.history
    session.display = [*session.display, *result.display_turn]

    if session.log_path is None:
        session.log_path = new_log_path(deps.log_dir)
    log_error = None
    try:
        append_entry(Path(session.log_path), result.audit)
    except (OSError, ValueError) as exc:
        log_error = f"{type(exc).__name__}: {exc}"
    return result, log_error


def status_text(result: TurnResult, log_path: str | None, log_error: str | None) -> str:
    attempts = len(result.audit["attempts"])
    seconds = result.audit.get("total_duration_ms", 0) / 1000
    line = f"{STATUS_LABELS[result.status]} · ניסיונות: {attempts}/{MAX_ATTEMPTS} · {seconds:.1f} שניות"
    if log_error:
        return f"{line}  \n⚠️ שמירת יומן הבדיקה נכשלה: `{log_error}`"
    if log_path:
        return f"{line}  \nיומן בדיקה: `{Path(log_path).name}`"
    return line


def models_text(models: dict[str, Any]) -> str:
    def describe(role: str) -> str:
        effort = models.get(f"{role}_reasoning_effort")
        return f"`{models[role]}`" + (f" (reasoning: {effort})" if effort else "")

    return f"**יוצר (Actor):** {describe('actor')} · **מעריך (Critic):** {describe('critic')}"


def build_app(deps: AppDeps) -> gr.Blocks:
    with gr.Blocks(title="Persona Chat – Actor–Critic", analytics_enabled=False) as demo:
        session = gr.State(lambda: ChatSession())  # callable -> a fresh session per page load

        gr.Markdown(
            "## צ׳אט אישי עם מעריך תשובות\n"
            "התשובות נכתבות בגוף ראשון על בסיס **פרופיל לדוגמה (דמיוני)** בלבד, "
            f"ונבדקות על ידי מעריך לפני שהן מוצגות (עד {MAX_ATTEMPTS} ניסיונות לשאלה).",
            rtl=True,
            elem_classes="rtl-block",
        )
        gr.Markdown(models_text(deps.models), rtl=True, elem_classes="rtl-block")

        chatbot = gr.Chatbot(
            label="שיחה",
            rtl=True,
            height=480,
            placeholder="שאלו על לימודים, ניסיון, מיומנויות או פרויקטים.",
        )
        status = gr.Markdown("", rtl=True, elem_classes="rtl-block")
        with gr.Row():
            textbox = gr.Textbox(
                placeholder="כתבו שאלה ולחצו Enter…",
                show_label=False,
                rtl=True,
                scale=5,
                autofocus=True,
                max_length=1000,
            )
            send = gr.Button("שליחה", variant="primary", scale=1)
        clear = gr.Button("שיחה חדשה", variant="secondary", size="sm")
        gr.Examples(EXAMPLES, inputs=textbox, label="שאלות לדוגמה")

        with gr.Accordion("יומן בדיקה של השאלה האחרונה (טיוטות, החלטות ומשוב)", open=False):
            audit_view = gr.JSON(label="audit entry", open=True)

        def respond(message: str, state: ChatSession) -> Iterator[tuple[Any, ...]]:
            question = (message or "").strip()
            if not question:
                yield state.display, "", state, gr.skip(), gr.skip()
                return
            pending = [*state.display, {"role": "user", "content": question}]
            yield pending, "", state, "⏳ היוצר כותב תשובה והמעריך בודק אותה…", gr.skip()

            result, log_error = process_turn(question, state, deps)
            print(  # console trace for the developer; never contains the key
                f"[{result.status.value}] attempts={len(result.audit['attempts'])} "
                f"log={state.log_path}",
                flush=True,
            )
            yield (
                state.display,
                "",
                state,
                status_text(result, state.log_path, log_error),
                result.audit,
            )

        def reset() -> tuple[Any, ...]:
            return [], "", ChatSession(), "", None

        outputs = [chatbot, textbox, session, status, audit_view]
        for trigger in (textbox.submit, send.click):
            trigger(respond, inputs=[textbox, session], outputs=outputs, concurrency_limit=1)
        clear.click(reset, outputs=outputs)

    # One request at a time: the shared LLMClient paces calls per model across all sessions.
    demo.queue(default_concurrency_limit=1)
    return demo


def main(load: Callable[[], Any] = load_settings) -> None:
    try:
        settings = load()
        sources = load_sources()
    except (ConfigError, OSError, ValueError) as exc:
        sys.exit(f"Cannot start: {exc}")

    llm = LLMClient(settings)
    deps = AppDeps(
        sources=sources,
        actor=make_actor(llm, settings),
        critic=make_critic(llm, settings),
        models=settings.models_info(),
    )
    print(f"Actor: {settings.actor_model} · Critic: {settings.critic_model}", flush=True)
    build_app(deps).launch(server_name="127.0.0.1", css=CSS, footer_links=[])


if __name__ == "__main__":
    main()
