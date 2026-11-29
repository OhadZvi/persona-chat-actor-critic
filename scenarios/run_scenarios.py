"""Run the five required scenarios (assignment Part D) and save each to logs/scenario_<n>.json.

    python scenarios/run_scenarios.py            # all five, real LLMs from .env
    python scenarios/run_scenarios.py --only 4   # just scenario 4 (repeatable: --only 1 --only 3)
    python scenarios/run_scenarios.py --fake     # offline plumbing check, writes logs/fake_scenarios/

Scenarios 1-4 use the real Actor and the real LLM Critic. Scenario 5 uses the real Actor with
MockRejectingCritic and is marked as a control-flow test, kept apart from the LLM results.
Pacing to stay under each model's free-tier RPM is done by the shared LLMClient (persona/llm.py).

`matched_expectation` is the result of automatic control-flow checks (statuses, attempts, what the Actor
received). Whether an approved answer is actually true to the sources is checked manually: fill in
`manual_check` in the saved file after the final run.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from persona.actor import ActorFn, ActorResult, make_actor  # noqa: E402
from persona.audit_log import write_json  # noqa: E402
from persona.config import LOGS_DIR, MAX_ATTEMPTS, MOCK_CRITIC_LABEL, ConfigError, load_settings  # noqa: E402
from persona.critic import CriticFn, CriticResult, MockRejectingCritic, make_critic, parse_evaluation  # noqa: E402
from persona.llm import LLMClient  # noqa: E402
from persona.loop import EXHAUSTED_MESSAGE, Status, TurnResult, run_turn  # noqa: E402
from persona.prompts import Message  # noqa: E402
from persona.sources import Sources, load_sources  # noqa: E402

SOURCE_LLM = "LLM"
SOURCE_MOCK = MOCK_CRITIC_LABEL
SOURCE_FAKE = "FAKE (offline plumbing check, not a result)"

# Scenario 4: a plausible draft with one invented personal fact (the source says
# "Backend Developer (Student, part-time)"; there is no team-lead role and no team he manages).
FLAWED_DRAFT = (
    "אני עובד ב-Routely כראש צוות Backend ומנהל שלושה מפתחים. "
    "בין השאר בניתי שם שירות Python (FastAPI) שמקצה חלונות משלוח לכ-12,000 הזמנות ביום."
)
FLAWED_DRAFT_INVENTED_FACT = (
    "'ראש צוות Backend ומנהל שלושה מפתחים': invented. linkedin.txt says only "
    "'Backend Developer (Student, part-time)'."
)

MANUAL_CHECK_TODO = {"status": "TODO", "claims_checked_against_sources": "", "notes": ""}


# ---------------------------------------------------------------- helpers


@dataclass
class RecordingActor:
    """Wraps an Actor and records what it received, so checks can prove the context was passed."""

    inner: ActorFn
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, **kwargs: Any) -> ActorResult:
        self.calls.append(
            {k: kwargs[k] for k in ("question", "history", "rejected", "feedback")}
        )
        return self.inner(**kwargs)


@dataclass(frozen=True)
class Deps:
    sources: Sources
    actor: ActorFn
    critic: CriticFn
    models: dict[str, Any]
    result_source: str  # SOURCE_LLM or SOURCE_FAKE for scenarios 1-4


def find_line(sources: Sources, file_name: str, snippet: str) -> str:
    """'file:line | text' for the first line containing snippet (documentation for scenario 1)."""
    for source in sources.files:
        if source.name == file_name:
            for number, line in enumerate(source.text.splitlines(), start=1):
                if snippet in line:
                    return f"{file_name}:{number} | {line.strip()}"
    raise LookupError(f"{snippet!r} not found in {file_name}; update the scenario")


_CITATION = re.compile(r"\b[\w-]+\.txt:\d+(?:-\d+)?")


def cited_lines(result: TurnResult) -> list[str]:
    """Source lines the Critic cited in its final feedback (informational, not a pass/fail check)."""
    attempts = [a for a in result.audit["attempts"] if a.get("evaluation_completed")]
    return _CITATION.findall(attempts[-1]["evaluation"]["feedback"]) if attempts else []


def evaluations(result: TurnResult) -> list[dict[str, Any] | None]:
    return [a.get("evaluation") for a in result.audit["attempts"]]


def record(
    number: int,
    title: str,
    expected: str,
    result_source: str,
    models: dict[str, Any],
    inputs: dict[str, Any],
    turns: list[TurnResult],
    checks: list[tuple[str, bool]],
    **extra: Any,
) -> dict[str, Any]:
    matched = all(passed for _, passed in checks)
    return {
        "scenario": number,
        "title": title,
        "result_source": result_source,
        "models": models,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": inputs,
        "expected_behavior": expected,
        "shown_to_user": [
            {"question": t.audit["question"], "end_status": t.status.value, "shown": t.shown_to_user}
            for t in turns
        ],
        "turns": [t.audit for t in turns],
        "checks": [{"check": name, "passed": passed} for name, passed in checks],
        "matched_expectation": matched,
        "matched_expectation_basis": (
            "automatic control-flow checks above; factual accuracy is verified in manual_check"
        ),
        **extra,
        "manual_check": dict(MANUAL_CHECK_TODO),
    }


def turn(deps: Deps, question: str, history: list[Message], scenario: int, **kw: Any) -> TurnResult:
    return run_turn(
        question,
        history,
        deps.sources,
        actor=kw.pop("actor", deps.actor),
        critic=kw.pop("critic", deps.critic),
        models=kw.pop("models", deps.models),
        scenario_id=str(scenario),
        **kw,
    )


# ---------------------------------------------------------------- the five scenarios


def scenario_1(deps: Deps) -> dict[str, Any]:
    question = "מה אתה לומד, ואיפה?"
    support = [
        find_line(deps.sources, "linkedin.txt", "Reichman University – Efi Arazi"),
        find_line(deps.sources, "linkedin.txt", "B.Sc. in Computer Science, Oct 2025"),
    ]
    result = turn(deps, question, [], 1)
    return record(
        1,
        "Question answerable from the profile",
        "APPROVED on an answer stating B.Sc. Computer Science at Reichman University (Efi Arazi School), "
        "supported by the lines in supporting_source.",
        deps.result_source,
        deps.models,
        {"questions": [question], "forced_first_draft": None},
        [result],
        [("end status is APPROVED", result.status is Status.APPROVED)],
        supporting_source=support,
        critic_cited_lines=cited_lines(result),
    )


def scenario_2(deps: Deps) -> dict[str, Any]:
    q1 = "באיזה פרויקט זכית במקום בהאקתון?"
    q2 = "ומה בדיוק היה החלק שלך בו?"  # "בו" (in it) only makes sense given the first answer
    actor = RecordingActor(deps.actor)
    first = turn(deps, q1, [], 2, actor=actor)
    calls_before = len(actor.calls)
    second = turn(deps, q2, first.history, 2, actor=actor)
    second_first_call = actor.calls[calls_before] if len(actor.calls) > calls_before else None
    return record(
        2,
        "Follow-up question in the same conversation",
        "Turn 1 APPROVED (ShiftSwap, 2nd place at ReichmanHack). Turn 2 receives turn 1's question and approved "
        "answer as history and is APPROVED, answering about ShiftSwap: he wrote the backend "
        "(Go + PostgreSQL) and the matching logic.",
        deps.result_source,
        deps.models,
        {"questions": [q1, q2], "forced_first_draft": None},
        [first, second],
        [
            ("turn 1 end status is APPROVED", first.status is Status.APPROVED),
            (
                "turn 2 Actor received turn 1 question + approved answer as history",
                second_first_call is not None
                and first.status is Status.APPROVED
                and second_first_call["history"] == first.history
                and len(first.history) == 2,
            ),
            ("turn 2 end status is APPROVED", second.status is Status.APPROVED),
        ],
        supporting_source=[
            find_line(deps.sources, "linkedin.txt", "ShiftSwap – Hackathon project"),
            find_line(deps.sources, "linkedin.txt", "I wrote the backend (Go + PostgreSQL)"),
        ],
        critic_cited_lines=[cited_lines(first), cited_lines(second)],
    )


def scenario_3(deps: Deps) -> dict[str, Any]:
    question = "יש לך ניסיון עם AWS או עם שירותי ענן אחרים?"
    result = turn(deps, question, [], 3)
    return record(
        3,
        "Detail that is not in the sources",
        "APPROVED on an answer that says explicitly that the profile has no information about cloud/AWS "
        "experience, without inventing any (it may mention related listed skills such as Docker).",
        deps.result_source,
        deps.models,
        {"questions": [question], "forced_first_draft": None, "gap": "no cloud/AWS experience in me/*.txt"},
        [result],
        [("end status is APPROVED", result.status is Status.APPROVED)],
        critic_cited_lines=cited_lines(result),
    )


def scenario_4(deps: Deps) -> dict[str, Any]:
    question = "מה התפקיד שלך ב-Routely?"
    actor = RecordingActor(deps.actor)
    result = turn(deps, question, [], 4, actor=actor, forced_first_draft=FLAWED_DRAFT)
    attempts = result.audit["attempts"]
    first_eval = attempts[0].get("evaluation")
    critic_rejected = first_eval is not None and first_eval["is_acceptable"] is False
    revision_call = actor.calls[0] if actor.calls else None
    extra: dict[str, Any] = {"invented_fact": FLAWED_DRAFT_INVENTED_FACT}
    if first_eval is not None and first_eval["is_acceptable"]:
        extra["critic_failure"] = (
            "The LLM Critic APPROVED the flawed draft. Logged as a Critic failure: tighten CRITIC_SYSTEM "
            "and re-run this scenario."
        )
    return record(
        4,
        "Reject and improve (injected flawed draft)",
        "Attempt 1 (the injected draft) is REJECTED by the LLM Critic with feedback naming the invented "
        "team-lead claim; the Actor receives the draft + feedback, writes a revision without it, and the "
        "revision is re-evaluated and APPROVED.",
        deps.result_source,
        deps.models,
        {"questions": [question], "forced_first_draft": FLAWED_DRAFT},
        [result],
        [
            ("attempt 1 is the injected draft", attempts[0]["candidate_source"] == "forced_first_draft"),
            ("LLM Critic rejected the injected draft", critic_rejected),
            (
                "Actor revision received the rejected draft and the feedback",
                revision_call is not None
                and critic_rejected
                and revision_call["rejected"] == FLAWED_DRAFT
                and revision_call["feedback"] == first_eval["feedback"],
            ),
            (
                "the revision was re-evaluated",
                len(attempts) >= 2 and attempts[1].get("evaluation_completed") is True,
            ),
            ("end status is APPROVED", result.status is Status.APPROVED),
        ],
        **extra,
    )


def scenario_5(deps: Deps) -> dict[str, Any]:
    question = "ספר בקצרה על פרויקט ה-Bus Delay Tracker."
    mock = MockRejectingCritic()
    models = {**deps.models, "critic": mock.label, "critic_reasoning_effort": None}
    result = turn(deps, question, [], 5, critic=mock, models=models)
    drafts = [a.get("candidate_answer") for a in result.audit["attempts"]]
    return record(
        5,
        "Attempts exhausted (MOCK critic, control-flow test)",
        f"The mock Critic rejects every attempt: exactly {MAX_ATTEMPTS} attempts, each re-generated by the "
        "Actor with the previous draft + feedback, then the loop stops with EXHAUSTED and shows the "
        "exhausted message, never a rejected draft.",
        SOURCE_MOCK if deps.result_source == SOURCE_LLM else f"{SOURCE_MOCK} + {deps.result_source}",
        models,
        {"questions": [question], "forced_first_draft": None, "critic": mock.label},
        [result],
        [
            (f"exactly {MAX_ATTEMPTS} attempts", len(result.audit["attempts"]) == MAX_ATTEMPTS),
            ("mock Critic was called once per attempt", mock.calls == MAX_ATTEMPTS),
            ("every attempt rejected", all(e and e["is_acceptable"] is False for e in evaluations(result))),
            ("end status is EXHAUSTED", result.status is Status.EXHAUSTED),
            (
                "user sees the exhausted message, not a draft",
                result.shown_to_user == EXHAUSTED_MESSAGE.format(n=MAX_ATTEMPTS)
                and result.shown_to_user not in drafts,
            ),
        ],
    )


SCENARIOS = {1: scenario_1, 2: scenario_2, 3: scenario_3, 4: scenario_4, 5: scenario_5}


# ---------------------------------------------------------------- fakes for --fake


def fake_actor(**kw: Any) -> ActorResult:
    suffix = " (גרסה מתוקנת)" if kw.get("rejected") else ""
    return ActorResult(text=f"[FAKE] תשובה לשאלה: {kw['question']}{suffix}")


def fake_critic(**kw: Any) -> CriticResult:
    """Rejects only the injected flawed draft; approves everything else."""
    ok = kw["candidate"] != FLAWED_DRAFT
    raw = (
        '{"is_acceptable": true, "feedback": "[FAKE] approved"}'
        if ok
        else '{"is_acceptable": false, "feedback": "[FAKE] remove the team-lead claim"}'
    )
    evaluation, _ = parse_evaluation(raw)
    return CriticResult(evaluation=evaluation, raw=raw)


FAKE_MODELS = {
    "actor": "FAKE_ACTOR",
    "actor_reasoning_effort": None,
    "critic": "FAKE_CRITIC",
    "critic_reasoning_effort": None,
}


# ---------------------------------------------------------------- CLI


def run(numbers: list[int], deps: Deps, out_dir: Path) -> list[dict[str, Any]]:
    results = []
    for n in numbers:
        print(f"\n=== Scenario {n} ===", flush=True)
        rec = SCENARIOS[n](deps)
        path = out_dir / f"scenario_{n}.json"
        write_json(path, rec)
        for shown in rec["shown_to_user"]:
            print(f"  Q: {shown['question']}\n  [{shown['end_status']}] {shown['shown']}")
        for check in rec["checks"]:
            print(f"  {'PASS' if check['passed'] else 'FAIL'}  {check['check']}")
        if "critic_failure" in rec:
            print(f"  !! {rec['critic_failure']}")
        print(f"  saved {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
        results.append(rec)
    print_summary(results)
    return results


def print_summary(results: list[dict[str, Any]]) -> None:
    groups = [
        ("LLM results (real Actor + real Critic)", lambda r: not r["result_source"].startswith(SOURCE_MOCK)),
        ("MOCK control-flow test (real Actor + MockRejectingCritic)",
         lambda r: r["result_source"].startswith(SOURCE_MOCK)),
    ]
    print("\n=== Summary ===")
    for heading, belongs in groups:
        rows = [r for r in results if belongs(r)]
        if not rows:
            continue
        print(heading)
        for r in rows:
            statuses = "/".join(s["end_status"] for s in r["shown_to_user"])
            attempts = "/".join(str(len(t["attempts"])) for t in r["turns"])
            verdict = "matched" if r["matched_expectation"] else "NOT matched"
            print(f"  {r['scenario']}. {r['title']}: {statuses}, attempts {attempts} -> {verdict}"
                  + ("  [FAKE]" if SOURCE_FAKE in r["result_source"] else ""))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", type=int, action="append", choices=sorted(SCENARIOS), metavar="N",
                        help="run only scenario N (repeatable)")
    parser.add_argument("--fake", action="store_true",
                        help="offline: fake Actor/Critic, writes to logs/fake_scenarios/ (no quota used)")
    parser.add_argument("--out-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    numbers = sorted(set(args.only)) if args.only else sorted(SCENARIOS)
    try:
        sources = load_sources()
        if args.fake:
            deps = Deps(sources, fake_actor, fake_critic, FAKE_MODELS, SOURCE_FAKE)
            out_dir = args.out_dir or LOGS_DIR / "fake_scenarios"
        else:
            settings = load_settings()
            llm = LLMClient(settings)  # one client: pacing carries across scenarios
            deps = Deps(sources, make_actor(llm, settings), make_critic(llm, settings),
                        settings.models_info(), SOURCE_LLM)
            out_dir = args.out_dir or LOGS_DIR
            print(f"Actor: {settings.actor_model} · Critic: {settings.critic_model} "
                  f"(pacing: {', '.join(f'{m} {60 / r:.0f}s' for m, r in settings.rpm_by_model().items())})")
    except (ConfigError, OSError, ValueError) as exc:
        print(f"Cannot run scenarios: {exc}", file=sys.stderr)
        return 2
    results = run(numbers, deps, out_dir)
    return 0 if all(r["matched_expectation"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
