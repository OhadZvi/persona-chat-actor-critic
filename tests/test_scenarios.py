"""Scenario runner plumbing, in --fake mode and with targeted fakes. No network."""

from __future__ import annotations

import json

from persona.critic import CriticResult, parse_evaluation
from persona.loop import Status
from persona.sources import load_sources
from scenarios import run_scenarios as rs


def test_fake_run_writes_all_five_and_all_match(tmp_path, capsys):
    assert rs.main(["--fake", "--out-dir", str(tmp_path)]) == 0
    records = {n: json.loads((tmp_path / f"scenario_{n}.json").read_text(encoding="utf-8")) for n in range(1, 6)}

    for n, rec in records.items():
        assert rec["scenario"] == n and rec["matched_expectation"] is True
        assert rec["expected_behavior"] and rec["manual_check"]["status"] == "TODO"
        assert rec["shown_to_user"] and rec["turns"]
    assert all(rec["result_source"] == rs.SOURCE_FAKE for n, rec in records.items() if n < 5)
    assert records[5]["result_source"].startswith(rs.SOURCE_MOCK)
    assert records[5]["models"]["critic"] == rs.SOURCE_MOCK
    assert records[1]["supporting_source"][0].startswith("linkedin.txt:41 | Reichman University")
    assert len(records[2]["turns"]) == 2
    assert records[4]["turns"][0]["attempts"][0]["candidate_source"] == "forced_first_draft"

    out = capsys.readouterr().out
    llm_part, mock_part = out.split("MOCK control-flow test")
    assert "1. " in llm_part and "5. " in mock_part and "5. " not in llm_part.split("=== Summary ===")[1]


def test_only_runs_selected_scenarios(tmp_path):
    rs.main(["--fake", "--only", "3", "--only", "5", "--out-dir", str(tmp_path)])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scenario_3.json", "scenario_5.json"]


def _approve_all(**kw):
    raw = '{"is_acceptable": true, "feedback": "looks fine"}'
    evaluation, _ = parse_evaluation(raw)
    return CriticResult(evaluation=evaluation, raw=raw)


def test_scenario_4_flags_a_critic_that_approves_the_flawed_draft():
    deps = rs.Deps(load_sources(), rs.fake_actor, _approve_all, rs.FAKE_MODELS, rs.SOURCE_FAKE)
    rec = rs.scenario_4(deps)

    assert rec["matched_expectation"] is False
    assert "APPROVED the flawed draft" in rec["critic_failure"]
    assert rec["shown_to_user"][0]["shown"] == rs.FLAWED_DRAFT  # what the user would have seen
    failed = [c["check"] for c in rec["checks"] if not c["passed"]]
    assert "LLM Critic rejected the injected draft" in failed


def test_scenario_2_detects_missing_history_context():
    """If turn 1 is not approved, turn 2 can't lean on it and the scenario must not match."""
    calls = {"n": 0}

    def reject_first_question(**kw):
        calls["n"] += 1
        ok = "האקתון" not in kw["question"]
        raw = f'{{"is_acceptable": {"true" if ok else "false"}, "feedback": "x"}}'
        evaluation, _ = parse_evaluation(raw)
        return CriticResult(evaluation=evaluation, raw=raw)

    deps = rs.Deps(load_sources(), rs.fake_actor, reject_first_question, rs.FAKE_MODELS, rs.SOURCE_FAKE)
    rec = rs.scenario_2(deps)
    assert rec["turns"][0]["end_status"] == Status.EXHAUSTED.value
    assert rec["matched_expectation"] is False
