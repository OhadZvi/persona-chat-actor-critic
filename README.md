# Persona Chat with an Actor–Critic review loop

AI Systems, Assignment 1. A local Gradio chat that answers questions in Hebrew *as* the (fictional, sample)
person described in `me/linkedin.txt` and `me/summary.txt`. For every question an **Actor** LLM call writes a draft
and a separate **Critic** LLM call evaluates it, returning a Pydantic-validated `Evaluation`.
An approved draft is shown to the user. A rejected draft goes back to the Actor with the Critic's feedback,
up to 3 attempts in total. Any technical failure ends the turn with an error message.
See [docs/architecture.md](docs/architecture.md) for the flow diagram.

## Requirements

- Python **3.11+**. Developed on **3.12** (pinned in `.python-version`). The test suite also passes on **3.11**,
  installed through the plain pip path from `requirements.txt`.
- A Google Gemini API key (free tier): https://aistudio.google.com/apikey

## Install

### Option A: uv (recommended)

```bash
uv sync                 # creates .venv with the exact versions in uv.lock (incl. pytest)
```

### Option B: plain venv + pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # generated from uv.lock, same pinned versions
```

## Configure

```bash
cp .env.example .env
```

Then set `LLM_API_KEY` in `.env`. The other variables have working defaults:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` | Gemini OpenAI-compatible endpoint | Any OpenAI-compatible endpoint works |
| `ACTOR_MODEL` | `gemini-3.5-flash-lite` | Model that writes answers |
| `CRITIC_MODEL` | `gemini-4-hydrogen` | Model that evaluates answers |
| `ACTOR_REASONING_EFFORT` | *(empty = not sent)* | OpenAI-compat `reasoning_effort` for the Actor |
| `CRITIC_REASONING_EFFORT` | `low` | Same, for the Critic |
| `ACTOR_RPM` / `CRITIC_RPM` | *(empty)* | RPM override for models not in `KNOWN_MODEL_RPM` |

Requests are paced per model from `persona/config.py` `KNOWN_MODEL_RPM` (free tier, Nov 2026:
`gemini-4-hydrogen` 5 RPM / 20 RPD, `gemini-3.5-flash-lite` 15 RPM / 500 RPD; both 250K TPM).
Each LLM call is retried **at most once**: after a 429, following the server-suggested delay (capped at 60 s;
a daily-quota 429 is never retried), or after a 503 (server overloaded), following a fixed 8 s wait.
Any other error, or a second failure, ends the turn as ERROR. Retries appear in the audit log as `retries` / `retry_reason`.

## Run

### Chat UI

```bash
uv run python app.py              # or, inside the activated venv: python app.py
```

Open http://127.0.0.1:7860 (local only). The chat is in Hebrew and rendered right to left.

- The chat shows only your questions and what was actually delivered: the approved answer, or the Hebrew
  "no approved answer within the attempt limit" / technical-error notice.
- Drafts, Critic decisions and feedback never appear in the chat. Each question's full audit entry is appended to
  `logs/chat_<timestamp>_<id>.json` (one file per browser session). The collapsed **audit log** panel under the chat
  shows the last question's entry, for review and screenshots.
- The status line under the chat shows the end status, attempts used and total time.
- Requests are handled one at a time, so the shared client can pace calls per model.

### The five scenarios (Part D)

```bash
uv run python scenarios/run_scenarios.py              # all five, real models from .env
uv run python scenarios/run_scenarios.py --only 4     # one scenario (repeatable: --only 1 --only 3)
uv run python scenarios/run_scenarios.py --fake       # offline plumbing check, no quota used
```

| # | Scenario | Critic | Expected |
|---|---|---|---|
| 1 | Question answerable from the profile | LLM | APPROVED, with the supporting source lines recorded |
| 2 | Follow-up in the same conversation (two turns) | LLM | both APPROVED; turn 2 receives turn 1 as history |
| 3 | Detail not in the sources (cloud/AWS) | LLM | APPROVED answer saying the information is missing |
| 4 | Injected flawed first draft (invented team-lead role) | LLM | draft REJECTED, revised with feedback, re-evaluated, APPROVED |
| 5 | Attempts exhausted | **MOCK** (`MockRejectingCritic`) | 3 rejected attempts, then EXHAUSTED and the exhausted message |

Each run writes `logs/scenario_<n>.json` with the input, the full attempt log, what the user saw,
`expected_behavior`, the automatic `checks`, and `matched_expectation`.
Scenario 5 is marked `result_source: "MOCK_ALWAYS_REJECT (control-flow test)"`, and the console summary lists it
separately from the LLM results. The checks cover control flow only. Whether an approved answer is actually true
to the sources is checked by hand and recorded in each file's `manual_check`.

A full run makes about 6–8 Critic requests (scenario 5 uses none) and 8–11 Actor requests. Calls are paced per
model, so expect a few minutes with `gemini-4-hydrogen` (12 s between Critic calls). `--fake` writes to
`logs/fake_scenarios/` (gitignored) and never touches the real logs. The exit code is 0 only if every scenario matched.

### Tests

```bash
uv run pytest                     # or, inside the activated venv: pytest
```

The tests use fake Actor/Critic/LLM clients and block all network access.

## Design decisions

- **Two histories.** The history sent to the Actor and Critic holds only user questions and **approved** answers.
  A turn that ends EXHAUSTED or ERROR is left out of it, so a refusal or error notice never becomes something
  "the person said", and a follow-up can't build on an answer that was never approved.
  The chat UI still shows that turn: the user's question followed by the Hebrew end message
  (`TurnResult.display_turn`), so the visible conversation stays honest about what happened.
- **Strict evaluator parsing, with one exception.** If the Critic's whole output is wrapped in a single
  outer ```` ```json ```` fence, that fence is removed before `Evaluation.model_validate_json`, and the attempt is logged
  with `fence_stripped: true`. Nothing else is cleaned up. Text outside the fence, a bare ```` ``` ```` fence,
  a nested fence, a string `"true"`, a missing or blank field, or an extra field are all technical errors (ERROR), never approval.
- **Source references are internal.** Sources are sent to both models with `file:line |` prefixes so that the
  Critic can cite the supporting line (see `evaluation.feedback` in the audit log). The Actor is told never to
  repeat those references in user-facing answers.

## Models and settings used

All models are Google Gemini, free tier, called through the OpenAI-compatible endpoint. Each audit entry records
the models it used (`models`) and each call's latency.

| Setting | Scenario runs (`logs/scenario_*.json`) | Screenshots (`docs/screenshots/`) |
|---|---|---|
| Actor model | `gemini-3.5-flash-lite` | `gemini-3.5-flash-lite` |
| Actor `reasoning_effort` | not sent (model default) | not sent |
| Critic model | `gemini-4-hydrogen` | `gemini-3.5-flash-lite` * |
| Critic `reasoning_effort` | `low` | `low` |
| Critic output | `response_format: json_schema` (strict, from `Evaluation`) | same |
| Temperature / max tokens | not sent (provider defaults) | same |
| Attempts per question | 3 (`MAX_ATTEMPTS`) | 3 |
| Pacing | 12 s between hydrogen calls, 4 s between flash-lite calls | 4 s |
| Retries | at most 1 per call (429: server delay ≤ 60 s; 503: 8 s) | same |

\* `gemini-4-hydrogen` allows only 20 requests a day on the free tier, and the scenario runs used them up.
The screenshots were therefore taken with the Critic overridden for that session only:
`CRITIC_MODEL=gemini-3.5-flash-lite uv run python app.py`.
Scenario 5 uses `MockRejectingCritic` in place of an LLM Critic, by design.

## Submission contents

| Item (assignment Part E) | Where |
|---|---|
| Code, Actor and Critic prompts | `app.py`, `persona/`; prompts in `persona/prompts.py` |
| Background files (sample profile) | `me/linkedin.txt`, `me/summary.txt` |
| Dependencies, env example | `pyproject.toml`, `uv.lock`, `requirements.txt`, `.env.example` |
| Run instructions | this README |
| Scenario logs (input, attempts, output, expected vs actual, manual check) | `logs/scenario_1.json` … `logs/scenario_5.json` |
| Extra log: a real technical-error exit | `logs/scenario_4_error_503.json` (an earlier scenario 4 run stopped by two 503s) |
| Screenshots | `docs/screenshots/` |
| Architecture diagram | `docs/architecture.md`, `docs/architecture.png` |
| Report | [`docs/report.md`](docs/report.md) |

## Project layout

```
persona/config.py     env settings, MAX_ATTEMPTS = 3, per-model RPM table
persona/llm.py        OpenAI-SDK wrapper: pacing, one bounded 429/503 retry, latency
persona/sources.py    loads me/*.txt (line-numbered for traceable citations)
persona/prompts.py    ACTOR_SYSTEM, CRITIC_SYSTEM and message builders
persona/actor.py      generate(): one Actor call
persona/critic.py     Evaluation (Pydantic), evaluate(), MockRejectingCritic
persona/loop.py       run_turn(): the Actor–Critic loop, APPROVED / EXHAUSTED / ERROR
persona/audit_log.py  JSON audit-log writer
tests/                pytest suite (no network)
scenarios/            run_scenarios.py: the five Part D scenarios
```

Dependencies are managed with uv. After any change, regenerate `requirements.txt` with:
`uv export --format requirements-txt --no-hashes --no-emit-project -o requirements.txt`
