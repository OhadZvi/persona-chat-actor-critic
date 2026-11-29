# Persona Chat with an Actor–Critic review loop

AI Systems, Assignment 1. A local Gradio chat that answers questions in Hebrew *as* the (fictional, sample)
person described in `me/linkedin.txt` and `me/summary.txt`. For every question an **Actor** LLM call writes a draft
and a separate **Critic** LLM call evaluates it, returning a Pydantic-validated `Evaluation`.
An approved draft is shown to the user. A rejected draft goes back to the Actor with the Critic's feedback,
up to 3 attempts in total. Any technical failure ends the turn with an error message.

## Requirements

- Python **3.11+** (developed and tested on **3.12**, pinned in `.python-version`)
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

### Tests

```bash
uv run pytest                     # or, inside the activated venv: pytest
```

The tests use fake Actor/Critic/LLM clients and block all network access.

*Not built yet:* the scenario runner (`python scenarios/run_scenarios.py`).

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

The models and reasoning-effort settings come from `.env` and are recorded in every audit-log entry (`models`),
together with each call's latency. The final values used for the submitted scenario logs will be listed here.

## Project layout

```
persona/config.py     env settings, MAX_ATTEMPTS = 3, per-model RPM table
persona/llm.py        OpenAI-SDK wrapper: pacing, one bounded 429 retry, latency
persona/sources.py    loads me/*.txt (line-numbered for traceable citations)
persona/prompts.py    ACTOR_SYSTEM, CRITIC_SYSTEM and message builders
persona/actor.py      generate(): one Actor call
persona/critic.py     Evaluation (Pydantic), evaluate(), MockRejectingCritic
persona/loop.py       run_turn(): the Actor–Critic loop, APPROVED / EXHAUSTED / ERROR
persona/audit_log.py  JSON audit-log writer
tests/                pytest suite (no network)
```

Dependencies are managed with uv. After any change, regenerate `requirements.txt` with:
`uv export --format requirements-txt --no-hashes --no-emit-project -o requirements.txt`
