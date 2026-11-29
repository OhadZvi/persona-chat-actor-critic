# Architecture

Each user question goes through one `run_turn` (persona/loop.py). The **Actor** writes a candidate answer and the
**Critic** evaluates it. The Critic's output is validated as a Pydantic `Evaluation`, and only the validated
`is_acceptable` decides what happens next. A rejection sends the rejected answer and its feedback back to the
Actor (the blue arrow), for at most 3 attempts per question. There are three ways out: **APPROVED**, **EXHAUSTED**
and **ERROR**. An LLM call reaches ERROR only after its single bounded retry (429/503) has also failed.
Only an approved answer is appended to the LLM history that later questions see.

The audit log and the scenario 4/5 test doubles are left out of the drawing for readability; see the table below.
A rendered copy for the report is in [architecture.png](architecture.png).

```mermaid
flowchart TD
    HIST[("LLM history<br/>questions + approved answers")]
    Q(["User question"])
    SRC["Sources · me/<br/>linkedin.txt, summary.txt<br/>(sample profile)"]

    subgraph LOOP["run_turn · persona/loop.py · up to 3 attempts, reset for every question"]
        ACT["<b>Actor</b> · ACTOR_MODEL<br/>ACTOR_SYSTEM: role, style, grounding"]
        CRIT["<b>Critic</b> · CRITIC_MODEL<br/>CRITIC_SYSTEM: 4 criteria<br/>same context + candidate answer"]
        VAL{"Pydantic<br/>Evaluation"}
        DEC{"is_acceptable?"}
        LEFT{"attempts<br/>left?"}
    end

    OK(["<b>APPROVED</b><br/>show the answer"])
    EXH(["<b>EXHAUSTED</b><br/>attempt-limit message"])
    ERR(["<b>ERROR</b><br/>technical-error message"])
    DISP["Visible chat · Gradio, Hebrew RTL"]

    HIST --> ACT
    Q --> ACT
    SRC --> ACT
    ACT -->|"candidate answer"| CRIT
    CRIT -->|"raw JSON"| VAL
    VAL -->|"valid"| DEC
    DEC -->|"true"| OK
    DEC -->|"false"| LEFT
    LEFT -->|"yes: rejected answer + feedback"| ACT
    LEFT -->|"no"| EXH
    VAL -->|"invalid JSON /<br/>missing field"| ERR
    ACT -.->|"call failed"| ERR
    CRIT -.->|"call failed"| ERR

    OK --> DISP
    EXH --> DISP
    ERR --> DISP
    OK -.->|"append question + answer"| HIST

    %% linkStyle 8 = the 9th edge above (the feedback arc). Keep the edge order if you edit.
    %% HIST is declared first so the layout puts it at the top (the append edge becomes the back edge).
    linkStyle 8 stroke:#1565c0,stroke-width:4px,color:#1565c0
    classDef exitOk fill:#d9f2d9,stroke:#2e7d32,color:#1b3d1b
    classDef exitStop fill:#fff1cc,stroke:#b07d00,color:#4d3800
    classDef exitErr fill:#fde0dc,stroke:#c62828,color:#5c1010
    class OK exitOk
    class EXH exitStop
    class ERR exitErr
```

## Components

| Element in the diagram | Code | Notes |
|---|---|---|
| Background sources | `me/linkedin.txt`, `me/summary.txt`, `persona/sources.py` | Sent to both roles with `file:line \|` prefixes so the Critic can cite lines. The Actor never shows them. |
| Chat UI, visible chat | `app.py` | Shows questions and what was delivered: an approved answer, or the exhausted/error notice. |
| LLM history | `TurnResult.history` | Only questions and approved answers. EXHAUSTED/ERROR turns are shown but kept out of it. |
| Actor | `persona/actor.py`, `ACTOR_SYSTEM` in `persona/prompts.py` | Separate call and system prompt from the Critic. |
| Critic | `persona/critic.py`, `CRITIC_SYSTEM` in `persona/prompts.py` | Asks for JSON matching the `Evaluation` schema (`response_format: json_schema`). |
| Evaluation (validation) | `Evaluation`, `parse_evaluation()` in `persona/critic.py` | `strict`, `extra="forbid"`, non-blank feedback. A single outer `json` code fence is stripped first and logged as `fence_stripped`. |
| Feedback arc | `run_turn` in `persona/loop.py` | The next Actor call receives the rejected answer and the Critic's feedback. |
| LLM calls | `persona/llm.py` | Paced per model, under the free-tier RPM. One bounded retry on 429/503. Anything else is ERROR. |
| Audit log | `persona/audit_log.py` → `logs/chat_*.json`, `logs/scenario_<n>.json` | On ERROR, `evaluation_completed: false` plus the error. No content decision is recorded. |
| Test doubles | `forced_first_draft`, `MockRejectingCritic` | Used by scenarios 4 and 5. Mock runs are labelled `MOCK_ALWAYS_REJECT (control-flow test)`. |
