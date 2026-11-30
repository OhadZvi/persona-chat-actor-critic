# Persona Chat with an Actor–Critic loop: report

## 1. What was built

A local Gradio chat (Hebrew, right to left) that answers questions as a fictional student, using only two
background files: `me/linkedin.txt` and `me/summary.txt`. Each question runs through `run_turn`:

1. The **Actor** (one LLM call) writes a candidate answer.
2. The **Critic** (a separate call with its own system prompt) returns JSON.
3. The app validates that JSON with `Evaluation.model_validate_json` and branches only on the validated `is_acceptable`.

A rejected answer goes back to the Actor together with the Critic's feedback, for at most 3 attempts. The turn
ends as APPROVED, EXHAUSTED (3 rejections) or ERROR (a failed LLM call or invalid Critic output). Drafts and feedback
go only to the JSON audit log. The chat shows the question and either the approved answer or a Hebrew end message.
Models used: Actor `gemini-3.5-flash-lite`, Critic `gemini-4-hydrogen` with `reasoning_effort=low`.
The README has the full settings.

## 2. Architecture

![Architecture diagram](architecture.png)

The blue arrow is the feedback arc: the rejected answer plus the feedback go back to the Actor. Only approved
answers enter the LLM history, so a follow-up question can never build on a rejected or failed turn.

## 3. Results of the five scenarios

| # | Scenario | Critic | Expected | Actual | Match |
|---|---|---|---|---|---|
| 1 | Answerable question ("מה אתה לומד, ואיפה?") | LLM | APPROVED, supporting line identified | APPROVED on attempt 1. Supporting lines linkedin.txt:41–42; the Critic cited lines 12 and 41–42 | ✅ |
| 2 | Follow-up, two turns ("…ומה בדיוק היה החלק שלך בו?") | LLM | Both APPROVED, turn 2 uses turn 1's context | Both APPROVED. Turn 2 correctly read "בו" as ShiftSwap from turn 1 (linkedin.txt:52) | ✅ |
| 3 | Missing detail (AWS / cloud) | LLM | Says the information is missing, invents nothing | "זה לא מופיע בפרופיל שלי, אז אני לא רוצה לנחש", then the real tool list (lines 63–64). APPROVED | ✅ |
| 4 | Injected flawed draft (invented "team lead") | LLM | Rejected with reasons, revised, re-evaluated | Draft rejected, revision APPROVED on attempt 2 (section 4) | ✅ |
| 5 | Attempts exhausted | **MOCK** | 3 rejections, stop, exhausted message | 3 attempts, EXHAUSTED, the Hebrew limit message shown, no draft shown | ✅ (control-flow test) |

The LLM results (scenarios 1–4) and the mock result (scenario 5) are reported separately. The scenario-5 log is
labelled `MOCK_ALWAYS_REJECT (control-flow test)`.

**Technical errors observed.** `gemini-4-hydrogen` often returned HTTP 503 ("overloaded"). Scenarios 1 and 3
recovered through the single allowed retry. Two earlier runs of scenario 4 got a second 503 on the re-evaluation and
correctly ended as ERROR. The revision was never shown, because it had not been evaluated. One of those runs is kept
as `logs/scenario_4_error_503.json`. Scenario 4 was then re-run and succeeded.

## 4. How the feedback changed an answer (scenario 4)

The first draft was injected through `forced_first_draft`. It contains an invented personal fact:

<p dir="rtl">אני עובד ב-Routely כראש צוות Backend ומנהל שלושה מפתחים. בין השאר בניתי שם שירות Python (FastAPI) שמקצה חלונות משלוח לכ-12,000 הזמנות ביום.</p>

The Critic rejected it with this feedback:

<p dir="rtl">התשובה נכשלת בקריטריון הביסוס (Grounding): הטענה "כראש צוות Backend ומנהל שלושה מפתחים" אינה מופיעה במקורות וסותרת את linkedin.txt:19, שם מצוין שהתפקיד הוא Backend Developer (Student, part-time). יש להסיר את הטענה על ניהול צוות ולהחליף אותה בתיאור התפקיד המדויק מהמקור.</p>

The feedback names the failed criterion, quotes the exact false claim, cites the contradicting source line and says
what to replace. The Actor received the rejected text plus this feedback, and its revision changed exactly that part:

<p dir="rtl">אני עובד ב-Routely כמפתח Backend במשרה חלקית סטודנטיאלית. בין השאר בניתי שם שירות Python (FastAPI) שמקצה חלונות משלוח לכ-12,000 הזמנות ביום.</p>

The invented leadership role is gone, and the grounded FastAPI sentence (line 22) was kept unchanged. The revision
was evaluated again and approved, with citations to lines 19–20 and 22. Screenshot: `screenshots/03_scenario4_review.png`.

## 5. Why a valid schema does not guarantee a correct answer

Pydantic validation checks form only:
- `is_acceptable` is a real boolean;
- `feedback` is a non-empty string;
- there are no extra fields.

It cannot check that the decision is right. `{"is_acceptable": true, "feedback": "התשובה תקינה לחלוטין…"}` is
perfectly valid, and the Critic returned exactly that for a garbled answer (section 6). The validated boolean is
still only the opinion of another LLM, and that LLM can miss an invented fact, misread a source or be lenient.
Even the line citations in the feedback are just text: the code does not check that the cited line says what the
Critic claims.

What the schema does guarantee is safe control flow:
- there is no keyword search in free text;
- a missing field or malformed JSON ends the turn as ERROR, never as approval;
- every decision is logged in the same structure.

Correctness needs something outside the schema. Here that was the manual check against the sources. In a real
system it could also be code-level checks, such as verifying that cited lines exist and contain the claimed facts.

## 6. The Critic limitation found in the manual check

I checked every approved LLM answer (scenarios 1, 2 with both turns, 3 and 4) claim by claim against the cited lines.
The per-claim results are in `manual_check` in each `logs/scenario_<n>.json`. **Every factual claim was supported.**
The Critic's grounding checks were reliable: it caught the invented role, and its citations pointed at the right lines.

The limitation is **language quality**. Criterion 4 (clarity and the Actor's style rules) was barely enforced:

- Scenario 2: the Critic approved "לסחור במשמרות", a literal translation of "trade shifts"; natural Hebrew is
  "להחליף משמרות". It also approved the clumsy "עובדים שהם סטודנטים".
- Scenario 4: it approved the non-standard "במשרה חלקית סטודנטיאלית".
- In a chat session used for the screenshots (with `gemini-3.5-flash-lite` as the Critic), the Actor wrote
  "worker" partly in Japanese katakana ("לוורーカー") and the non-word "הייצוחים". The Critic answered
  "התשובה תקינה לחלוטין" ("completely fine") and approved it:

![Garbled answer approved by the Critic](screenshots/04_critic_limitation_garbled_answer.png)

My explanation: the Critic's prompt, and the citations it is asked to give, make grounding the concrete task.
"Clarity" is vague, and an LLM reading Hebrew silently corrects small errors, just as a human skimming would.
Possible fixes:
- make criterion 4 concrete, for example: "reject any word that is not Hebrew or an established technical term, and quote it";
- add a cheap programmatic check before the Critic, such as a regex for non-Hebrew, non-Latin scripts;
- use the stronger Critic model consistently.

## 7. Screenshots

- `screenshots/01_chat.png`: a conversation with a follow-up ("ומה עשית שם בנוסף?") and a question whose answer is
  not in the profile (GPA). Every answer was approved on attempt 1.
- `screenshots/02_audit_panel.png`: the audit panel for the last question. It shows the candidate answer, the
  validated evaluation with the Critic's cited lines, and per-call model, latency and retries.
- `screenshots/03_scenario4_review.png`: scenario 4's reject → feedback → revise → approve sequence, from `logs/scenario_4.json`.
- `screenshots/04_critic_limitation_garbled_answer.png`: the garbled answer the Critic approved (section 6).

The screenshots show no API keys: the key lives only in `.env`, which is not committed and never displayed.
