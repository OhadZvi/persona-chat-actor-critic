"""Message layout, Evaluation validation, LLM wrapper (pacing, bounded 429 retry) and config. No network."""

from __future__ import annotations

from types import SimpleNamespace

import httpx2
import openai
import pytest

from conftest import FakeChatClient
from persona import actor, critic
from persona.config import DEFAULT_RPM, Settings, load_settings, rpm_for_model
from persona.critic import EVALUATION_RESPONSE_FORMAT, Evaluation, EvaluationError, parse_evaluation
from persona.llm import EmptyResponseError, LLMClient, QuotaExceededError, ServiceUnavailableError
from persona.prompts import ACTOR_SYSTEM, CRITIC_SYSTEM, STYLE_RULES
from persona.sources import load_sources

HISTORY = [
    {"role": "user", "content": "איפה אתה עובד?"},
    {"role": "assistant", "content": "ב-Routely."},
]


# ---------- Actor message layout (slide 19) ----------

def test_actor_messages_system_history_question(sources):
    llm = FakeChatClient("תשובה")
    result = actor.generate("ומה עשית שם?", HISTORY, sources, llm=llm, model="m", reasoning_effort="low")

    msgs = llm.calls[0]["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"].startswith(ACTOR_SYSTEM)
    assert "linkedin.txt:2 | Backend Developer at Routely" in msgs[0]["content"]
    assert "summary.txt:2 | I like bouldering." in msgs[0]["content"]
    assert msgs[1:3] == HISTORY
    assert msgs[3] == {"role": "user", "content": "ומה עשית שם?"}
    assert llm.calls[0]["reasoning_effort"] == "low"
    assert llm.calls[0].get("response_format") is None
    assert result.text == "תשובה" and result.meta.model == "m"


def test_actor_revision_message_contains_rejected_answer_and_feedback(sources):
    llm = FakeChatClient("מתוקן")
    actor.generate("q?", [], sources, rejected="טיוטה פגומה", feedback="הסר את X", llm=llm, model="m")

    last = llm.calls[0]["messages"][-1]
    assert last["role"] == "user"
    assert "q?" in last["content"] and "טיוטה פגומה" in last["content"] and "הסר את X" in last["content"]
    assert len(llm.calls[0]["messages"]) == 2  # system + revision request, no stray turns


def test_actor_requires_both_rejected_and_feedback(sources):
    with pytest.raises(ValueError):
        actor.generate("q", [], sources, rejected="x", llm=FakeChatClient("y"), model="m")


# ---------- Critic message layout and validation (slide 20) ----------

def test_critic_messages_and_structured_output_request(sources):
    llm = FakeChatClient('{"is_acceptable": false, "feedback": "הטענה X לא במקורות; הסר אותה."}')
    result = critic.evaluate("שאלה?", "תשובה מועמדת", HISTORY, sources, llm=llm, model="c",
                             reasoning_effort="low")

    call = llm.calls[0]
    assert call["response_format"] is EVALUATION_RESPONSE_FORMAT
    assert call["reasoning_effort"] == "low"
    system, user = call["messages"]
    assert system == {"role": "system", "content": CRITIC_SYSTEM}
    for needle in ("linkedin.txt:2 | Backend Developer at Routely", "איפה אתה עובד?", "ב-Routely.",
                   "שאלה?", "תשובה מועמדת"):
        assert needle in user["content"]
    assert result.evaluation == Evaluation(is_acceptable=False, feedback="הטענה X לא במקורות; הסר אותה.")


def test_critic_system_spells_out_criteria_and_style():
    for needle in ("Grounding", "Answers the question", "Missing information", "ACCEPTABLE",
                   "Clarity and style", STYLE_RULES, '"is_acceptable"', '"feedback"'):
        assert needle in CRITIC_SYSTEM
    assert STYLE_RULES in ACTOR_SYSTEM


def test_actor_system_forbids_showing_source_references():
    assert "Never write them, file names, or line numbers in your answer" in ACTOR_SYSTEM


def test_parse_evaluation_valid_and_invalid():
    assert parse_evaluation('{"is_acceptable": true, "feedback": " ok "}') == (
        Evaluation(is_acceptable=True, feedback="ok"),
        False,
    )
    assert parse_evaluation('  ```JSON\n{"is_acceptable": false, "feedback": "fix X"}\n```  ') == (
        Evaluation(is_acceptable=False, feedback="fix X"),
        True,
    )
    with pytest.raises(EvaluationError) as info:
        parse_evaluation('{"is_acceptable": true, "feedback": "x", "score": 9}')
    assert "score" in str(info.value) and info.value.raw.endswith("9}")


def test_response_schema_requires_both_fields():
    schema = EVALUATION_RESPONSE_FORMAT["json_schema"]["schema"]
    assert set(schema["required"]) == {"is_acceptable", "feedback"}
    assert schema["properties"]["is_acceptable"]["type"] == "boolean"


# ---------- Sources ----------

def test_real_sources_load_and_are_marked_as_sample():
    loaded = load_sources()
    assert [s.name for s in loaded.files] == ["linkedin.txt", "summary.txt"]
    for s in loaded.files:
        assert s.text.splitlines()[0] == "*** SAMPLE PROFILE – FICTIONAL ***"


# ---------- LLM wrapper: pacing, bounded retry, latency ----------

class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _completion(text: str | None = "ok", finish: str = "stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
    )


def _rate_limit(body: object, headers: dict[str, str] | None = None) -> openai.RateLimitError:
    response = httpx2.Response(429, headers=headers or {},
                               request=httpx2.Request("POST", "https://example.invalid/chat"))
    return openai.RateLimitError("Resource has been exhausted", response=response, body=body)


class FakeSDK:
    """Mimics `openai.OpenAI().chat.completions.create`, scripted per call."""

    def __init__(self, clock: FakeClock, *outcomes, call_seconds: float = 0.25) -> None:
        self.outcomes = list(outcomes)
        self.kwargs: list[dict] = []
        self.clock, self.call_seconds = clock, call_seconds
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs.append(kwargs)
        self.clock.now += self.call_seconds
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def _settings(actor_model="gemini-3.5-flash-lite", critic_model="gemini-4-hydrogen", **kw) -> Settings:
    base = dict(base_url="https://example.invalid/", api_key="test", actor_model=actor_model,
                critic_model=critic_model, actor_reasoning_effort=None, critic_reasoning_effort="low",
                actor_rpm=rpm_for_model(actor_model), critic_rpm=rpm_for_model(critic_model))
    return Settings(**{**base, **kw})


def _client(clock: FakeClock, sdk: FakeSDK, settings: Settings | None = None) -> LLMClient:
    return LLMClient(settings or _settings(), sdk_client=sdk, sleep=clock.sleep, clock=clock)


MSG = [{"role": "user", "content": "hi"}]


def test_pacing_interval_depends_on_model():
    clock = FakeClock()
    sdk = FakeSDK(clock, *[_completion() for _ in range(4)])
    llm = _client(clock, sdk)
    assert llm.min_interval_s("gemini-4-hydrogen") == 12.0
    assert llm.min_interval_s("gemini-3.5-flash-lite") == 4.0

    llm.chat(model="gemini-4-hydrogen", messages=MSG)
    second = llm.chat(model="gemini-4-hydrogen", messages=MSG)
    assert clock.sleeps == [pytest.approx(11.75)]  # 12 s slot minus the 0.25 s call
    assert second.meta.wait_ms == 11750 and second.meta.latency_ms == 250

    clock.sleeps.clear()
    llm.chat(model="gemini-3.5-flash-lite", messages=MSG)  # other model: its own budget
    llm.chat(model="gemini-3.5-flash-lite", messages=MSG)
    assert clock.sleeps == [pytest.approx(3.75)]


def test_shared_model_uses_the_stricter_budget():
    clock = FakeClock()
    llm = _client(clock, FakeSDK(clock), _settings(critic_model="gemini-3.5-flash-lite", critic_rpm=3))
    assert llm.min_interval_s("gemini-3.5-flash-lite") == 20.0


def test_request_kwargs_reasoning_effort_and_sdk_retries_disabled():
    clock = FakeClock()
    sdk = FakeSDK(clock, _completion(), _completion())
    llm = _client(clock, sdk)
    fmt = {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}}
    llm.chat(model="gemini-4-hydrogen", messages=MSG, reasoning_effort="low", response_format=fmt)
    llm.chat(model="gemini-3.5-flash-lite", messages=MSG, reasoning_effort=None)
    assert sdk.kwargs[0] == {"model": "gemini-4-hydrogen", "messages": MSG, "reasoning_effort": "low",
                             "response_format": fmt}
    assert "reasoning_effort" not in sdk.kwargs[1]
    assert LLMClient(_settings())._sdk.max_retries == 0  # constructs a client; no request is made


def test_429_is_retried_once_after_suggested_delay():
    clock = FakeClock()
    body = [{"error": {"code": 429, "details": [{"@type": "RetryInfo", "retryDelay": "17s"}]}}]
    sdk = FakeSDK(clock, _rate_limit(body), _completion("done"))
    result = _client(clock, sdk).chat(model="gemini-4-hydrogen", messages=MSG)

    assert result.text == "done" and len(sdk.kwargs) == 2
    assert clock.sleeps == [17.0]
    assert (result.meta.retries, result.meta.retry_reason, result.meta.wait_ms) == (1, "429", 17000)
    assert result.meta.latency_ms == 250 and result.meta.prompt_tokens == 11


def test_429_twice_raises_without_a_third_request():
    clock = FakeClock()
    sdk = FakeSDK(clock, _rate_limit({}, {"retry-after": "5"}), _rate_limit({}, {"retry-after": "5"}),
                  _completion())
    with pytest.raises(QuotaExceededError, match="429 from gemini-4-hydrogen after one 429 retry"):
        _client(clock, sdk).chat(model="gemini-4-hydrogen", messages=MSG)
    assert len(sdk.kwargs) == 2


@pytest.mark.parametrize(
    "error",
    [
        _rate_limit({"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}),
        _rate_limit({}, {"retry-after": "3600"}),  # longer than MAX_RETRY_DELAY_S
    ],
)
def test_429_daily_quota_or_long_delay_is_not_retried(error):
    clock = FakeClock()
    sdk = FakeSDK(clock, error, _completion())
    with pytest.raises(QuotaExceededError, match="not retried"):
        _client(clock, sdk).chat(model="gemini-4-hydrogen", messages=MSG)
    assert len(sdk.kwargs) == 1 and clock.sleeps == []


def _status_error(code: int) -> openai.APIStatusError:
    response = httpx2.Response(code, request=httpx2.Request("POST", "https://example.invalid/chat"))
    cls = openai.InternalServerError if code >= 500 else openai.APIStatusError
    return cls(f"Error code: {code}", response=response, body=None)


def test_503_is_retried_once_after_fixed_delay_and_pacing():
    clock = FakeClock()
    sdk = FakeSDK(clock, _status_error(503), _completion("done"))
    result = _client(clock, sdk).chat(model="gemini-4-hydrogen", messages=MSG)

    assert result.text == "done" and len(sdk.kwargs) == 2
    # 8 s fixed wait, then pacing tops it up to the 12 s slot (the failed request may count toward RPM).
    assert clock.sleeps == [8.0, pytest.approx(3.75)]
    assert (result.meta.retries, result.meta.retry_reason, result.meta.wait_ms) == (1, "503", 11750)


def test_503_twice_raises_without_a_third_request():
    clock = FakeClock()
    sdk = FakeSDK(clock, _status_error(503), _status_error(503), _completion())
    with pytest.raises(ServiceUnavailableError, match="503 from gemini-4-hydrogen after one 503 retry"):
        _client(clock, sdk).chat(model="gemini-4-hydrogen", messages=MSG)
    assert len(sdk.kwargs) == 2


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (_status_error(503), _rate_limit({}, {"retry-after": "1"}), QuotaExceededError),
        (_rate_limit({}, {"retry-after": "1"}), _status_error(503), ServiceUnavailableError),
    ],
)
def test_retry_budget_is_shared_between_429_and_503(first, second, expected):
    clock = FakeClock()
    sdk = FakeSDK(clock, first, second, _completion())
    with pytest.raises(expected):
        _client(clock, sdk).chat(model="gemini-4-hydrogen", messages=MSG)
    assert len(sdk.kwargs) == 2


@pytest.mark.parametrize("code", [400, 500, 502])
def test_other_status_codes_are_not_retried(code):
    clock = FakeClock()
    sdk = FakeSDK(clock, _status_error(code), _completion())
    with pytest.raises(openai.APIStatusError):
        _client(clock, sdk).chat(model="gemini-4-hydrogen", messages=MSG)
    assert len(sdk.kwargs) == 1 and clock.sleeps == []


def test_other_api_errors_are_not_retried():
    clock = FakeClock()
    err = openai.APIConnectionError(request=httpx2.Request("POST", "https://example.invalid/chat"))
    sdk = FakeSDK(clock, err, _completion())
    with pytest.raises(openai.APIConnectionError):
        _client(clock, sdk).chat(model="gemini-4-hydrogen", messages=MSG)
    assert len(sdk.kwargs) == 1


def test_empty_response_is_an_error():
    clock = FakeClock()
    with pytest.raises(EmptyResponseError, match="SAFETY"):
        _client(clock, FakeSDK(clock, _completion(None, "SAFETY"))).chat(model="m", messages=MSG)


# ---------- Config ----------

def test_rpm_for_model():
    assert rpm_for_model("gemini-4-hydrogen") == 5
    assert rpm_for_model("gemini-3.5-flash-lite") == 15
    assert rpm_for_model("some-other-model") == DEFAULT_RPM
    assert rpm_for_model("some-other-model", "30") == 30


def test_load_settings_reads_env(monkeypatch):
    for k, v in {"LLM_BASE_URL": "https://x/", "LLM_API_KEY": "k", "ACTOR_MODEL": "gemini-3.5-flash-lite",
                 "CRITIC_MODEL": "gemini-4-hydrogen", "ACTOR_REASONING_EFFORT": "",
                 "ACTOR_RPM": "", "CRITIC_RPM": ""}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("CRITIC_REASONING_EFFORT", raising=False)
    s = load_settings(env_file=None)
    assert s.critic_reasoning_effort == "low" and s.actor_reasoning_effort is None
    assert (s.actor_rpm, s.critic_rpm) == (15, 5)
    info = s.models_info()
    assert info["critic"] == "gemini-4-hydrogen" and "k" not in info.values()
    assert s.models_info(critic_label="MOCK")["critic_reasoning_effort"] is None

    monkeypatch.setenv("CRITIC_REASONING_EFFORT", "")
    assert load_settings(env_file=None).critic_reasoning_effort is None
