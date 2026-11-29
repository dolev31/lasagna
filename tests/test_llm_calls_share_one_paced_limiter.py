"""Every model call in a process shares one limiter, which honours Retry-After.

The harness slept ten seconds after every agentic query and retried a failed
answer 5, 15, 30 and 60 seconds later, whatever the endpoint said, and forced
any sweep with an agentic arm to run one task at a time. A shared token bucket
now spaces the calls of every task at the configured rate, a Retry-After
holds every caller back for as long as the endpoint asked, and retries back
off exponentially with jitter. No wait is fixed.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from lasagna.core import rate_limiter
from lasagna.core.rate_limiter import LLMCallLimiter, is_retryable, retry_after_seconds
from lasagna.utils.token_usage import EVAL, SYSTEM, UsageMeter, llm_stage
from tests._recording_stubs import corpus, generation_rows, harness_fixture, sample


@pytest.fixture
def harness(monkeypatch):
    yield from harness_fixture(monkeypatch)


class Clock:
    """A clock that only moves when somebody sleeps on it."""

    def __init__(self):
        self.now = 100.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    async def asleep(self, seconds):
        self.sleep(seconds)


def _limiter(clock, **kw):
    return LLMCallLimiter(
        clock=clock, sleep=clock.sleep, asleep=clock.asleep, rng=lambda: 0.0, **kw
    )


class _RateLimited(Exception):
    def __init__(self, retry_after="7"):
        super().__init__("Error code: 429 - Too Many Requests")
        self.status_code = 429
        self.response = SimpleNamespace(status_code=429, headers={"Retry-After": retry_after})


class _FakeClient:
    """Answers 429 with a Retry-After the first ``fail`` times, then answers."""

    def __init__(self, fail=1, retry_after="7"):
        self.fail, self.retry_after, self.calls = fail, retry_after, 0

    def create(self):
        self.calls += 1
        if self.calls <= self.fail:
            raise _RateLimited(self.retry_after)
        return "ok"


def test_calls_are_spaced_at_the_configured_rate():
    clock = Clock()
    limiter = _limiter(clock, requests_per_minute=60)
    start = clock()
    times = []
    for _ in range(4):
        limiter.acquire()
        times.append(clock() - start)
    assert times == [0.0, 1.0, 2.0, 3.0]


def test_callers_booking_at_once_are_spaced_not_burst():
    """After a burst of one second's worth, concurrent callers each borrow against
    the bucket, so each waits one slot longer than the last."""
    clock = Clock()
    limiter = _limiter(clock, requests_per_minute=120)
    waits = [limiter.reserve() for _ in range(5)]
    assert waits == [0.0, 0.0, 0.5, 1.0, 1.5]


def test_tokens_per_minute_paces_large_calls():
    clock = Clock()
    limiter = _limiter(clock, tokens_per_minute=600)  # 10 tokens a second
    assert limiter.reserve(10) == 0.0
    assert limiter.reserve(10) == pytest.approx(1.0)
    limiter.settle(estimated=10, actual=30)  # the call was bigger than booked
    assert limiter.reserve(10) == pytest.approx(4.0)


def test_a_retry_after_from_the_endpoint_is_honoured_and_holds_everyone():
    clock = Clock()
    limiter = _limiter(clock, requests_per_minute=600, backoff_base_s=1.0)
    client = _FakeClient(fail=1, retry_after="7")
    assert limiter.call(client.create) == "ok"
    assert client.calls == 2
    assert clock.slept and max(clock.slept) >= 7.0
    assert limiter.stats["retry_after_pauses"] == 1
    # Another caller booking right after the 429 waits out the same pause.
    clock2 = Clock()
    shared = _limiter(clock2)
    shared.pause_for(7.0)
    assert shared.reserve() == pytest.approx(7.0)


def test_backoff_is_exponential_jittered_and_capped():
    clock = Clock()
    limiter = LLMCallLimiter(clock=clock, rng=lambda: 1.0, backoff_base_s=1.0, backoff_max_s=10)
    assert [limiter.backoff_s(a) for a in range(5)] == [1.0, 2.0, 4.0, 8.0, 10.0]
    low = LLMCallLimiter(clock=clock, rng=lambda: 0.0, backoff_base_s=1.0)
    assert low.backoff_s(3) == 4.0  # half the ceiling: the jitter's floor


def test_a_request_the_endpoint_will_refuse_again_is_not_retried():
    clock = Clock()
    limiter = _limiter(clock)

    class _BadRequest(Exception):
        status_code = 400

    calls = []

    def fn():
        calls.append(1)
        raise _BadRequest("Error code: 400 - content_filter")

    with pytest.raises(_BadRequest):
        limiter.call(fn)
    assert calls == [1] and clock.slept == []


def test_async_calls_retry_without_blocking_the_loop():
    clock = Clock()
    limiter = _limiter(clock)
    client = _FakeClient(fail=2, retry_after="3")

    async def call():
        return client.create()

    assert asyncio.run(limiter.acall(call)) == "ok"
    assert client.calls == 3
    assert all(s >= 3.0 for s in clock.slept)


@pytest.mark.parametrize(
    "exc, seconds",
    [
        (_RateLimited("12"), 12.0),
        (SimpleNamespace(response=SimpleNamespace(headers={"retry-after-ms": "1500"})), 1.5),
        (Exception("Rate limit reached. Please try again in 20s."), 20.0),
        (Exception("Please retry after 250 ms"), 0.25),
        (Exception("boom"), None),
    ],
)
def test_retry_after_is_read_from_headers_and_messages(exc, seconds):
    assert retry_after_seconds(exc) == seconds


def test_what_is_retried():
    assert is_retryable(_RateLimited())
    assert is_retryable(TimeoutError())
    assert not is_retryable(RuntimeError("the generator needs an LLM"))
    assert not is_retryable(ValueError("bad"))


def test_the_settings_build_the_shared_limiter(monkeypatch):
    monkeypatch.setenv("RAG_EVAL_LLM_RPM", "90")
    monkeypatch.setenv("RAG_EVAL_LLM_TPM", "200000")
    monkeypatch.setenv("RAG_EVAL_LLM_MAX_RETRIES", "3")
    rate_limiter.configure_llm_limiter(None)
    try:
        limiter = rate_limiter.get_llm_limiter()
        assert (limiter.requests_per_minute, limiter.tokens_per_minute) == (90.0, 200000.0)
        assert limiter.max_retries == 3 and limiter.enabled
    finally:
        rate_limiter.configure_llm_limiter(None)


def test_a_bad_setting_is_refused(monkeypatch):
    from lasagna.core.config import ConfigError, eval_recording_settings

    monkeypatch.setenv("RAG_EVAL_LLM_RPM", "fast")
    with pytest.raises(ConfigError, match="RAG_EVAL_LLM_RPM"):
        eval_recording_settings()


# -- every model call goes through it --------------------------------------------


def test_the_langchain_callback_books_each_call_and_honours_a_retry_after():
    from lasagna.utils.token_usage import usage_callback_handler

    clock = Clock()
    rate_limiter.configure_llm_limiter(_limiter(clock, requests_per_minute=60))
    try:
        handler = usage_callback_handler()
        for run in ("a", "b"):
            handler.on_chat_model_start({}, [[SimpleNamespace(content="hello")]], run_id=run)
        assert clock.slept == [1.0]
        handler.on_llm_error(_RateLimited("5"), run_id="b")
        handler.on_chat_model_start({}, [[SimpleNamespace(content="hi")]], run_id="c")
        assert clock.slept[-1] >= 5.0
    finally:
        rate_limiter.configure_llm_limiter(None)


def test_the_judge_client_books_each_call():
    from lasagna.utils.token_usage import instrument_openai_client

    clock = Clock()
    rate_limiter.configure_llm_limiter(_limiter(clock, requests_per_minute=60))
    response = SimpleNamespace(
        model="judge-2026",
        system_fingerprint="fp_j",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
    )
    completions = SimpleNamespace(create=lambda **kw: response)
    client = instrument_openai_client(
        SimpleNamespace(chat=SimpleNamespace(completions=completions))
    )
    try:
        meter = UsageMeter()
        with meter, meter.scope(EVAL):
            for _ in range(3):
                client.chat.completions.create(messages=[{"role": "user", "content": "x"}])
        assert clock.slept == [1.0, 1.0]
        assert meter.models(EVAL) == [
            {"model": "judge-2026", "system_fingerprint": "fp_j", "responses": 3}
        ]
    finally:
        rate_limiter.configure_llm_limiter(None)


def test_a_disabled_limiter_never_waits_for_capacity():
    limiter = LLMCallLimiter()
    assert not limiter.enabled
    assert [limiter.reserve(10_000) for _ in range(5)] == [0.0] * 5


def test_the_harness_retries_an_answer_on_the_endpoints_retry_after(harness):
    """No 5/15/30/60-second ladder and no pause after an agentic query: the wait
    is the endpoint's Retry-After, or a jittered backoff."""
    harness.generator.fail_first = 1
    harness.generator.common = "tardigrade"
    result = harness.run(corpus(12, 1), [sample(0)])
    assert result.error is None, result.error
    (row,) = generation_rows(result)
    assert row["_answer_pipeline"] == "tardigrade"
    assert harness.sleeps and harness.sleeps[0] >= 3.0
    assert not {5, 15, 30, 60} & set(harness.sleeps)


def test_an_agentic_sweep_runs_concurrently_when_its_tasks_share_their_settings():
    from lasagna.knowledge_evaluation_sdk.experiment import _agentic_settings_can_leak
    from lasagna.knowledge_evaluation_sdk.runner import BenchmarkTask

    def task(run, profile="standard", **overrides):
        return BenchmarkTask(
            benchmark_name="b",
            config_name="a",
            config_overrides=overrides,
            run_index=run,
            profile=profile,
        )

    one_arm = [task(r, use_agentic_rag=True, save_trajectories="full") for r in range(3)]
    assert not _agentic_settings_can_leak(one_arm)
    two_arms = one_arm + [task(0, use_agentic_rag=True, hybrid_alpha=0.3)]
    assert _agentic_settings_can_leak(two_arms)
    assert not _agentic_settings_can_leak(
        [task(0, profile="speed", hybrid_alpha=a) for a in (0.1, 0.2)]
    )


# -- what a response says about the model ---------------------------------------


def test_the_model_id_and_fingerprint_are_read_from_each_response_shape():
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    from lasagna.utils.token_usage import extract_identity, usage_callback_handler

    assert extract_identity(SimpleNamespace(model="gpt-x-2026", system_fingerprint="fp1")) == (
        "gpt-x-2026",
        "fp1",
    )
    message = AIMessage(
        content="hi",
        response_metadata={"model_name": "m-2026", "system_fingerprint": "fp2"},
        usage_metadata={"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
    )
    assert extract_identity(message) == ("m-2026", "fp2")
    result = LLMResult(generations=[[ChatGeneration(message=message)]], llm_output={})
    meter = UsageMeter()
    with meter, meter.scope(SYSTEM), llm_stage("hyde"):
        usage_callback_handler().on_llm_end(result, run_id="r")
    assert meter.models(SYSTEM) == [
        {"model": "m-2026", "system_fingerprint": "fp2", "responses": 1}
    ]
    assert meter.stages() == {"hyde": {"input_tokens": 3.0, "output_tokens": 1.0, "llm_calls": 1.0}}
