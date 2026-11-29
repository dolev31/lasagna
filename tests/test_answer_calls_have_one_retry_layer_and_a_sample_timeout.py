"""An answer call is retried by one layer, and a sample's time limit is a setting.

* The answer model's client retries a failed request itself (OpenAI-compatible
  models, through the gated transport). The harness's limiter retried the same
  call again on top, so one failing answer could make (1 + 5) x (1 + 5) HTTP
  attempts. Now the limiter retries only a client that does not retry itself.
* The speculative arm is never re-run as a whole: its draft and verification
  calls are each retried by the client, and drafts already written are kept.
* ``RAG_EVAL_SAMPLE_TIMEOUT_S`` (300 s by default) bounds a sample's search,
  where an agentic loop makes all its calls, and each answer step; it was a
  fixed 300 s and a fixed 120 s over the speculative arm's sequential calls.
"""

from __future__ import annotations

import asyncio

import pytest

from tests._recording_stubs import corpus, generation_rows, harness_fixture, sample


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.delenv("RAG_EVAL_SAMPLE_TIMEOUT_S", raising=False)
    yield from harness_fixture(monkeypatch)


def test_a_client_that_retries_itself_is_not_retried_again(harness):
    harness.generator.fail_first = 1
    harness.generator.max_retries = 5  # an OpenAI-compatible client: it retries itself
    result = harness.run(corpus(12, 1), [sample(0)])
    assert len(harness.generator.prompts) == 1  # one attempt from the harness
    assert result.system["answer_retries_by"] == "client"
    (row,) = generation_rows(result)
    assert row["answer_failed_pipeline"] == 1.0


def test_a_client_without_retries_is_retried_by_the_limiter(harness):
    harness.generator.fail_first = 1
    result = harness.run(corpus(12, 1), [sample(0)])
    assert result.error is None, result.error
    assert result.system["answer_retries_by"] == "limiter"
    assert len(harness.generator.prompts) == 2  # the failure and its retry


def test_the_speculative_arm_is_never_rerun_as_a_whole(harness, monkeypatch):
    from lasagna.agentic import speculative_rag
    from tests._recording_stubs import RateLimited

    runs = []

    class _Spec:
        @classmethod
        def from_config(cls, config, llm):
            return cls()

        async def run(self, query, contexts):
            runs.append(query)
            raise RateLimited()  # retryable, yet the run is not repeated

    monkeypatch.setattr(speculative_rag, "SpeculativeRAG", _Spec)
    harness.run(
        corpus(12, 1),
        [sample(0)],
        overrides={"enable_speculative_rag": True, "use_agentic_rag": False},
    )
    assert len(runs) == 1


def test_the_sample_timeout_is_a_setting(harness, monkeypatch):
    from lasagna.knowledge_evaluation_sdk.experiment import sample_timeout_s

    assert sample_timeout_s() == 300.0
    monkeypatch.setenv("RAG_EVAL_SAMPLE_TIMEOUT_S", "900")
    assert sample_timeout_s() == 900.0
    monkeypatch.setenv("RAG_EVAL_SAMPLE_TIMEOUT_S", "0")
    with pytest.raises(ValueError):
        sample_timeout_s()

    # A slow answer is cut at the setting, recorded as a failed answer.
    monkeypatch.setenv("RAG_EVAL_SAMPLE_TIMEOUT_S", "0.05")
    slow = harness.generator

    async def _slow(prompt, **kw):
        await asyncio.sleep(0.5)
        return slow._reply(prompt)

    monkeypatch.setattr(slow, "ainvoke", _slow)
    slow.max_retries = 2
    result = harness.run(corpus(12, 1), [sample(0)])
    (row,) = generation_rows(result)
    assert (
        row["answer_failed_pipeline"] == 1.0
        and "TimeoutError" in row["_generation_errors"]["pipeline"]
    )
    assert result.system["sample_timeout_s"] == 0.05
