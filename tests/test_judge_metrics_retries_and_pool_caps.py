"""The judge pass scores the metrics an arm names, judges a lost score again, and pools stay under the caps.

* ``judge_metrics`` (harness key, or ``RAG_EVAL_JUDGE_METRICS``) selects the
  RAGAS metrics; with neither, the harness set is scored as before.
* ``judge_retries`` (harness key, or ``RAG_EVAL_JUDGE_RETRIES``; default 0):
  an answer whose score came back missing is judged again, a new call, up to
  that many more times. A score still missing is flagged on the row.
* Pools that send LLM calls in parallel are created no larger than the
  model's calls-in-flight cap (``clamp_to_inflight``).
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from tests._recording_stubs import corpus, exp_ragas, generation_rows, harness_fixture, sample


@pytest.fixture
def harness(monkeypatch):
    yield from harness_fixture(monkeypatch)


class Judge:
    """Records the metrics asked for; the first ``lose`` judgements of each answer come back empty."""

    calls = []
    lose = 0

    def __init__(self, llm=None):
        self.llm = llm

    def evaluate_detailed(
        self, questions, answers, contexts, ground_truths=None, metrics=None, **kw
    ):
        Judge.calls.append({"metrics": list(metrics or []), "answers": list(answers)})
        rows = []
        for a in answers:
            seen = sum(a in c["answers"] for c in Judge.calls)
            score = float("nan") if seen <= Judge.lose else 1.0  # RAGAS reports a lost score as NaN
            rows.append({m: score for m in (metrics or ["faithfulness"])})
        return exp_ragas.DetailedEvalResult(aggregate={"faithfulness": 1.0}, per_sample=rows)


@pytest.fixture
def judge(monkeypatch):
    Judge.calls, Judge.lose = [], 0
    monkeypatch.setattr(exp_ragas, "RAGASEvaluator", Judge)
    monkeypatch.delenv("RAG_EVAL_JUDGE_METRICS", raising=False)
    monkeypatch.delenv("RAG_EVAL_JUDGE_RETRIES", raising=False)
    return Judge


def test_the_judge_scores_only_the_metrics_an_arm_names(harness, judge):
    harness.generator.common = "tardigrade"
    result = harness.run(corpus(12, 1), [sample(0)], overrides={"judge_metrics": ["faithfulness"]})
    assert result.error is None, result.error
    assert [c["metrics"] for c in judge.calls] == [["faithfulness"]]
    assert result.system["judge_metrics"] == ["faithfulness"]
    (row,) = generation_rows(result)
    assert row["faithfulness_pipeline"] == 1.0
    assert not any(k.startswith(("context_precision", "context_recall")) for k in row)
    assert result.system["resolved_config"]["generation"]["config"]["harness"]["judge_metrics"] == [
        "faithfulness"
    ]


def test_without_the_key_the_harness_set_is_scored_as_before(harness, judge):
    from lasagna.knowledge_evaluation_sdk.ragas_evaluator import HARNESS_METRICS

    harness.run(corpus(12, 1), [sample(0)])
    assert judge.calls[0]["metrics"] == list(HARNESS_METRICS)


def test_a_lost_score_is_judged_again_and_recovered(harness, judge):
    judge.lose = 1  # the first judgement of each answer comes back empty
    harness.generator.common = "tardigrade"
    result = harness.run(
        corpus(12, 1),
        [sample(0), sample(1)],
        overrides={"judge_metrics": "faithfulness", "judge_retries": 2},
    )
    assert result.error is None, result.error
    for row in generation_rows(result):
        assert row["faithfulness_pipeline"] == 1.0 and row["judge_rejudged_pipeline"] == 1.0
        assert "judge_score_missing_pipeline" not in row
    # One pass over both answers, then each lost one re-judged alone (a refusal is its own).
    assert [len(c["answers"]) for c in judge.calls] == [2, 1, 1]  # re-judged one at a time
    assert result.metrics["judge_answers_rejudged_pipeline"] == 2.0


def test_a_score_still_missing_after_the_retries_is_flagged(harness, judge, monkeypatch):
    judge.lose = 5
    monkeypatch.setenv("RAG_EVAL_JUDGE_RETRIES", "2")
    harness.generator.common = "tardigrade"
    result = harness.run(corpus(12, 1), [sample(0)], overrides={"judge_metrics": ["faithfulness"]})
    (row,) = generation_rows(result)
    assert math.isnan(row.get("faithfulness_pipeline", math.nan))
    assert row["judge_score_missing_pipeline"] == 1.0 and row["judge_rejudged_pipeline"] == 2.0
    assert len(judge.calls) == 3  # the pass and two retries


def test_judge_retries_must_be_a_whole_number(harness, judge):
    with pytest.raises(ValueError, match="judge_retries"):
        harness.run(corpus(12, 1), [sample(0)], overrides={"judge_retries": "many"})


def test_pools_are_clamped_to_the_calls_in_flight_cap(monkeypatch):
    from lasagna.core.rate_limiter import clamp_to_inflight

    monkeypatch.delenv("RAG_EVAL_LLM_MAX_INFLIGHT", raising=False)
    monkeypatch.delenv("RAG_EVAL_LLM_SHARE", raising=False)
    monkeypatch.setenv("RAG_EVAL_LLM_LIMITS", json.dumps({"azure/m": {"max_inflight": 2}}))
    assert clamp_to_inflight(4, "azure/m") == 2
    assert clamp_to_inflight(4, SimpleNamespace(model_name="azure/m")) == 2
    assert clamp_to_inflight(4, "other") == 4  # no cap for that model
    monkeypatch.setenv("RAG_EVAL_LLM_MAX_INFLIGHT", "3")
    assert clamp_to_inflight(8, "other") == 3 and clamp_to_inflight(1, "other") == 1


def test_a_retry_adds_the_retry_extra_body_so_it_is_a_new_call(monkeypatch):
    """A response cache (a LiteLLM proxy) returns the lost reply again unless the retry differs."""
    from lasagna.knowledge_evaluation_sdk.ragas_evaluator import judge_extra_body, rejudging

    monkeypatch.setenv("RAG_EVAL_JUDGE_EXTRA_BODY", '{"a": 1}')
    monkeypatch.setenv("RAG_EVAL_JUDGE_RETRY_EXTRA_BODY", '{"cache": {"no-cache": true}}')
    assert judge_extra_body() == {"a": 1}
    with rejudging():
        assert judge_extra_body() == {"a": 1, "cache": {"no-cache": True}}
    assert judge_extra_body() == {"a": 1}
    monkeypatch.setenv("RAG_EVAL_JUDGE_RETRY_EXTRA_BODY", '{"max_tokens": 9}')
    with (
        rejudging(),
        pytest.raises(ValueError, match="RAG_EVAL_JUDGE_RETRY_EXTRA_BODY may not set"),
    ):
        judge_extra_body()
