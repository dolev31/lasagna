"""Mode-suffixed RAGAS metrics resolve in aggregate and per-sample extraction.

RAGAS returns any ``ModeMetric`` under ``name(mode=...)`` (for example,
``factual_correctness(mode=f1)`` and ``noise_sensitivity(mode=relevant)``).
"""

from __future__ import annotations

import json
import re

import httpx
import openai
import pytest

from lasagna.knowledge_evaluation_sdk.ragas_evaluator import (
    METRIC_MAP,
    RAGASEvaluator,
    _extract_score,
    _find_ragas_key,
    _import_ragas,
)

pytest.importorskip("ragas")


def _ragas_result_key(metric: object) -> str:
    """Derive the exact key ``ragas.evaluate`` stores for ``metric``."""
    from ragas.metrics.base import ModeMetric

    if isinstance(metric, ModeMetric):
        return f"{metric.name}(mode={metric.mode})"
    return metric.name


@pytest.mark.parametrize("metric_name,class_name", list(METRIC_MAP.items()))
def test_every_metric(metric_name: str, class_name: str):
    """Every metric in METRIC_MAP is extracted under the key RAGAS itself gives it."""
    classes = _import_ragas()
    metric = classes[class_name]()
    ragas_key = _ragas_result_key(metric)
    assert _extract_score({ragas_key: [0.85]}, metric_name) == pytest.approx(0.85)


@pytest.mark.parametrize(
    "metric_name,class_name,mode",
    [
        ("factual_correctness", "FactualCorrectness", "precision"),
        ("factual_correctness", "FactualCorrectness", "recall"),
        ("noise_sensitivity", "NoiseSensitivity", "irrelevant"),
    ],
)
def test_overridden_mode_metrics_resolve(metric_name: str, class_name: str, mode: str):
    """Every metric in METRIC_MAP is extracted under the key RAGAS itself gives it, regardless of mode."""
    classes = _import_ragas()
    metric = classes[class_name](mode=mode)
    ragas_key = _ragas_result_key(metric)
    assert _extract_score({ragas_key: [0.42]}, metric_name) == pytest.approx(0.42)


def _mock_judge_response(request: httpx.Request) -> httpx.Response:
    """Reply to RAGAS FactualCorrectness (claim decomposition + NLI) requests."""
    body = json.loads(request.content)
    prompt = "\n".join(str(m.get("content", "")) for m in body.get("messages", []))

    if "Decompose" in prompt:
        match = re.findall(r"response:\s*(.+)", prompt)
        text = match[-1].strip() if match else "claim"
        payload = {"claims": [text]}
    else:
        verdict = 1 if "Warsaw" in prompt else 0
        payload = {
            "statements": [
                {
                    "statement": "claim",
                    "reason": "matches" if verdict else "contradicts",
                    "verdict": verdict,
                }
            ]
        }

    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "gpt-4o-mini"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(payload)},
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
        },
    )


def test_factual_correctness_with_real_ragas(monkeypatch):
    """Run real ``ragas.evaluate`` over ``httpx.MockTransport`` and check aggregate + per-sample."""
    from ragas.llms import llm_factory

    monkeypatch.setenv("LASAGNA_LLM_CACHE", "off")
    client = openai.OpenAI(
        api_key="sk-mock",  # pragma: allowlist secret
        base_url="http://judge.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(_mock_judge_response)),
    )
    judge = llm_factory("gpt-4o-mini", client=client)

    result = RAGASEvaluator(llm=judge).evaluate_detailed(
        questions=["Where was Marie Curie born?", "Who wrote Hamlet?"],
        answers=["Marie Curie was born in Warsaw.", "Charles Dickens wrote Hamlet."],
        contexts=[["Marie Curie was born in Warsaw."], ["Hamlet was written by Shakespeare."]],
        ground_truths=["Marie Curie was born in Warsaw.", "William Shakespeare wrote Hamlet."],
        metrics=["factual_correctness"],
    )

    assert result.failed_metrics == []
    assert result.aggregate["factual_correctness"] == pytest.approx(0.5)
    assert len(result.per_sample) == 2
    assert result.per_sample[0]["factual_correctness"] == pytest.approx(1.0)
    assert result.per_sample[1]["factual_correctness"] == pytest.approx(0.0)


def test_dataframe_columns():
    """Extract the metric in dataframe columns."""
    columns = [
        "user_input",
        "response",
        "factual_correctness(mode=f1)",
        "noise_sensitivity(mode=relevant)",
        "faithfulness",
    ]
    assert _find_ragas_key("factual_correctness", columns) == "factual_correctness(mode=f1)"
    assert _find_ragas_key("noise_sensitivity", columns) == "noise_sensitivity(mode=relevant)"
    assert _find_ragas_key("faithfulness", columns) == "faithfulness"
