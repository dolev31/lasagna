"""`multihop_rag` loads: the config the questions are in, and a split that exists.

Two faults of one kind (#130). The catalogue asked the Hub for
`yixuantt/MultiHopRAG` without a config, and that repository has two
(`MultiHopRAG` and `corpus`), so `datasets` refused every load with "Config name
is missing". The adapter then offered `["train", "test"]` and started a run that
named no split on `test`, which the repository does not have.

CI runs offline (`--disable-socket`) and never loads a Hub benchmark, so these
tests check what the loader is asked for, not what comes back from the Hub. The
Hub's own answers they pin were read on 2026-12-10 and are quoted in each test.
"""

from __future__ import annotations

import pytest

from lasagna.knowledge_evaluation_sdk import datasets as ds
from lasagna.knowledge_evaluation_sdk.benchmarks.adapters.multihop_rag import (
    MultiHopRAGAdapter,
)

_MULTIHOP_RAG_REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"  # pragma: allowlist secret


def _multihop_rows():
    import datasets

    return datasets.Dataset.from_list(
        [
            {
                "query": "Which company did the founder of X leave?",
                "answer": "Y",
                "question_type": "inference_query",
                "evidence_list": [{"title": "a", "fact": "f"}, {"title": "b", "fact": "g"}],
            },
            {
                "query": "Who is older, A or B?",
                "answer": "A",
                "question_type": "comparison_query",
                "evidence_list": [{"title": "c", "fact": "h"}],
            },
        ]
    )


def test_multihop_rag_asks_for_its_question_config_at_a_pinned_revision(monkeypatch, tmp_path):
    calls = []
    rows = _multihop_rows()

    def _load(repo, split=None, **kwargs):
        calls.append((repo, split, dict(kwargs)))
        return rows

    monkeypatch.setattr("datasets.load_dataset", _load)

    samples = ds.load_benchmark("multihop_rag", split="train", cache_dir=str(tmp_path))

    assert calls == [
        (
            "yixuantt/MultiHopRAG",
            "train",
            {"name": "MultiHopRAG", "revision": _MULTIHOP_RAG_REVISION},
        )
    ]
    assert samples == [
        {
            "question": "Which company did the founder of X leave?",
            "ground_truth": "Y",
            "hops": 2,
            "evidence_count": 2,
        },
        {"question": "Who is older, A or B?", "ground_truth": "A", "hops": 2, "evidence_count": 1},
    ]


def test_the_multihop_rag_adapter_offers_only_the_split_the_dataset_has():
    adapter = MultiHopRAGAdapter()

    # `get_dataset_split_names("yixuantt/MultiHopRAG", "MultiHopRAG")` is
    # `['train']`; the adapter offered `["train", "test"]`.
    assert adapter.available_splits() == ["train"]
    assert adapter.default_split() == "train"


def test_a_multihop_rag_run_that_names_no_split_asks_for_train(monkeypatch):
    asked = []

    def _load_legacy(**kwargs):
        asked.append(kwargs["split"])
        return []

    monkeypatch.setattr("lasagna.knowledge_evaluation_sdk.datasets.load_benchmark", _load_legacy)

    MultiHopRAGAdapter().load()

    assert asked == ["train"]


def test_an_explicit_multihop_rag_split_is_still_honoured(monkeypatch):
    asked = []

    def _load_legacy(**kwargs):
        asked.append(kwargs["split"])
        return []

    monkeypatch.setattr("lasagna.knowledge_evaluation_sdk.datasets.load_benchmark", _load_legacy)

    MultiHopRAGAdapter().load(split="validation")

    assert asked == ["validation"]


@pytest.mark.parametrize("benchmark", ["multihop_rag"])
def test_a_pinned_benchmark_resolves_the_pin_the_catalogue_records(benchmark):
    assert ds.resolve_dataset_revision(benchmark) == _MULTIHOP_RAG_REVISION
