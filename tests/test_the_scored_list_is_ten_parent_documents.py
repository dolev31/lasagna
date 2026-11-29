"""The retrieval track scores exactly k parent documents, taken before compression or a gate.

A top-10 chunk request collapsed to 4-7 documents after de-duplication when a
document split into several chunks, and NDCG@10 was computed over the short
list. The over-fetch made that rarer; it did not make it impossible, and a
chunker that yields many chunks per document still left lists short. The
harness now asks again at twice the depth until it has k documents or the
retriever runs out, and records how far it had to go.
"""

from __future__ import annotations

import pytest

from lasagna.knowledge_evaluation_sdk import experiment as exp
from lasagna.knowledge_evaluation_sdk.runner import MissingGoldError
from tests._recording_stubs import corpus, harness_fixture, retrieval_rows, sample


@pytest.fixture
def harness(monkeypatch):
    yield from harness_fixture(monkeypatch)


def test_a_chunker_with_many_chunks_per_document_still_scores_ten_documents(harness):
    # 8 chunks a document: 40 chunks (k=10 times the over-fetch of 4) hold 5.
    docs = corpus(30, 8)
    result = harness.run(docs, [sample(0, gold=("d3",))], tracks=("retrieval",))
    assert result.error is None, result.error
    (row,) = retrieval_rows(result)
    assert row["scored_list_len"] == 10
    assert len(row["_retrieved_ids"]) == len(set(row["_retrieved_ids"])) == 10
    assert row["_retrieved_ids"] == [f"d{i}" for i in range(10)]
    # One round at 40 chunks (5 documents), one at 80 (10).
    assert [c["top_k"] for c in harness.pipeline.calls] == [40, 80]
    assert row["scored_list_rounds"] == 2 and row["scored_list_depth"] == 80
    assert row["_scored_list_rounds"][0]["documents"] == 5
    # The tenth document's first chunk was the 73rd candidate.
    assert row["candidates_needed"] == 73
    assert row["scored_list_exhausted"] == 0.0
    assert row["_trace"]["distinct_parent_docs"] == 10
    assert "short_lists" not in result.metrics


def test_one_chunk_a_document_needs_one_round(harness):
    result = harness.run(corpus(30, 1), [sample(0)], tracks=("retrieval",))
    (row,) = retrieval_rows(result)
    assert row["scored_list_len"] == 10 and row["scored_list_rounds"] == 1
    assert row["candidates_needed"] == 10


def test_a_corpus_with_fewer_documents_stops_when_it_runs_out(harness):
    result = harness.run(corpus(6, 8), [sample(0)], tracks=("retrieval",))
    (row,) = retrieval_rows(result)
    assert row["scored_list_len"] == 6
    assert row["scored_list_exhausted"] == 1.0
    assert [c["top_k"] for c in harness.pipeline.calls] == [40, 80]
    assert result.metrics["short_lists"] == 1.0


def test_the_depth_stops_at_its_ceiling(harness, monkeypatch):
    monkeypatch.setenv("RAG_EVAL_SCORED_LIST_MAX_DEPTH", "60")
    result = harness.run(corpus(30, 8), [sample(0)], tracks=("retrieval",))
    (row,) = retrieval_rows(result)
    assert [c["top_k"] for c in harness.pipeline.calls] == [40, 60]
    # 60 chunks of 8 reach the first chunk of an eighth document, not a tenth.
    assert row["scored_list_len"] == 8 and row["scored_list_exhausted"] == 0.0


def test_the_list_is_scored_before_compression_and_before_a_gate(harness):
    result = harness.run(
        corpus(12, 1),
        [sample(0)],
        overrides={"enable_context_compression": True, "enable_crag": True},
        tracks=("retrieval",),
    )
    assert result.error is None, result.error
    (call,) = harness.pipeline.calls
    assert call["config"]["enable_context_compression"] is False
    assert call["config"]["enable_crag"] is False
    assert call["config"]["similarity_threshold"] == 0.0
    assert call["config"]["use_agentic_rag"] is False
    assert retrieval_rows(result)[0]["_trace"]["llm_calls.gate"] == 0


def test_a_query_whose_gold_is_not_in_the_corpus_stops_the_run(harness):
    with pytest.raises(MissingGoldError, match="RAG_EVAL_ALLOW_MISSING_GOLD"):
        harness.run(corpus(12, 1), [sample(0, gold=("d0", "not_in_corpus"))], tracks=("retrieval",))
    assert harness.pipeline.calls == []  # stopped before any query


def test_missing_gold_can_be_allowed_explicitly(harness, monkeypatch):
    monkeypatch.setenv("RAG_EVAL_ALLOW_MISSING_GOLD", "true")
    result = harness.run(
        corpus(12, 1), [sample(0, gold=("d0", "not_in_corpus"))], tracks=("retrieval",)
    )
    assert result.error is None
    assert retrieval_rows(result)[0]["_expected_docs"] == ["d0"]


def test_the_runner_lets_missing_gold_stop_the_whole_run(monkeypatch):
    """Not one task's error: every arm on that corpus would score the same unreachable documents."""
    import asyncio
    from types import SimpleNamespace

    from lasagna.knowledge_evaluation_sdk import runner as runner_mod
    from lasagna.knowledge_evaluation_sdk.runner import BenchmarkRunner, BenchmarkTask

    monkeypatch.setattr(
        runner_mod.benchmark_registry,
        "get",
        lambda name: SimpleNamespace(load=lambda **k: [sample(0)], hf_revision="r"),
    )

    async def _eval(task, samples):
        raise MissingGoldError("gold missing")

    task = BenchmarkTask(benchmark_name="smoke", config_name="a", config_overrides={}, run_index=0)
    with pytest.raises(MissingGoldError):
        asyncio.run(BenchmarkRunner(max_concurrency=1).run_tasks([task], _eval))


def test_the_scored_list_rule_is_one_helper():
    """Parents in the order their first chunk ranks; chunk_rank is that chunk's position."""
    from types import SimpleNamespace

    from lasagna.knowledge_evaluation_sdk import recording

    def r(doc):
        return SimpleNamespace(chunk=SimpleNamespace(document_id=doc), score=0.5)

    parents = recording.parent_documents([r("a"), r("a"), r("b"), r("a"), r("c")])
    assert [(p["doc_id"], p["rank"], p["chunk_rank"]) for p in parents] == [
        ("a", 1, 1),
        ("b", 2, 3),
        ("c", 3, 5),
    ]
    assert exp._fix_scored_list.__doc__
