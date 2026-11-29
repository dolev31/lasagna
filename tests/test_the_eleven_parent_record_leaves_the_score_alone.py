"""The eleven-parent record keeps k+1 parents beside the scored list and scores as before.

BEIR's ArguAna scoring sets a query's own document aside and takes the next
parent, so a reader needs 11 distinct parents. The record is opt-in
(`record_extra_parent`) and never changes the scored list.
"""

from __future__ import annotations

import pytest

from tests._recording_stubs import corpus, harness_fixture, retrieval_rows, sample

RECORD = {"record_extra_parent": True}


@pytest.fixture
def harness(monkeypatch):
    yield from harness_fixture(monkeypatch)


def _run(harness, docs, samples, overrides=None):
    result = harness.run(docs, samples, overrides=overrides, tracks=("retrieval",))
    assert result.error is None, result.error
    return result, retrieval_rows(result)


def test_the_record_is_off_unless_asked_for(harness):
    _, (row,) = _run(harness, corpus(30, 1), [sample(0)])
    assert "_retrieved_ids_extra" not in row and "_self_document_id" not in row


def test_a_self_document_at_rank_one_is_found_in_eleven_parents(harness):
    _, (row,) = _run(
        harness, corpus(30, 1), [sample(0, gold=("d3",), self_document_id="d0")], RECORD
    )
    assert row["_retrieved_ids_extra"] == [f"d{i}" for i in range(11)]
    assert row["_self_document_id"] == "d0" and row["_self_document_rank"] == 1
    # Setting it aside leaves ten parents to score.
    beir = [d for d in row["_retrieved_ids_extra"] if d != row["_self_document_id"]]
    assert beir == [f"d{i}" for i in range(1, 11)]
    assert row["_extra_rounds"] == []


def test_the_score_equals_the_score_without_the_record(harness):
    docs = corpus(30, 8)
    samples = [sample(0, gold=("d3",), self_document_id="d0")]
    _, (plain,) = _run(harness, docs, samples)
    plain_calls = [c["top_k"] for c in harness.pipeline.calls]
    _, (rec,) = _run(harness, docs, samples, RECORD)
    for key in (
        "ndcg@10",
        "recall@10",
        "mrr@10",
        "scored_list_len",
        "scored_list_depth",
        "scored_list_rounds",
        "candidates_needed",
        "_retrieved_ids",
    ):
        assert rec[key] == plain[key], key
    assert plain_calls == [40, 80]
    # The record needed a third round, 160 chunks, kept apart from the scored ones.
    assert [c["top_k"] for c in harness.pipeline.calls] == [40, 80, 160]
    assert [r["depth"] for r in rec["_extra_rounds"]] == [160]
    assert rec["_retrieved_ids"] == rec["_retrieved_ids_extra"][:10]
    assert len(rec["_retrieved_ids_extra"]) == 11


def test_a_corpus_with_ten_parents_records_ten(harness):
    _, (row,) = _run(harness, corpus(10, 1), [sample(0, self_document_id="d9")], RECORD)
    assert len(row["_retrieved_ids_extra"]) == 10
    assert row["_self_document_rank"] == 10


def test_a_self_document_outside_the_record_has_no_rank(harness):
    _, (row,) = _run(harness, corpus(30, 1), [sample(0, self_document_id="zz")], RECORD)
    assert row["_self_document_rank"] is None
    _, (row,) = _run(harness, corpus(30, 1), [sample(0)], RECORD)
    assert row["_self_document_id"] is None
