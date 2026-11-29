"""Contextual retrieval and RAPTOR send their LLM calls in parallel, under the model's in-flight cap.

A text set of 15,000 chunks enriched one call at a time takes hours whatever
the endpoint allows. Each document's chunks (and each RAPTOR level's cluster
summaries) now go out together on a pool no larger than the enrichment
model's calls-in-flight cap, and come back in their own order.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest


class SleepyLLM:
    """Answers after 50 ms and records how many calls were in flight at once."""

    model_name = "stub-sleepy"
    temperature = 0.0
    max_tokens = 64

    def __init__(self):
        self._lock = threading.Lock()
        self.inflight = 0
        self.peak = 0
        self.calls = 0

    def invoke(self, prompt):
        with self._lock:
            self.inflight += 1
            self.calls += 1
            self.peak = max(self.peak, self.inflight)
        time.sleep(0.05)
        with self._lock:
            self.inflight -= 1
        marker = prompt.rsplit("CHUNK-", 1)[1].split()[0] if "CHUNK-" in prompt else "summary"
        return SimpleNamespace(content=f"context of {marker}")


@pytest.fixture
def capped(monkeypatch):
    monkeypatch.setenv("RAG_EVAL_LLM_LIMITS", json.dumps({"stub-sleepy": {"max_inflight": 8}}))
    monkeypatch.delenv("RAG_EVAL_LLM_SHARE", raising=False)
    monkeypatch.delenv("RAG_ENRICHMENT_CONCURRENCY", raising=False)


def test_forty_chunks_under_a_cap_of_eight_take_five_rounds_in_order(capped):
    from lasagna.processing.enrichment import IngestEnrichment

    llm = SleepyLLM()
    config = SimpleNamespace(contextual_max_document_chars=50_000, enrichment_cache_dir=None)
    enrichment = IngestEnrichment(config, llm=llm, strict=True)
    chunks = [f"CHUNK-{i:02d} says something about rivers." for i in range(40)]
    start = time.monotonic()
    out = enrichment.contextualize("d1", " ".join(chunks), chunks)
    took = time.monotonic() - start
    assert took < 1.0, took  # 40 x 50 ms one at a time would be 2 s
    assert llm.peak == 8 and llm.calls == 40
    assert [context for _, context in out] == [f"context of {i:02d}" for i in range(40)]
    assert [text.split("\n\n", 1)[1] for text, _ in out] == chunks
    assert enrichment.summary()["contextual_llm_calls"] == 40


def test_a_chunk_asked_for_twice_at_once_is_written_once(capped):
    from lasagna.processing.enrichment import IngestEnrichment

    llm = SleepyLLM()
    enrichment = IngestEnrichment(
        SimpleNamespace(contextual_max_document_chars=50_000), llm=llm, strict=True
    )
    chunks = ["CHUNK-07 the same passage."] * 6
    out = enrichment.contextualize("d1", "doc", chunks)
    assert llm.calls == 1 and {c for _, c in out} == {"context of 07"}


def test_raptor_writes_a_levels_summaries_in_parallel(capped):
    from lasagna.retrieval.raptor import RaptorTreeBuilder

    class Embedder:
        def encode_documents_batch(self, texts, show_progress=False):
            return [self.encode_document(t) for t in texts]

        def encode_document(self, text, use_cache=False):
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            v = rng.normal(size=8)
            return v / np.linalg.norm(v)

    llm = SleepyLLM()
    builder = RaptorTreeBuilder(
        embedding_manager=Embedder(),
        llm_provider=llm,
        max_cluster_size=3,
        max_levels=1,
        strict=True,
        concurrency=8,
    )
    tree = builder.build(texts=[f"passage {i} about rivers and valleys" for i in range(40)])
    summaries = [n for n in tree.all_nodes() if n.level == 1]
    assert len(summaries) == llm.calls > 8
    assert 1 < llm.peak <= 8
