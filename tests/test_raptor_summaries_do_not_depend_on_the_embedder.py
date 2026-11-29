"""RAPTOR clusters with one fixed model, so every embedder level indexes the same summaries.

RAPTOR clustered each document's chunks with the retrieval embedder unless
``semantic_chunking_embedding_model`` was set, and a sweep set that only for
semantic chunking: each embedder level wrote its own summaries (paying for
them each time), and the enrichment level was confounded with the embedder.
``raptor_cluster_embedding_model`` fixes the clustering model.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np

from lasagna.processing.chunker import semantic
from lasagna.processing.chunker.semantic import raptor_cluster_embedding_manager
from lasagna.processing.enrichment import IngestEnrichment

CHUNKS = [
    "The Seine flows through Paris.",
    "Paris is the capital of France.",
    "The Rhine flows past Basel.",
    "Basel lies where three countries meet.",
    "Warsaw lies on the Vistula.",
    "The Vistula flows into the Baltic Sea.",
    "Marie Curie worked in Paris.",
    "Einstein was born in Ulm on the Danube.",
]


class Embedder:
    """Embeds by a fixed random projection of a bag of words, seeded per model."""

    def __init__(self, name, seed):
        self.model_name = name
        self._rng = np.random.default_rng(seed)
        self._table = {}

    def _vec(self, text):
        v = np.zeros(16)
        for w in text.lower().split():
            if w not in self._table:
                self._table[w] = self._rng.normal(size=16)
            v += self._table[w]
        return v / (np.linalg.norm(v) or 1)

    def encode_documents_batch(self, texts, show_progress=False):
        return [self._vec(t) for t in texts]

    def encode_document(self, text, **kw):
        return self._vec(text)

    def encode_query(self, text):
        return self._vec(text)


class Summarizer:
    """A stub LLM: the summary is a digest of the prompt, so other clusters write other text."""

    model_name = "stub-summarizer"
    temperature = 0.0

    def invoke(self, prompt):
        text = str(prompt)
        return SimpleNamespace(content="Summary " + hashlib.sha256(text.encode()).hexdigest()[:16])


def _config(**extra):
    return SimpleNamespace(
        raptor_model=None,
        raptor_max_cluster_size=3,
        raptor_max_levels=3,
        enrichment_cache_dir=None,
        enable_raptor=True,
        enable_contextual_retrieval=False,
        semantic_chunking_embedding_model=None,
        raptor_cluster_embedding_model=None,
        **extra,
    )


def _summaries(config, retrieval_embedder):
    enrichment = IngestEnrichment(config, raptor_llm=Summarizer(), strict=True)
    cluster = raptor_cluster_embedding_manager(config, retrieval_embedder)
    nodes = enrichment.raptor_nodes("doc", CHUNKS, cluster)
    return [(n.level, n.text) for n in nodes]


def test_two_embedder_levels_index_byte_identical_summaries(monkeypatch):
    fixed = Embedder("fixed-cluster-model", seed=7)
    monkeypatch.setattr(
        "lasagna.infrastructure.embedding.manager.shared_embedding_manager",
        lambda config: fixed,
    )
    bge, e5 = Embedder("bge-like", seed=1), Embedder("e5-like", seed=2)

    # Clustered with each retrieval embedder, the trees differ.
    assert _summaries(_config(), bge) != _summaries(_config(), e5)

    # Clustered with one fixed model, they are the same bytes.
    config = _config()
    config.raptor_cluster_embedding_model = "fixed-cluster-model"
    a, b = _summaries(config, bge), _summaries(config, e5)
    assert a and [t.encode() for _, t in a] == [t.encode() for _, t in b]


def test_the_cluster_model_falls_back_to_the_chunking_model_then_the_embedder(monkeypatch):
    made = []
    monkeypatch.setattr(
        "lasagna.infrastructure.embedding.manager.shared_embedding_manager",
        lambda config: made.append(config.embedding_model)
        or SimpleNamespace(model_name=config.embedding_model),
    )
    retrieval = SimpleNamespace(model_name="retrieval")
    config = _config()
    assert raptor_cluster_embedding_manager(config, retrieval) is retrieval
    config.semantic_chunking_embedding_model = "chunking-model"
    raptor_cluster_embedding_manager(config, retrieval)
    config.raptor_cluster_embedding_model = "cluster-model"
    raptor_cluster_embedding_manager(config, retrieval)
    assert made == ["chunking-model", "cluster-model"]
    assert semantic.chunking_embedding_manager(config, retrieval).model_name == "chunking-model"
