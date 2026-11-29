"""Each chunking and enrichment level runs the method it is named for.

Offline: stub embedders and stub LLMs, no model download and no network.

- The four built-in chunkers (fixed, semantic, sentence window, hierarchical)
  make four different chunk sets, and sentence windows are windows of whole
  sentences, not fixed-size pieces under another name.
- With ``semantic_chunking_embedding_model`` set, semantic boundaries do not depend on
  the retrieval embedder.
- Contextual retrieval reaches the LLM through ``invoke`` (a LangChain chat
  model's ``generate`` takes message lists), puts the context in the text the
  dense index and the sparse index see, and fails the ingest under strict
  stages when the LLM fails.
- RAPTOR raises under strict stages and counts the documents left without a
  tree.
- The enrichment cache serves a second configuration that differs only in the
  embedder, and keys by the generator model.
"""

from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import pytest

from lasagna.core.strict import strict
from tests.test_fast_ingest import MockBackend, MockConfig

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_TOPICS = [
    "The river floods the valley every spring and farmers plant rice afterwards",
    "Compilers translate source code into machine instructions in several passes",
    "The orchestra rehearsed the symphony for three weeks before the premiere",
    "Glaciers carve deep valleys as they move slowly downhill over centuries",
    "Interest rates rose sharply and mortgage applications fell during the quarter",
]


def _document(n_sentences: int = 40, offset: int = 0) -> str:
    return " ".join(
        f"{_TOPICS[(i + offset) % len(_TOPICS)]}, as note {i} explains in some detail."
        for i in range(n_sentences)
    )


class StubEmbedder:
    """Deterministic unit vectors from a hash of the text and a seed."""

    def __init__(self, model_name: str = "stub-embedder", seed: int = 0, dim: int = 16):
        self.model_name = model_name
        self.dimension = dim
        self.embedding_dim = dim
        self.is_loaded = True
        self._seed = seed
        self._dim = dim
        self.calls = 0

    def _vector(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(f"{self._seed}:{text}".encode()).hexdigest()
        v = np.random.default_rng(int(digest[:8], 16)).normal(size=self._dim)
        return (v / np.linalg.norm(v)).astype(np.float32)

    def encode_documents_batch(self, texts, show_progress=False, **_):
        self.calls += 1
        return [self._vector(t) for t in texts]

    def encode_document(self, text, **_):
        return self._vector(text)

    def encode_query(self, text, **_):
        return self._vector(text)

    def encode_sparse(self, texts):
        return None

    def similarity(self, a, b):
        return float(np.dot(a, b))


class StubChatModel:
    """Answers like a LangChain chat model: ``invoke`` returns an object with ``content``.

    Its ``generate`` fails as a LangChain chat model's does when handed a
    string instead of lists of messages.
    """

    def __init__(self, model_name: str = "stub-llm", fail: bool = False, reply: str = "CTX"):
        self.model_name = model_name
        self.temperature = 0.0
        self.max_tokens = 256
        self.fail = fail
        self.reply = reply
        self.prompts: List[str] = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("the LLM endpoint is down")
        chunk = prompt.split("<chunk>\n", 1)[-1][:30] if "<chunk>" in prompt else "cluster"
        return SimpleNamespace(content=f"{self.reply} [{self.model_name}] situates: {chunk}")

    def generate(self, messages, **_):
        raise TypeError("generate() takes a list of message lists, not a string")


def _real_config(**overrides):
    from lasagna.core.config import get_rag_config

    base = {
        "enable_hierarchical": False,
        "preserve_headers": False,
        "preserve_tables": False,
        "chunk_overlap": 0,
        "semantic_threshold": 0.0,
        "min_chunk_size": 100,
        "max_chunk_size": 1500,
    }
    return get_rag_config().with_query_overrides({**base, **overrides})


def _chunks(config, embedder=None) -> List[str]:
    from lasagna.processing.chunker.semantic import chunk_document

    out = chunk_document(
        _document(), "d1", "s1", "d1.txt", embedding_manager=embedder, config=config
    )
    return [text for text, _ in out]


@pytest.fixture
def chunking_models(monkeypatch):
    """Named embedders handed out by the process's shared embedding managers."""
    made: Dict[str, StubEmbedder] = {}

    def shared(config=None):
        name = config.embedding_model
        if name not in made:
            made[name] = StubEmbedder(model_name=name, seed=len(made) + 100)
        return made[name]

    monkeypatch.setattr("lasagna.infrastructure.embedding.manager.shared_embedding_manager", shared)
    return made


# ---------------------------------------------------------------------------
# D2: chunking
# ---------------------------------------------------------------------------

D2_LEVELS = {
    "fixed": {"chunking_strategy": "fixed", "chunk_size": 800},
    "semantic": {
        "chunking_strategy": "semantic",
        "semantic_chunking_embedding_model": "stub-chunker",
    },
    "sentence_window": {"chunking_strategy": "sentence_window", "window_size": 3},
    "hierarchical": {
        "chunking_strategy": "hierarchical",
        "enable_hierarchical": True,
        "parent_chunk_size": 2000,
        "child_chunk_size": 400,
    },
}


def test_the_four_chunkers_make_four_different_chunk_sets(chunking_models):
    sets = {}
    with strict():
        for level, overrides in D2_LEVELS.items():
            sets[level] = tuple(_chunks(_real_config(**overrides), StubEmbedder(seed=1)))
    for level, chunks in sets.items():
        assert chunks, f"{level} made no chunks"
    levels = list(sets)
    for i, a in enumerate(levels):
        for b in levels[i + 1 :]:
            assert sets[a] != sets[b], f"{a} and {b} made the same chunks"
    # The fixed level is 800-character pieces.
    assert max(len(c) for c in sets["fixed"]) <= 800
    assert max(len(c) for c in sets["fixed"][:-1]) > 600


def test_sentence_window_is_three_sentence_windows_not_fixed_size(monkeypatch):
    from lasagna.processing.chunker import semantic

    ran = []
    original = semantic.SemanticChunker.chunk_sentence_window

    def spy(self, *a, **k):
        ran.append("chunk_sentence_window")
        return original(self, *a, **k)

    monkeypatch.setattr(semantic.SemanticChunker, "chunk_sentence_window", spy)
    monkeypatch.setattr(
        semantic.SemanticChunker,
        "chunk_fixed",
        lambda *a, **k: pytest.fail("sentence_window ran fixed-size chunking"),
    )
    with strict():
        chunks = _chunks(_real_config(**D2_LEVELS["sentence_window"]))
    assert ran, "chunk_sentence_window did not run"
    sentences = [len(re.findall(r"in some detail\.", c)) for c in chunks]
    # Windows of three sentences that share one (step 2); the last window,
    # which reaches the 40th sentence, holds what is left.
    assert set(sentences[:-1]) == {3} and sentences[-1] == 2, sentences
    assert len(chunks) == 20


def test_a_shadowed_strategy_raises_under_strict_instead_of_running_another():
    config = _real_config(chunking_strategy="sentence_window", preserve_headers=True)
    _chunks(config)  # serving: a warning, and structure-aware chunks
    with strict(), pytest.raises(ValueError, match="sentence_window"):
        _chunks(config)


def test_semantic_chunking_without_an_embedder_raises_under_strict():
    from lasagna.processing.chunker.semantic import SemanticChunker

    with strict(), pytest.raises(RuntimeError, match="embedding model"):
        SemanticChunker(config=_real_config()).chunk_semantic(_document())


def test_semantic_boundaries_do_not_depend_on_the_retrieval_embedder(chunking_models):
    pinned = _real_config(**D2_LEVELS["semantic"])
    with strict():
        a = _chunks(pinned, StubEmbedder("retrieval-a", seed=1))
        b = _chunks(pinned, StubEmbedder("retrieval-b", seed=2))
    assert a == b
    assert len(a) > 3, "the fixture should split into several semantic chunks"
    assert set(chunking_models) == {"stub-chunker"}

    # The control: without the setting, each retrieval embedder places its own.
    free = _real_config(chunking_strategy="semantic")
    with strict():
        assert _chunks(free, StubEmbedder("retrieval-a", seed=1)) != _chunks(
            free, StubEmbedder("retrieval-b", seed=2)
        )


# ---------------------------------------------------------------------------
# D3: contextual retrieval and RAPTOR, through benchmark ingest
# ---------------------------------------------------------------------------


class _RecordingHybrid:
    """Stands in for the hybrid searcher; keeps what BM25 (and SPLADE) would index."""

    def __init__(self):
        self.docs: List[dict] = []

    def index_chunks(self, docs, session_id, build_now=False, collection_name=None):
        self.docs.extend(docs)


def _backend(embedder=None):
    backend = MockBackend()
    embedder = embedder or StubEmbedder()
    backend._embedding_manager = embedder
    backend._collection_manager.embedding_manager = embedder
    backend.hybrid_searcher = _RecordingHybrid()
    return backend


async def _ingest(config, corpus, backend, stats=None):
    from lasagna.knowledge_evaluation_sdk._fast_ingest import fast_ingest_corpus

    return await fast_ingest_corpus(
        corpus=corpus,
        corpus_to_valid={cid: f"v_{cid}" for cid in corpus},
        ready_ids=set(),
        session_id="sess",
        config=config,
        backend=backend,
        stats=stats,
    )


@pytest.fixture
def llms(monkeypatch):
    """The models IngestEnrichment builds, by component."""
    made: Dict[str, StubChatModel] = {}

    def chat_model(component, model, max_tokens):
        made[component] = made.get(component) or StubChatModel(model or "stub-llm")
        return made[component]

    monkeypatch.setattr("lasagna.processing.enrichment._chat_model", chat_model)
    return made


def _contextual_config(**kw):
    return MockConfig(chunk_size=300, enable_contextual_retrieval=True, **kw)


async def test_contextual_context_is_in_the_dense_and_the_sparse_text(llms):
    backend = _backend()
    stats: dict = {}
    corpus = {"a": _document(12), "b": _document(12, offset=2)}
    with strict():
        total, ingested, errors = await _ingest(_contextual_config(), corpus, backend, stats)
    assert not errors and ingested == {"v_a", "v_b"}
    stored = backend._vector_backend.inserted
    assert len(stored) == total > 2
    for row in stored:
        context = row["metadata"]["context"]
        assert context.startswith("CTX [stub-llm]")
        assert row["content"].startswith(context + "\n\n")
    sparse = {d["chunk_id"]: d["content"] for d in backend.hybrid_searcher.docs}
    assert sparse == {row["chunk_id"]: row["content"] for row in stored}
    assert stats["contextual_chunks"] == total
    assert stats["contextual_unenriched_chunks"] == 0
    assert stats["contextual_llm_calls"] == total
    assert stats["documents_chunked"] == 2 and stats["chunks"] == total
    # Enrichment keeps the chunks the chunking level made: after the context,
    # each indexed text is exactly one of that chunker's chunks.
    from lasagna.processing.chunker.semantic import chunk_document

    config = _contextual_config()
    plain = {
        f"v_{cid}": [t for t, _ in chunk_document(text, f"v_{cid}", "s", "f", config=config)]
        for cid, text in corpus.items()
    }
    for row in stored:
        body = row["content"].split("\n\n", 1)[1]
        assert body == plain[row["document_id"]][row["metadata"]["chunk_index"]]
    # Anthropic's prompt, with the chunk's own document in it.
    assert all("<document>" in p for p in llms["contextual retrieval"].prompts)


def test_the_enricher_reaches_a_langchain_chat_model_through_invoke():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from lasagna.processing.contextual import ContextualEnricher

    llm = FakeListChatModel(responses=["A note on rivers."])
    enricher = ContextualEnricher(llm_provider=llm, strict=True)
    assert enricher.enrich("doc", "chunk") == "A note on rivers.\n\nchunk"

    class Wrapper:  # a framework wrapper with generate(prompt) only
        def generate(self, prompt):
            return "From the wrapper."

    assert ContextualEnricher(llm_provider=Wrapper()).context_for("d", "c") == "From the wrapper."


async def test_contextual_failure_fails_the_ingest_under_strict(llms):
    llms["contextual retrieval"] = StubChatModel(fail=True)
    corpus = {f"d{i}": _document(12, offset=i) for i in range(20)}
    from lasagna.processing.enrichment import EnrichmentFailed

    with strict(), pytest.raises(EnrichmentFailed, match="ConnectionError"):
        await _ingest(_contextual_config(), corpus, _backend())
    # One failure stops the ingest: not one call per remaining document.
    assert len(llms["contextual retrieval"].prompts) == 1

    # Serving: plain chunks, counted.
    stats: dict = {}
    total, ingested, _ = await _ingest(
        _contextual_config(), {"a": _document(12)}, _backend(), stats
    )
    assert ingested == {"v_a"}
    assert stats["contextual_chunks"] == 0 and stats["contextual_unenriched_chunks"] == total


def _raptor_config(**kw):
    return MockConfig(chunk_size=300, enable_raptor=True, **kw)


async def test_raptor_counts_documents_without_a_tree_and_raises_under_strict(llms):
    backend = _backend()
    stats: dict = {}
    corpus = {"long": _document(20), "short": "One short sentence about rivers."}
    with strict():
        await _ingest(_raptor_config(), corpus, backend, stats)
    assert stats["raptor_documents"] == 2
    assert stats["raptor_trees"] == 1
    assert stats["raptor_single_chunk_documents"] == ["v_short"]
    summaries = [r for r in backend._vector_backend.inserted if "raptor_level" in r["metadata"]]
    assert summaries and all(r["document_id"] == "v_long" for r in summaries)
    assert stats["raptor_summary_nodes"] == len(summaries)
    assert stats["raptor_llm_calls"] == len(summaries)  # one summary per call

    llms["RAPTOR"] = StubChatModel(fail=True)
    from lasagna.processing.enrichment import EnrichmentFailed

    with strict(), pytest.raises(EnrichmentFailed, match="RAPTOR"):
        await _ingest(_raptor_config(), {"long": _document(20)}, _backend())

    # Serving: no truncated-text summaries; the document is counted as failed.
    stats = {}
    await _ingest(_raptor_config(), {"long": _document(20)}, _backend(), stats)
    assert stats["raptor_failed_documents"] == ["v_long"] and stats["raptor_trees"] == 0


def test_raptor_builder_raises_under_strict_instead_of_truncating():
    from lasagna.retrieval.raptor import RaptorTreeBuilder

    texts = [f"passage {i} about rivers." for i in range(4)]
    with pytest.raises(RuntimeError, match="RAPTOR summarization failed"):
        RaptorTreeBuilder(StubEmbedder(), StubChatModel(fail=True), strict=True).build(texts)
    with pytest.raises(RuntimeError, match="needs an LLM"):
        RaptorTreeBuilder(StubEmbedder(), None, strict=True).build(texts)


# ---------------------------------------------------------------------------
# Enrichment cache
# ---------------------------------------------------------------------------


async def test_the_enrichment_cache_serves_an_arm_with_another_embedder(llms, tmp_path):
    corpus = {"a": _document(20), "b": _document(20, offset=3)}

    def config():
        return MockConfig(
            chunk_size=300,
            enable_contextual_retrieval=True,
            enable_raptor=True,
            enrichment_cache_dir=str(tmp_path),
        )

    first: dict = {}
    with strict():
        await _ingest(config(), corpus, _backend(StubEmbedder("embedder-a", seed=1)), first)
    calls = len(llms["contextual retrieval"].prompts) + len(llms["RAPTOR"].prompts)
    assert calls > 0 and first["enrichment_cache"]["hits"] == 0
    assert first["contextual_llm_calls"] + first["raptor_llm_calls"] == calls

    second: dict = {}
    backend_b = _backend(StubEmbedder("embedder-b", seed=2, dim=8))
    with strict():
        await _ingest(config(), corpus, backend_b, second)
    assert len(llms["contextual retrieval"].prompts) + len(llms["RAPTOR"].prompts) == calls
    assert second["enrichment_cache"]["misses"] == 0
    assert second["contextual_llm_calls"] == second["raptor_llm_calls"] == 0
    assert second["enrichment_cache"]["hits"] == first["enrichment_cache"]["misses"]
    assert all(
        r["content"].startswith("CTX [stub-llm]")
        for r in backend_b._vector_backend.inserted
        if "raptor_level" not in r["metadata"]
    )

    # Another generator model is another key: nothing is served from the first.
    llms["contextual retrieval"] = StubChatModel("another-llm")
    llms["RAPTOR"] = StubChatModel("another-llm")
    third: dict = {}
    with strict():
        await _ingest(config(), corpus, _backend(), third)
    assert third["enrichment_cache"]["hits"] == 0


def test_a_frozen_cache_raises_on_a_miss_and_readonly_never_writes(tmp_path):
    from lasagna.processing.contextual import ContextualEnricher
    from lasagna.processing.enrichment_cache import EnrichmentCache, EnrichmentCacheMiss

    warm = EnrichmentCache(str(tmp_path), "readwrite")
    ContextualEnricher(StubChatModel(), store=warm).context_for("doc", "seen chunk")
    assert len(warm) == 1

    frozen = EnrichmentCache(str(tmp_path), "frozen")
    llm = StubChatModel()
    assert ContextualEnricher(llm, store=frozen).context_for("doc", "seen chunk")
    assert llm.prompts == []
    with pytest.raises(EnrichmentCacheMiss):
        ContextualEnricher(llm, store=frozen).context_for("doc", "new chunk")

    readonly = EnrichmentCache(str(tmp_path), "readonly")
    ContextualEnricher(llm, store=readonly).context_for("doc", "new chunk")
    assert len(readonly) == 1 and len(llm.prompts) == 1


def test_the_cache_key_names_the_model_and_the_prompt():
    from lasagna.processing.enrichment_cache import cache_key

    key = cache_key("contextual", "m1", {"temperature": 0.0}, "prompt")
    assert key == cache_key("contextual", "m1", {"temperature": 0.0}, "prompt")
    assert key != cache_key("contextual", "m2", {"temperature": 0.0}, "prompt")
    assert key != cache_key("contextual", "m1", {"temperature": 0.7}, "prompt")
    assert key != cache_key("raptor_summary", "m1", {"temperature": 0.0}, "prompt")
    assert key != cache_key("contextual", "m1", {"temperature": 0.0}, "prompt2")


def test_the_chunking_embedder_is_part_of_the_corpus_key():
    from lasagna.knowledge_evaluation_sdk.experiment import _ingestion_time_keys

    keys = _ingestion_time_keys()
    assert {
        "semantic_chunking_embedding_model",
        "raptor_model",
        "contextual_model",
        "embedding_max_seq_length",
    } <= keys
    assert not {"enrichment_cache_dir", "enrichment_cache_mode"} & keys


def test_embedding_max_seq_length_caps_what_the_embedder_reads():
    from lasagna.infrastructure.embedding.manager import EmbeddingManager, _config_signature

    capped = _real_config(embedding_model="BAAI/bge-m3", embedding_max_seq_length=512)
    manager = EmbeddingManager(capped)
    manager._model = SimpleNamespace(max_seq_length=8192)
    manager._cap_seq_length()
    assert manager._model.max_seq_length == 512
    assert manager._flag_length() == {"max_length": 512}
    free = _real_config(embedding_model="BAAI/bge-m3")
    assert EmbeddingManager(free)._flag_length() == {}
    assert _config_signature(capped) != _config_signature(free)
