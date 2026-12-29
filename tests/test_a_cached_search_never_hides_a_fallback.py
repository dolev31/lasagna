"""A search the cache answers never hides the fallbacks its results came from.

A search that fell back (hybrid search gone dense-only, HyDE with no document)
says so in ``degraded_stages``. Its results were cached without the stages, so
the same search within the cache's TTL got the same lesser list with
``degraded_stages: []``: 18 of 22 searches in the stack run of #87. A search
one of whose stages fell back is no longer cached, as one whose reranker was
skipped already was not, so the next one tries the stage again.

Every test drives the real `SearchOrchestrator.search` and the real
`SearchCache`; the documents carry every field the cache stores, because
`SearchCache.put` is never reached for one that lacks them and the test would
then pass without the fix.
"""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lasagna.agentic.citation_manager import CitationManager
from lasagna.api import _search_orchestrator as orch_mod
from lasagna.core.config import rag_config
from lasagna.infrastructure.cache.search_cache import SearchCache
from lasagna.retrieval.graph import GraphRetriever
from lasagna.retrieval.search.hybrid import HybridSearcher
from lasagna.utils import degraded
from lasagna.vector_backends.base import VectorStoreAdapter

SESSION = "s87"

SETTINGS = dict(
    enable_search_cache=True,
    enable_hybrid_search=False,
    enable_reranking=False,
    enable_query_routing=False,
    routing_default_tier="standard",
    enable_query_classification=False,
    enable_hyde=False,
    hyde_n_docs=1,
    enable_mmr=False,
    enable_graph_retrieval=False,
    enable_rag_fusion=False,
    enable_query_expansion=False,
    enable_hierarchical=False,
    enable_context_reordering=False,
    enable_crag=False,
)

#: The setting that turns each stage on. Between the cache lookup and the
#: cache write these are the stages a search runs that can fall back (the
#: fourth, the reranker, is in
#: test_an_uncached_reranker_is_skipped_with_the_download_that_fixes_it.py).
STAGES = {
    "hybrid": dict(enable_hybrid_search=True),
    "hyde": dict(enable_hyde=True),
    "graphrag": dict(enable_graph_retrieval=True),
}


def _hit(chunk_id, score):
    entity = {"document_id": "d1", "content": f"passage {chunk_id}", "metadata": {}}
    return SimpleNamespace(
        id=chunk_id,
        chunk_id=chunk_id,
        score=score,
        distance=score,
        document_id="d1",
        content=entity["content"],
        metadata={},
        embedding=None,
        entity=entity,
    )


class _Store:
    """A vector store whose native hybrid search fails until ``world.works``."""

    backend_name = "fake"
    capabilities = SimpleNamespace(supports_hybrid_search=True)
    session_filter = VectorStoreAdapter.session_filter

    def __init__(self, world):
        self._world = world

    def collection_supports_native_hybrid(self, collection_name):
        return True

    def search(self, **kwargs):
        self._world.ran.append("dense")
        return [_hit("dense", 0.9)]

    def hybrid_search(self, **kwargs):
        self._world.check()
        return [_hit("hybrid", 0.9)]

    def iter_all(self, *args, **kwargs):
        return iter(())


class _World:
    """The failing part of the outside: every stage under test depends on it."""

    def __init__(self):
        self.works = False
        #: One entry per search that ran, rather than came from the cache.
        self.ran = []

    def check(self):
        if not self.works:
            raise ConnectionError("unreachable")


@pytest.fixture
def world(monkeypatch):
    world = _World()
    cache = SearchCache()
    monkeypatch.setattr(orch_mod, "get_search_cache", lambda config: cache)
    monkeypatch.setattr(orch_mod, "_note_documents_elsewhere", lambda session_id, config: None)
    world.cache = cache

    def expand(self, **kwargs):
        world.check()
        return []

    monkeypatch.setattr(GraphRetriever, "expand", expand)
    return world


@pytest.fixture
def orchestrator(world):
    store = _Store(world)

    def document(text, **kwargs):
        return text if world.works else None

    o = orch_mod.SearchOrchestrator.__new__(orch_mod.SearchOrchestrator)
    o.embedding_manager = SimpleNamespace(
        get_cache_stats=lambda: {}, encode_query=lambda q: np.ones(3)
    )
    o.hybrid_searcher = HybridSearcher(enable_periodic_cleanup=False)
    o.hybrid_searcher.set_vector_backend(store, rag_config.collection_name)
    o.query_enhancer = SimpleNamespace(
        get_hyde_embedding=None,
        hyde=SimpleNamespace(
            generate_hypothetical_document_sync=lambda q, **kw: document(f"about {q}")
        ),
    )
    o.reranker = o._auto_merger = None
    o.citation_manager = CitationManager()
    o._collection_manager = SimpleNamespace(resolve_backend=lambda sid: store)
    o._default_backend = store
    o._get_session_config = lambda sid: rag_config.with_session(sid)
    o._session_embedder = lambda config: o.embedding_manager
    o._document_pipeline = SimpleNamespace(
        get_documents_metadata_batch=lambda ids: {i: _document(i) for i in ids}
    )
    return o


def _document(document_id):
    from lasagna.core.schema import Document, DocumentStatus

    return Document(
        document_id=document_id,
        session_id=SESSION,
        filename=f"{document_id}.txt",
        file_type=".txt",
        file_size=11,
        status=DocumentStatus.READY,
        chunks_count=1,
    )


def _search(orchestrator, query="tides", **settings):
    """One served search: the stages its caller is told of, and the chunks it got."""
    with degraded.collecting() as stages:
        out = orchestrator.search(
            query, SESSION, top_k=3, query_config_overrides={**SETTINGS, **settings}
        )
    return stages, [r.chunk.chunk_id for r in out]


@pytest.mark.parametrize("stage", STAGES)
def test_the_same_search_again_still_names_the_stage_that_fell_back(orchestrator, world, stage):
    searches = [_search(orchestrator, **STAGES[stage]) for _ in range(3)]

    assert searches == [([stage], ["dense"])] * 3


@pytest.mark.parametrize("stage", STAGES)
def test_the_stage_runs_again_once_it_can(orchestrator, world, stage):
    _search(orchestrator, **STAGES[stage])
    world.works = True

    stages, chunks = _search(orchestrator, **STAGES[stage])

    assert stages == []
    assert chunks == (["hybrid"] if stage == "hybrid" else ["dense"])
    # And that search is cached: nothing fell back in it.
    assert len(world.ran) == 2
    assert _search(orchestrator, **STAGES[stage]) == ([], chunks)
    assert len(world.ran) == 2


def test_a_search_that_ran_as_configured_is_still_answered_from_the_cache(orchestrator, world):
    assert [_search(orchestrator) for _ in range(3)] == [([], ["dense"])] * 3
    assert len(world.ran) == 1


def test_a_stage_every_search_reports_itself_does_not_stop_the_cache(
    orchestrator, world, monkeypatch
):
    """Recorded before the lookup, so a hit names it too: caching hides nothing."""

    def elsewhere(session_id, config):
        degraded.record("documents_elsewhere", "2 documents are in another collection")

    def no_router():
        raise RuntimeError("no router")

    monkeypatch.setattr(orch_mod, "_note_documents_elsewhere", elsewhere)
    monkeypatch.setattr(orch_mod, "get_query_router", no_router)

    searches = [_search(orchestrator) for _ in range(3)]

    assert searches == [(["documents_elsewhere", "routing"], ["dense"])] * 3
    assert len(world.ran) == 1


def test_a_failed_query_expansion_is_named_by_every_search(orchestrator, world):
    """The plain search under it is cached; the expansion is tried each time."""

    class NoLLM:
        def generate_query_variations(self, query, n):
            raise ConnectionError("query variations need an LLM")

    orchestrator.query_enhancer = NoLLM()

    searches = [_search(orchestrator, enable_query_expansion=True) for _ in range(3)]

    assert searches == [(["query_expansion"], ["dense"])] * 3
    assert len(world.ran) == 1


def test_a_failed_agentic_search_is_named_by_every_search(orchestrator, world, monkeypatch):
    """The agent is tried each time; the standard search under it is cached if it ran whole."""
    import lasagna.providers

    def no_llm():
        raise RuntimeError("no LLM is configured")

    monkeypatch.setattr(lasagna.providers, "get_llm_provider", no_llm)
    config = rag_config.with_query_overrides({**SETTINGS, "use_agentic_rag": True})
    orchestrator._get_session_config = lambda sid: config

    def search():
        with degraded.collecting() as stages:
            out = orchestrator.search("tides", SESSION, top_k=3, routing_tier="comprehensive")
        return stages, [r.chunk.chunk_id for r in out]

    assert [search() for _ in range(3)] == [(["agentic"], ["dense"])] * 3
    assert len(world.ran) == 1


def test_a_fused_search_names_what_its_variations_fell_back_on(orchestrator, world, monkeypatch):
    """Each query variation has its own cache entry, and only what it ran decides on it.

    HyDE runs for the original query only. The variations run beside it, in
    threads that share the caller's list of stages, so that list cannot say
    which of them fell back.
    """
    together = threading.Barrier(2, timeout=10)
    plain_encode = orchestrator.embedding_manager.encode_query

    def encode_query(text):
        # Both variations are past HyDE, and neither has cached yet.
        together.wait()
        return plain_encode(text)

    monkeypatch.setattr(orch_mod, "_query_variations", lambda *a, **k: ["tide tables"])
    orchestrator.embedding_manager.encode_query = encode_query
    settings = dict(enable_query_expansion=True, enable_rag_fusion=True, enable_hyde=True)

    first = _search(orchestrator, **settings)
    cached = [entry.query_text for entry in world.cache._cache.values()]
    orchestrator.embedding_manager.encode_query = plain_encode
    second = _search(orchestrator, **settings)

    assert first == second == (["hyde"], ["dense"])
    assert cached == ["tide tables"]
    assert len(world.ran) == 3


# ---------------------------------------------------------------------------
# The surfaces that report `degraded_stages`
# ---------------------------------------------------------------------------


@pytest.fixture
def served(orchestrator, world, monkeypatch):
    """The orchestrator as REST, MCP and the SDK reach it, with HyDE on for the session."""
    from lasagna.core import model_downloads

    monkeypatch.delenv("RAG_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr(model_downloads, "no_documents_note", lambda *a, **k: None)
    config = rag_config.with_query_overrides({**SETTINGS, "enable_hyde": True})
    orchestrator._get_session_config = lambda sid: config
    return SimpleNamespace(
        async_search=orchestrator.async_search,
        async_search_with_citations=orchestrator.async_search_with_citations,
        search_with_citations=orchestrator.search_with_citations,
        _search_orchestrator=orchestrator,
    )


@pytest.mark.parametrize("route", ["/api/v1/search", "/api/v1/search/citations"])
def test_rest_names_it_on_every_repeat(served, monkeypatch, route):
    from lasagna.api.rest.app import create_app
    from lasagna.api.rest.dependencies import get_backend
    from lasagna.api.rest.routes import search as search_routes

    monkeypatch.setattr(search_routes, "_nothing_to_search", lambda session_id: None)
    app = create_app()
    app.dependency_overrides[get_backend] = lambda: served
    client = TestClient(app)

    replies = [client.post(route, json={"query": "tides"}) for _ in range(3)]

    assert [r.status_code for r in replies] == [200] * 3
    assert [r.json()["degraded_stages"] for r in replies] == [["hyde"]] * 3
    assert [r.json()["total_results"] for r in replies] == [1] * 3


def test_mcp_names_it_and_why_on_every_repeat(served, monkeypatch):
    from lasagna.mcp import server

    config = SimpleNamespace(use_agentic_rag=False, rerank_top_k=3)
    monkeypatch.setattr(server, "_resolve_session", lambda sid, token=None, **kw: (SESSION, "u1"))
    monkeypatch.setattr(server, "_prepare_search", lambda *a, **k: (served, config, None))
    for name in ("_store_citations", "_log_citation_diagnostics", "_validate_page_mapping"):
        monkeypatch.setattr(server, name, lambda *a, **k: None)

    def metadata():
        reply = asyncio.run(server.search("tides", session_id=SESSION))
        return json.loads(reply.split("<search_metadata>")[1].split("</search_metadata>")[0])

    replies = [metadata() for _ in range(3)]

    assert [r.get("degraded_stages") for r in replies] == [["hyde"]] * 3
    # The reason and its fix are recorded with the stage, so they come back too.
    assert replies[0]["warnings"] and all(r["warnings"] == replies[0]["warnings"] for r in replies)


def test_the_sdk_names_it_on_every_repeat(served):
    from lasagna.sdk.managers.search_manager import SearchManager

    async def get_backend():
        return served

    client = SimpleNamespace(
        _get_backend=get_backend,
        session_id=SESSION,
        focused_document_ids=None,
        config=SimpleNamespace(
            enable_reranking=False,
            enable_hyde=True,
            enable_hybrid_search=False,
            hybrid_alpha=0.5,
            enable_citations=False,
        ),
    )
    manager = SearchManager(client)

    replies = [asyncio.run(manager._search_internal("tides")) for _ in range(3)]

    assert [r.degraded_stages for r in replies] == [["hyde"]] * 3
    assert [len(r) for r in replies] == [1] * 3


# ---------------------------------------------------------------------------
# `degraded.noting`: what a search reads to know whether it fell back itself
# ---------------------------------------------------------------------------


def test_a_noting_block_sees_its_own_fallbacks_and_its_caller_sees_them_at_once():
    with degraded.collecting() as told, degraded.noting():
        degraded.record("routing", "before")
        with degraded.noting():
            degraded.record("hybrid", "native")
            degraded.record("hybrid", "BM25 index empty")
            assert degraded.noted() == ["hybrid", "hybrid"]
            # Not when the block closes: the harness reads the stages of a
            # search that is still running when it times out.
            assert told == ["routing", "hybrid"]
        assert degraded.noted() == ["routing", "hybrid", "hybrid"]
    assert degraded.noted() == []


def test_a_stage_another_process_fell_back_on_is_noted_too():
    """A retriever that asks another Lasagna server passes on its ``degraded_stages``."""
    with degraded.noting():
        degraded.report(["hyde"])
        assert degraded.noted() == ["hyde"]


def test_a_search_that_raises_leaves_no_block_open(orchestrator, world):
    orchestrator.embedding_manager.encode_query = lambda q: 1 / 0

    with pytest.raises(ZeroDivisionError):
        _search(orchestrator)

    degraded.record("hybrid", "after the search")
    assert degraded.noted() == []
