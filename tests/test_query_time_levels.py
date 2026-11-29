"""Each query-time level runs its own mechanism, ranks differently from its nearest sibling,
and raises under evaluation when the mechanism cannot run.

A sweep can compare retrieval (dense, hybrid BM25, hybrid SPLADE), query
augmentation (none, HyDE, RAG-Fusion, decomposition, step-back), reranking
(none, one cross-encoder, an ensemble, MMR) and compression (none,
LLMLingua-2). Several of these silently ran as a sibling: SPLADE fell back to
BM25, ``enable_rag_fusion`` alone searched the plain query, HyDE's three
greedy drafts were one draft, the ensemble averaged raw scores on
different scales, MMR was skipped with the cross-encoder off. Each test below
runs the real search orchestrator on a 40-passage corpus with a bag-of-words
embedder, a stub LLM and stub models, so it needs no network and no weights.
"""

from __future__ import annotations

import hashlib
import re
import sys
import types
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from lasagna.api import _search_orchestrator as orch_mod
from lasagna.core.config import rag_config
from lasagna.core.registry import registry
from lasagna.core.schema import Document, DocumentStatus
from lasagna.core.strict import strict
from lasagna.retrieval import trace as search_trace
from lasagna.retrieval.compression import llmlingua as lingua_mod
from lasagna.retrieval.enhancement import augmentation as aug_mod
from lasagna.retrieval.enhancement import enhancer as enh_mod
from lasagna.retrieval.search import hybrid, ranker
from lasagna.retrieval.search.hybrid import HybridSearcher, SPLADESparseEncoder
from lasagna.retrieval.search.ranker import CombinedReranker, MMRReranker

pytestmark = pytest.mark.skipif(
    not hybrid.BM25_FALLBACK_AVAILABLE, reason="rank_bm25 not installed"
)

SESSION = "levels-session"

DOCS = {
    "paris": [
        "Paris is the capital of France and lies on the river Seine.",
        "The Eiffel Tower in Paris was built for the 1889 World Fair.",
    ],
    "seine": [
        "The Seine flows through Paris and empties into the English Channel at Le Havre.",
        "The Seine basin drains much of northern France.",
    ],
    "rhine": [
        "The Rhine flows from the Swiss Alps through Germany to the North Sea.",
        "Cologne and Basel are cities on the Rhine.",
    ],
    "danube": [
        "The Danube is the second longest river in Europe.",
        "Vienna Budapest and Belgrade lie on the Danube.",
    ],
    "france_geo": [
        "France borders Belgium Germany Switzerland Italy and Spain.",
        "Major rivers of France include the Loire Seine Rhone and Garonne.",
    ],
    "europe_rivers": [
        "Rivers in Europe drain to the Atlantic the North Sea the Baltic and the Black Sea.",
        "Longest rivers of Europe: Volga Danube Ural Dnieper Don.",
    ],
    "curie": [
        "Marie Curie won the Nobel Prize in Physics in 1903 and in Chemistry in 1911.",
        "Curie was born in Warsaw and worked in Paris.",
    ],
    "nobel": [
        "The Nobel Prize is awarded in physics chemistry medicine literature and peace.",
        "Only a few people have won two Nobel Prizes.",
    ],
    "warsaw": [
        "Warsaw is the capital of Poland and lies on the Vistula.",
        "Warsaw was rebuilt after the Second World War.",
    ],
    "vistula": [
        "The Vistula is the longest river in Poland flowing to the Baltic Sea.",
        "Krakow and Warsaw lie on the Vistula.",
    ],
    "einstein": [
        "Albert Einstein received the Nobel Prize in Physics in 1921 for the photoelectric effect.",
        "Einstein was born in Ulm Germany.",
    ],
    "ulm": [
        "Ulm is a city in Germany on the Danube.",
        "Ulm Minster has the tallest church steeple in the world.",
    ],
    "physics_history": [
        "Twentieth century physics saw relativity and quantum mechanics.",
        "Radioactivity was discovered by Becquerel and studied by the Curies.",
    ],
    "le_havre": [
        "Le Havre is a port city in Normandy at the mouth of the Seine.",
        "Le Havre was rebuilt by Auguste Perret after 1945.",
    ],
    "basel": [
        "Basel lies on the Rhine where Switzerland France and Germany meet.",
        "Basel hosts Art Basel each year.",
    ],
    "loire": [
        "The Loire is the longest river entirely in France.",
        "The Loire valley is famous for its chateaux.",
    ],
    "baltic": [
        "The Baltic Sea is bordered by Poland Germany Sweden and Finland.",
        "Rivers such as the Vistula and Oder flow into the Baltic Sea.",
    ],
    "germany": [
        "Germany is a federal republic in central Europe whose capital is Berlin.",
        "Germany has rivers like the Rhine Elbe and Danube.",
    ],
    "berlin": [
        "Berlin lies on the Spree and Havel rivers.",
        "Berlin was divided by a wall from 1961 to 1989.",
    ],
    "chemistry_prize": [
        "The Nobel Prize in Chemistry 1911 went to Marie Curie for radium and polonium.",
        "Chemistry prizes are awarded by the Royal Swedish Academy.",
    ],
}

QUERIES = [
    "Which river flows through the city where Marie Curie worked?",
    "Where was the winner of the 1921 physics Nobel Prize born and what river is there?",
    "Which sea does the river through Warsaw flow into?",
    "What city lies at the mouth of the river through Paris?",
    "Which rivers flow through Germany?",
]

FUSION = {
    QUERIES[0]: ["Marie Curie Paris river", "Seine river Paris", "Curie workplace city river"],
    QUERIES[1]: ["Einstein birthplace", "Ulm river Danube", "1921 Nobel Prize physics winner"],
    QUERIES[2]: ["Vistula river sea", "Warsaw river", "Baltic Sea rivers Poland"],
    QUERIES[3]: ["Seine mouth port", "Le Havre Seine", "Paris river estuary city"],
    QUERIES[4]: ["German rivers Rhine Elbe Danube", "rivers of central Europe", "Rhine Germany"],
}
DECOMP = {
    QUERIES[0]: ["Where did Marie Curie work?", "Which river flows through Paris?"],
    QUERIES[1]: ["Who won the 1921 Nobel Prize in Physics?", "Where was Einstein born?"],
    QUERIES[2]: ["Which river flows through Warsaw?", "Which sea does the Vistula flow into?"],
    QUERIES[3]: ["Which river flows through Paris?", "Which city is at the mouth of the Seine?"],
    QUERIES[4]: ["What are the rivers of Germany?", "Which cities lie on the Rhine?"],
}
STEPBACK = {
    QUERIES[0]: "What is the geography of the cities where famous scientists worked?",
    QUERIES[1]: "What is the history of Nobel Prize winners in physics?",
    QUERIES[2]: "What are the major rivers of Poland and where do they flow?",
    QUERIES[3]: "What is the course of major French rivers?",
    QUERIES[4]: "What are the rivers of Europe?",
}
#: Three different drafts per query, picked by the request's seed.
HYDE = {
    QUERIES[0]: [
        "Marie Curie worked in Paris, which lies on the Seine.",
        "Curie's laboratory was in Paris on the banks of the Seine river.",
        "The Seine flows through Paris where the Curies did their research.",
    ],
    QUERIES[1]: [
        "Einstein was born in Ulm, a German city on the Danube.",
        "The 1921 physics laureate Albert Einstein came from Ulm on the Danube.",
        "Ulm in Germany, Einstein's birthplace, lies on the river Danube.",
    ],
    QUERIES[2]: [
        "The Vistula flows through Warsaw and into the Baltic Sea.",
        "Warsaw's river, the Vistula, empties into the Baltic.",
        "The Baltic Sea receives the Vistula, which passes Warsaw and Krakow.",
    ],
    QUERIES[3]: [
        "Le Havre lies at the mouth of the Seine on the English Channel.",
        "The Seine reaches the sea at Le Havre in Normandy.",
        "At the Seine estuary stands the port of Le Havre.",
    ],
    QUERIES[4]: [
        "Germany has the Rhine, the Elbe and the Danube.",
        "The Rhine and the Danube both flow through Germany.",
        "Major German rivers include the Elbe, Rhine and Danube.",
    ],
}


def _words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3]


def _tid(word):
    return int(hashlib.md5(word.encode()).hexdigest()[:6], 16)


# ---------------------------------------------------------------- stubs


class StubLLM:
    """Fixed rewrites per query; records each call as (kind, query, kwargs)."""

    model_name = "stub-rewriter"  # the rewrite cache keys entries by model

    def __init__(self, log, temperature, ignore_seed=False, refuse_seeds=frozenset()):
        self.log = log
        self.temperature = temperature
        self.ignore_seed = ignore_seed
        self.refuse_seeds = refuse_seeds  # HyDE draft seeds the content filter refuses

    def invoke(self, messages, **kw):
        prompt = messages[-1]["content"] if isinstance(messages, list) else str(messages)
        text = " ".join(m["content"] for m in messages) if isinstance(messages, list) else prompt
        q = next(q for q in sorted(QUERIES, key=len, reverse=True) if q in text)
        if "Hypothetical answer:" in prompt:
            seed = 0 if self.ignore_seed else int(kw.get("seed") or 0)
            if int(kw.get("seed") or 0) in self.refuse_seeds:
                from lasagna.core.rate_limiter import ContentFilterRefusal

                self.log.append(("hyde_refused", q, dict(kw), self.temperature))
                raise ContentFilterRefusal("the prompt triggered the content management policy")
            kind, out = "hyde", HYDE[q][seed % 3]
        elif "alternative search queries" in prompt:
            kind, out = "fusion", "\n".join(FUSION[q])
        elif "Stepback Question" in prompt:
            kind, out = "step_back", STEPBACK[q]
        elif "we need to know" in prompt:
            subs = ", ".join(f'"{s}"' for s in DECOMP[q])
            kind, out = "decomposition", f'To answer the question "{q}", we need to know: {subs}.'
        else:
            raise AssertionError("unknown prompt: " + prompt[:200])
        self.log.append((kind, q, dict(kw), self.temperature))
        return SimpleNamespace(content=out)


@pytest.fixture
def llm(monkeypatch):
    """The stub LLM behind every enhancer; ``llm.calls`` lists what was asked."""
    state = SimpleNamespace(
        calls=[], temperatures=[], ignore_seed=False, missing=False, refuse_seeds=set()
    )

    def get_chat_model(settings, temperature=0.0, max_tokens=None):
        state.temperatures.append(temperature)
        if state.missing:
            raise RuntimeError("No LLM configured")
        return StubLLM(state.calls, temperature, state.ignore_seed, state.refuse_seeds)

    provider = SimpleNamespace(get_chat_model=get_chat_model)
    for mod in (enh_mod, aug_mod):
        monkeypatch.setattr(mod, "get_llm_provider", lambda: provider)
        monkeypatch.setattr(mod, "resolve_model_settings", lambda **k: {"model_name": "stub"})
    return state


class BowEmbedder:
    """Hashed bag of words, normalized: cosine is word overlap."""

    dim = 512

    def _vec(self, text):
        v = np.zeros(self.dim)
        for w in _words(text):
            v[_tid(w) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_query(self, text):
        return self._vec(text)

    def encode_documents_batch(self, texts, show_progress=False):
        return [self._vec(t) for t in texts]

    def similarity(self, a, b):
        a, b = np.asarray(a), np.asarray(b)
        return float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1))

    def get_cache_stats(self):
        return {}


EMB = BowEmbedder()
ROWS = [
    {
        "chunk_id": f"{doc}#{i}",
        "document_id": doc,
        "content": text,
        "metadata": {"chunk_index": i},
        "embedding": EMB._vec(text).tolist(),
    }
    for doc, chunks in DOCS.items()
    for i, text in enumerate(chunks)
]


class FakeBackend:
    backend_name = "fake"

    def __init__(self):
        self.query_vectors = []

    def session_filter(self, collection_name, session_id):
        return None

    def search(self, collection_name, query_embedding, limit=10, **kw):
        q = np.asarray(query_embedding)
        self.query_vectors.append(q)

        def score(r):
            return float(q @ np.asarray(r["embedding"]))

        ranked = sorted(ROWS, key=lambda r: (-score(r), r["chunk_id"]))[:limit]
        return [
            SimpleNamespace(
                id=r["chunk_id"],
                score=(score(r) + 1) / 2,
                distance=0.0,
                entity={k: r[k] for k in ("document_id", "content", "metadata", "embedding")},
            )
            for r in ranked
        ]


def _document(doc_id):
    return Document(
        document_id=doc_id,
        session_id=SESSION,
        filename=f"{doc_id}.txt",
        file_type=".txt",
        file_size=1,
        status=DocumentStatus.READY,
        upload_date=datetime.now(timezone.utc),
    )


@pytest.fixture
def orchestrator():
    """The real SearchOrchestrator over the fake store, BM25 indexed with the corpus."""
    backend = FakeBackend()
    searcher = HybridSearcher(enable_periodic_cleanup=False)
    searcher.index_chunks(
        [{k: r[k] for k in ("chunk_id", "document_id", "content", "metadata")} for r in ROWS],
        SESSION,
    )
    o = orch_mod.SearchOrchestrator.__new__(orch_mod.SearchOrchestrator)
    o.embedding_manager = EMB
    o.hybrid_searcher = searcher
    o.reranker = CombinedReranker(embedding_manager=EMB)
    o.query_enhancer = enh_mod.QueryEnhancer()
    o._auto_merger = None
    o._collection_manager = SimpleNamespace(resolve_backend=lambda sid: backend)
    o._document_pipeline = SimpleNamespace(
        get_documents_metadata_batch=lambda ids: {d: _document(d) for d in ids},
        registered_document_ids=lambda ids: ids,
    )
    o._default_backend = backend
    o._get_session_config = lambda sid: rag_config
    o._session_embedder = lambda config: EMB
    o.backend = backend
    return o


#: Every level holds these; a test adds the level's own keys.
BASE = {
    "enable_query_classification": False,
    "enable_query_routing": False,
    "routing_default_tier": "standard",
    "use_agentic_rag": False,
    "enable_crag": False,
    "enable_search_cache": False,
    "enable_context_reordering": False,
    "enable_hierarchical": False,
    "enable_graph_retrieval": False,
    "enable_hybrid_search": False,
    "sparse_method": "bm25",
    "hybrid_alpha": 0.5,
    "enable_hyde": False,
    "enable_rag_fusion": False,
    "enable_query_expansion": False,
    "enable_query_decomposition": False,
    "enable_reranking": False,
    "enable_mmr": False,
    "mmr_lambda": 0.5,
    "enable_context_compression": False,
    "similarity_threshold": 0.0,
    "chunk_cite_retrieval": {"strategy": "fixed", "fixed_size": 10},
    "default_top_k": 20,
    "rerank_top_k": 20,
}


def _search(o, query, top_k=10, **level):
    components = {k: level.pop(k) for k in list(level) if k.startswith("_")}
    return o.search(
        query,
        SESSION,
        top_k=top_k,
        query_config_overrides={**BASE, **level},
        **components,
    )


def _run(o, **level):
    """The ranked chunk ids and the trace of each query, under ``level``."""
    ranked, traces = {}, {}
    with strict():
        for q in QUERIES:
            results = _search(o, q, **dict(level))
            ranked[q] = [r.chunk.chunk_id for r in results]
            traces[q] = results[0].chunk.metadata["trace"] if results else {}
    return ranked, traces


def _differ(a, b):
    return sum(a[q] != b[q] for q in QUERIES)


# ---------------------------------------------------------------- D4 retrieval


class StubSplade(SPLADESparseEncoder):
    """SPLADE's encoder and index with hand-made weights: each word, plus related words.

    Only ``encode`` and the tokenizer are stubbed; ``search``, the inverted
    index and the expansion count are SPLADE's own code.
    """

    EXPAND = {
        "river": ["seine", "rhine", "danube", "vistula", "loire"],
        "rivers": ["seine", "rhine", "danube", "elbe"],
        "sea": ["baltic", "channel"],
        "city": ["paris", "warsaw", "ulm", "basel"],
        "nobel": ["prize", "physics", "chemistry"],
        "born": ["birthplace"],
        "mouth": ["estuary", "havre"],
    }

    def __init__(self):
        super().__init__("stub/splade")
        self._model = object()
        self._tokenizer = lambda text, add_special_tokens=False: {
            "input_ids": [_tid(w) for w in _words(text)]
        }

    def encode(self, texts, batch_size=8):
        out = []
        for text in texts:
            weights = {_tid(w): 1.0 for w in _words(text)}
            for w in _words(text):
                for e in self.EXPAND.get(w, []):
                    weights.setdefault(_tid(e), 0.6)
            ids = np.array(sorted(weights), dtype=np.int64)
            out.append((ids, np.array([weights[i] for i in ids], dtype=np.float32)))
        return out


def test_hybrid_splade_ranks_differently_from_hybrid_bm25(orchestrator, monkeypatch):
    stub = StubSplade()
    monkeypatch.setattr(hybrid, "_get_splade_encoder", lambda name=None: stub)

    dense, dense_trace = _run(orchestrator)
    bm25, bm25_trace = _run(orchestrator, enable_hybrid_search=True, sparse_method="bm25")
    splade, splade_trace = _run(orchestrator, enable_hybrid_search=True, sparse_method="splade")

    assert _differ(splade, bm25) >= 3
    assert _differ(bm25, dense) >= 3
    for q in QUERIES:
        assert dense_trace[q]["sparse"] == {"hits": 0, "expansion_terms": 0}
        assert bm25_trace[q]["sparse"]["hits"] > 0
        assert bm25_trace[q]["sparse"]["expansion_terms"] == 0
        assert splade_trace[q]["sparse"]["hits"] > 0
    assert np.mean([splade_trace[q]["sparse"]["expansion_terms"] for q in QUERIES]) > 0


def test_under_evaluation_splade_that_cannot_run_raises_instead_of_running_bm25(
    orchestrator, monkeypatch
):
    def broken(name=None):
        raise RuntimeError("Cannot load SPLADE model 'stub/splade': not cached")

    monkeypatch.setattr(hybrid, "_get_splade_encoder", broken)
    level = {"enable_hybrid_search": True, "sparse_method": "splade"}
    with strict(), pytest.raises(RuntimeError, match="SPLADE sparse search failed"):
        _search(orchestrator, QUERIES[0], **level)

    # Serving keeps answering, on BM25, and says so.
    from lasagna.utils import degraded

    with degraded.collecting() as stages:
        bm25 = _search(orchestrator, QUERIES[0], enable_hybrid_search=True)
        fallen_back = _search(orchestrator, QUERIES[0], **level)
    assert "splade" in stages
    assert [r.chunk.chunk_id for r in fallen_back] == [r.chunk.chunk_id for r in bm25]


def test_under_evaluation_splade_with_no_sparse_index_raises(orchestrator, monkeypatch):
    monkeypatch.setattr(hybrid, "_get_splade_encoder", lambda name=None: StubSplade())
    orchestrator.hybrid_searcher.clear_session(SESSION)
    with strict(), pytest.raises(RuntimeError, match="dense-only"):
        _search(orchestrator, QUERIES[0], enable_hybrid_search=True, sparse_method="splade")


def _cached(name):
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(name, "config.json"), str)


@pytest.mark.skipif(
    not _cached("naver/splade-cocondenser-ensembledistil"), reason="SPLADE++ not cached"
)
def test_the_real_splade_model_expands_and_reranks_the_bm25_hybrid(orchestrator):
    bm25, _ = _run(orchestrator, enable_hybrid_search=True, sparse_method="bm25")
    splade, traces = _run(
        orchestrator,
        enable_hybrid_search=True,
        sparse_method="splade",
        splade_model="naver/splade-cocondenser-ensembledistil",
    )
    assert _differ(splade, bm25) >= 1
    assert all(traces[q]["sparse"]["expansion_terms"] > 0 for q in QUERIES)


# ---------------------------------------------------------------- D5 query augmentation


def _kinds(llm):
    return [kind for kind, *_ in llm.calls]


def test_hyde_averages_three_seeded_distinct_drafts_with_the_query(orchestrator, llm):
    level = {
        "enable_hyde": True,
        "hyde_n_docs": 3,
        "hyde_embedding_strategy": "average",
        "hyde_temperature": 0.7,
    }
    none, _ = _run(orchestrator)
    llm.calls.clear()
    orchestrator.backend.query_vectors.clear()
    hyde_lists, traces = _run(orchestrator, **level)

    assert _differ(hyde_lists, none) >= 3
    for q in QUERIES:
        assert traces[q]["llm_calls"]["query_enhancer"] == 3
        assert traces[q]["hyde"]["distinct_drafts"] == 3
        assert traces[q]["n_search_queries"] == 1
    # Three calls per query, seeds 0, 1, 2, all sampled at the level's temperature.
    assert _kinds(llm) == ["hyde"] * 3 * len(QUERIES)
    assert sorted(kw["seed"] for _, q, kw, _t in llm.calls if q == QUERIES[0]) == [0, 1, 2]
    assert {t for *_, t in llm.calls} == {0.7}

    # The searched vector is the normalized mean of the query's and the drafts' vectors.
    q = QUERIES[-1]
    expected = np.mean([EMB.encode_query(q)] + EMB.encode_documents_batch(HYDE[q]), axis=0)
    expected /= np.linalg.norm(expected)
    assert np.allclose(orchestrator.backend.query_vectors[-1], expected)


def test_hyde_is_repeatable_draft_for_draft(orchestrator, llm):
    level = {"enable_hyde": True, "hyde_n_docs": 3, "hyde_temperature": 0.7}
    first, _ = _run(orchestrator, **level)
    second, _ = _run(orchestrator, **level)
    assert first == second


def test_identical_drafts_the_model_wrote_are_data_and_a_missing_draft_raises(orchestrator, llm):
    level = {"enable_hyde": True, "hyde_n_docs": 3, "hyde_temperature": 0.7}
    llm.ignore_seed = True  # a model that writes the same draft whatever the seed
    with strict():
        results = _search(orchestrator, QUERIES[0], **level)
    trace = results[0].chunk.metadata["trace"]["hyde"]
    assert trace["drafts_requested"] == trace["drafts"] == 3 and trace["distinct_drafts"] == 1
    # Averaged as returned: the query's vector with the one draft's, three times.
    q = QUERIES[0]
    d = EMB.encode_documents_batch([HYDE[q][0]])[0]
    expected = np.mean([EMB.encode_query(q), d, d, d], axis=0)
    expected /= np.linalg.norm(expected)
    assert np.allclose(orchestrator.backend.query_vectors[-1], expected)

    llm.ignore_seed, llm.missing = False, True
    orchestrator.query_enhancer = enh_mod.QueryEnhancer()
    with strict(), pytest.raises(RuntimeError, match="HyDE asked for 3 drafts and got 0"):
        _search(orchestrator, QUERIES[0], **level)


def test_drafts_served_by_the_rewrite_cache_report_the_counts_of_the_call_that_wrote_them(
    orchestrator, llm, tmp_path
):
    from lasagna.retrieval.enhancement import rewrite_cache

    rewrite_cache._STORES.clear()
    level = {"enable_hyde": True, "hyde_n_docs": 3, "hyde_temperature": 0.7}
    cache = {"query_rewrite_cache_dir": str(tmp_path / "rewrites")}
    llm.ignore_seed = True  # the model writes the same draft for every seed
    with strict():
        wrote = _search(
            orchestrator, QUERIES[0], **level, **cache, query_rewrite_cache_mode="readwrite"
        )
    llm.calls.clear()
    llm.ignore_seed = False  # a call now would write three distinct drafts
    orchestrator.query_enhancer = enh_mod.QueryEnhancer()
    with strict():
        served = _search(
            orchestrator, QUERIES[0], **level, **cache, query_rewrite_cache_mode="frozen"
        )
    first, again = (r[0].chunk.metadata["trace"] for r in (wrote, served))
    assert again["rewrite_cache"]["hits"] == 3 and not llm.calls
    assert first["hyde"] == again["hyde"]
    assert again["hyde"]["drafts"] == 3 and again["hyde"]["distinct_drafts"] == 1
    rewrite_cache._STORES.clear()


def test_a_refused_draft_is_recorded_and_the_rest_are_averaged(orchestrator, llm, tmp_path):
    from lasagna.retrieval.enhancement import rewrite_cache

    rewrite_cache._STORES.clear()
    level = {"enable_hyde": True, "hyde_n_docs": 3, "hyde_temperature": 0.7}
    cache = {"query_rewrite_cache_dir": str(tmp_path / "rewrites")}
    q = QUERIES[0]
    llm.refuse_seeds.add(1)  # the content filter refuses draft 2 of 3
    with strict():
        wrote = _search(orchestrator, q, **level, **cache, query_rewrite_cache_mode="readwrite")
    trace = wrote[0].chunk.metadata["trace"]
    assert trace["hyde"] == {
        "drafts_requested": 3,
        "drafts": 2,
        "distinct_drafts": 2,
        "refused_drafts": 1,
    }
    assert trace["rewrite"]["refused"] == 1
    drafts = EMB.encode_documents_batch([HYDE[q][0], HYDE[q][2]])
    expected = np.mean([EMB.encode_query(q)] + drafts, axis=0)
    expected /= np.linalg.norm(expected)
    assert np.allclose(orchestrator.backend.query_vectors[-1], expected)

    # A frozen read serves the refusal from the cache: the same counts, no call.
    llm.refuse_seeds.clear()
    llm.calls.clear()
    orchestrator.query_enhancer = enh_mod.QueryEnhancer()
    with strict():
        served = _search(orchestrator, q, **level, **cache, query_rewrite_cache_mode="frozen")
    again = served[0].chunk.metadata["trace"]
    assert again["hyde"] == trace["hyde"] and again["rewrite_cache"]["hits"] == 3 and not llm.calls
    rewrite_cache._STORES.clear()


def test_every_draft_refused_searches_the_query_alone_and_says_so(orchestrator, llm):
    level = {"enable_hyde": True, "hyde_n_docs": 3, "hyde_temperature": 0.7}
    q = QUERIES[0]
    llm.refuse_seeds.update({0, 1, 2})
    with strict():
        results = _search(orchestrator, q, **level)
    trace = results[0].chunk.metadata["trace"]
    assert trace["hyde"]["drafts"] == 0 and trace["hyde"]["refused_drafts"] == 3
    assert trace["rewrite"]["refused"] >= 1
    expected = EMB.encode_query(q)
    assert np.allclose(orchestrator.backend.query_vectors[-1], expected / np.linalg.norm(expected))


def test_rag_fusion_alone_takes_the_multi_query_path(orchestrator, llm):
    none, _ = _run(orchestrator)
    llm.calls.clear()
    fused, traces = _run(orchestrator, enable_rag_fusion=True, rag_fusion_n_queries=3)

    assert _differ(fused, none) >= 3
    assert _kinds(llm) == ["fusion"] * len(QUERIES)
    for q in QUERIES:
        assert traces[q]["llm_calls"]["query_enhancer"] == 1
        assert traces[q]["n_search_queries"] == 4


def test_decomposition_searches_each_sub_question_on_the_plain_path(orchestrator, llm):
    fusion, _ = _run(orchestrator, enable_rag_fusion=True)
    none, _ = _run(orchestrator)
    llm.calls.clear()
    enhancer = registry.get("query_enhancer", "query_decomposition")
    decomposed, traces = _run(orchestrator, _enhancer_override=enhancer)

    assert _differ(decomposed, none) >= 3
    assert _differ(decomposed, fusion) >= 3
    assert _kinds(llm) == ["decomposition"] * len(QUERIES)
    for q in QUERIES:
        assert traces[q]["llm_calls"]["query_enhancer"] == 1
        assert traces[q]["n_search_queries"] == 1 + len(DECOMP[q])


def test_step_back_searches_the_question_and_its_step_back_question(orchestrator, llm):
    fusion, _ = _run(orchestrator, enable_rag_fusion=True)
    none, _ = _run(orchestrator)
    llm.calls.clear()
    stepped, traces = _run(
        orchestrator, _enhancer_override=registry.get("query_enhancer", "step_back")
    )

    assert _differ(stepped, none) >= 3
    assert _differ(stepped, fusion) >= 3
    assert _kinds(llm) == ["step_back"] * len(QUERIES)
    for q in QUERIES:
        assert traces[q]["llm_calls"]["query_enhancer"] == 1
        assert traces[q]["n_search_queries"] == 2


def test_no_augmentation_calls_no_llm(orchestrator, llm):
    _, traces = _run(orchestrator)
    assert llm.calls == []
    assert all(traces[q]["llm_calls"]["query_enhancer"] == 0 for q in QUERIES)
    assert all(traces[q]["n_search_queries"] == 1 for q in QUERIES)


@pytest.mark.parametrize(
    "level",
    [
        {"enable_rag_fusion": True},
        {"_enhancer": "query_decomposition"},
        {"_enhancer": "step_back"},
    ],
    ids=["rag_fusion", "decomposition", "step_back"],
)
def test_under_evaluation_a_rewrite_with_no_llm_raises(orchestrator, llm, level):
    llm.missing = True
    level = dict(level)
    name = level.pop("_enhancer", None)
    if name:
        level["_enhancer_override"] = registry.get("query_enhancer", name)
    with strict(), pytest.raises(RuntimeError, match="LLM|enhancement"):
        _search(orchestrator, QUERIES[0], **level)


# ---------------------------------------------------------------- D6 reranking


class _ScaledModel:
    """A cross-encoder scoring word overlap with the query, on its own scale."""

    def __init__(self, scale, offset, prefer=()):
        self.scale, self.offset, self.prefer = scale, offset, set(prefer)

    def predict(self, pairs, batch_size=None, show_progress_bar=False):
        out = []
        for query, text in pairs:
            words = set(_words(text))
            overlap = len(set(_words(query)) & words) + 2 * len(self.prefer & words)
            out.append(self.offset + self.scale * overlap)
        return out


MODEL_A = "stub/mxbai-like"
MODEL_B = "stub/bge-like"


@pytest.fixture
def cross_encoders(monkeypatch):
    """Two cross-encoders: one on [0, 0.2]-like scores, one on negative logits."""
    table = {
        MODEL_A: _ScaledModel(0.02, 0.0),
        MODEL_B: _ScaledModel(1.5, -11.0, prefer={"capital", "city", "port", "born"}),
    }

    def _model_for(self, name, trust_remote_code=False):
        if name not in table:
            raise RuntimeError(f"Cannot load reranker model {name!r}: not cached")
        return table[name]

    monkeypatch.setattr(ranker.CrossEncoderReranker, "_model_for", _model_for)
    return table


def test_the_ensemble_fuses_two_cross_encoders_by_rank(orchestrator, cross_encoders):
    single, single_trace = _run(orchestrator, enable_reranking=True, reranker_model=MODEL_A)
    ensemble_level = {
        "enable_reranking": True,
        "reranker_model": MODEL_A,
        "ensemble_reranker_models": [MODEL_A, MODEL_B],
        "ensemble_reranker_weights": [0.5, 0.5],
        "ensemble_reranker_fusion": "rrf",
        "_reranker_override": registry.get("reranker", "ensemble"),
    }
    ens, ens_trace = _run(orchestrator, **ensemble_level)
    mean, _ = _run(orchestrator, **{**ensemble_level, "ensemble_reranker_fusion": "mean"})
    only_b, _ = _run(orchestrator, enable_reranking=True, reranker_model=MODEL_B)

    # Neither member's list, and not the mean of their raw scores, which the
    # member with the widest scale (B's logits span 9, A's 0.2) decides almost alone.
    assert _differ(ens, single) >= 2 and _differ(ens, only_b) >= 1
    assert _differ(ens, mean) >= 1
    assert _differ(mean, only_b) < _differ(mean, single)
    for q in QUERIES:
        assert single_trace[q]["rerank"]["models_called"] == 1
        assert ens_trace[q]["rerank"]["models_called"] == 2
        assert ens_trace[q]["rerank"]["mmr_applied"] == 0


def test_under_evaluation_an_ensemble_missing_a_member_raises(orchestrator, cross_encoders):
    with strict(), pytest.raises(RuntimeError, match="stub/missing"):
        _search(
            orchestrator,
            QUERIES[0],
            enable_reranking=True,
            ensemble_reranker_models=[MODEL_A, "stub/missing"],
            _reranker_override=registry.get("reranker", "ensemble"),
        )


def test_mmr_runs_on_first_stage_scores_with_the_cross_encoder_off(orchestrator, cross_encoders):
    none, none_trace = _run(orchestrator)
    mmr, mmr_trace = _run(orchestrator, enable_mmr=True, mmr_lambda=0.5)
    # The registered component, as `reranker: mmr` names it, ranks the same way.
    as_component, _ = _run(
        orchestrator,
        enable_reranking=True,
        _reranker_override=registry.get("reranker", "mmr"),
    )

    assert _differ(mmr, none) >= 3
    assert as_component == mmr
    for q in QUERIES:
        assert set(mmr[q]) <= set(none[q]) | {r["chunk_id"] for r in ROWS}
        assert mmr[q][0] == none[q][0]  # the most relevant passage stays first
        assert mmr_trace[q]["rerank"] == {"models_called": 0, "models": [], "mmr_applied": 1}
        assert none_trace[q]["rerank"]["mmr_applied"] == 0


def test_mmr_with_no_embedding_model_raises():
    with pytest.raises(ValueError, match="embedding"):
        MMRReranker(embedding_manager=None).rerank_mmr(
            "q",
            [ranker.RerankedResult("c", "d", "text", {}, 0.5, 0.5, 0.5)],
            top_k=1,
            force=True,
        )


# ---------------------------------------------------------------- D7 compression


class _HalfCompressor:
    """``llmlingua.PromptCompressor`` with LLMLingua-2's interface: keeps every other word."""

    made = []

    def __init__(self, model_name=None, use_llmlingua2=False, device_map="cuda", **kw):
        self.args = dict(
            model_name=model_name, use_llmlingua2=use_llmlingua2, device_map=device_map
        )
        self.calls = []
        _HalfCompressor.made.append(self)

    def compress_prompt(self, context, rate=0.5, **kw):
        self.calls.append((context, rate))
        words = context.split()
        keep = max(1, round(len(words) * rate))
        step = len(words) / keep
        kept = [words[int(i * step)] for i in range(keep)]
        return {
            "compressed_prompt": " ".join(kept),
            "origin_tokens": len(words),
            "compressed_tokens": len(kept),
            "ratio": f"{len(words) / len(kept):.1f}x",
            "rate": f"{100 * len(kept) / len(words):.1f}%",
        }


@pytest.fixture
def fake_llmlingua(monkeypatch):
    module = types.ModuleType("llmlingua")
    module.PromptCompressor = _HalfCompressor
    monkeypatch.setitem(sys.modules, "llmlingua", module)
    monkeypatch.setattr(lingua_mod, "_compressors", {})
    _HalfCompressor.made.clear()
    return module


LLMLINGUA = {
    "enable_context_compression": True,
    "compression_method": "llmlingua2",
    "compression_ratio": 0.5,
    "llmlingua_model": "microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
}


def test_llmlingua2_keeps_about_half_the_tokens_in_passage_order(orchestrator, fake_llmlingua):
    with strict():
        plain = _search(orchestrator, QUERIES[0])
        compressed = _search(orchestrator, QUERIES[0], **LLMLINGUA)

    assert [r.chunk.chunk_id for r in compressed] == [r.chunk.chunk_id for r in plain]
    given = sum(len(r.chunk.content.split()) for r in plain)
    kept = sum(len(r.chunk.content.split()) for r in compressed)
    assert 0.4 <= kept / given <= 0.6
    for before, after in zip(plain, compressed):
        remaining = iter(before.chunk.content.split())
        # The kept words are a subsequence of the passage: their order is kept.
        assert all(w in remaining for w in after.chunk.content.split())
        assert after.chunk.metadata["compression"]["method"] == "llmlingua2"
    (made,) = _HalfCompressor.made
    assert made.args["use_llmlingua2"] is True
    assert made.args["model_name"] == LLMLINGUA["llmlingua_model"]
    assert {rate for _, rate in made.calls} == {0.5}
    ratio = compressed[0].chunk.metadata["trace"]["compression"]["ratio"]
    assert 0.4 <= ratio <= 0.6
    assert plain[0].chunk.metadata["trace"]["compression"]["ratio"] == 1.0


def test_the_fused_list_is_compressed_once_against_the_question(orchestrator, fake_llmlingua, llm):
    with strict():
        out = _search(orchestrator, QUERIES[0], enable_rag_fusion=True, **LLMLINGUA)
    (made,) = _HalfCompressor.made
    assert len(made.calls) == len(out)  # not once per variation's list


def test_under_evaluation_llmlingua_missing_raises(orchestrator, monkeypatch):
    monkeypatch.setitem(sys.modules, "llmlingua", None)  # import fails
    monkeypatch.setattr(lingua_mod, "_compressors", {})
    with strict(), pytest.raises(lingua_mod.LLMLinguaUnavailable, match="pip install llmlingua"):
        _search(orchestrator, QUERIES[0], **LLMLINGUA)

    from lasagna.utils import degraded

    with degraded.collecting() as stages:
        plain = _search(orchestrator, QUERIES[0])
        served = _search(orchestrator, QUERIES[0], **LLMLINGUA)
    assert "compression" in stages
    assert [r.chunk.content for r in served] == [r.chunk.content for r in plain]


def test_the_query_overlap_filter_keeps_its_name(orchestrator):
    long = (
        "Paris is the capital of France. It lies on the Seine. The city has many museums. "
        "Its river flows to Le Havre. Curie worked there for decades."
    )
    shims = [SimpleNamespace(content=long, chunk_id="c", metadata={})]
    cfg = rag_config.with_query_overrides(
        {"compression_method": "extractive", "compression_ratio": 0.4}
    )
    with search_trace.search_trace() as trace:
        orchestrator._compress_results(shims, "Which river flows through Paris?", cfg)
    assert shims[0].content != long and "compression" not in shims[0].metadata
    assert trace.as_dict()["compression"]["ratio"] < 1.0
    with pytest.raises(ValueError, match="llmlingua2"):
        orchestrator._compress_results(
            shims, "q", rag_config.with_query_overrides({"compression_method": "lingua"})
        )


# ---------------------------------------------------------------- caching of rewrites


def test_seeded_drafts_are_cached_one_entry_per_seed(tmp_path):
    """A sampled HyDE draft is replayed: its seed is in the request's cache key."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from lasagna.utils.llm_cache import LLMCacheSettings, attach_llm_cache, llm_cache_scope

    model = FakeListChatModel(responses=["draft A", "draft B", "draft C", "draft D"])
    attach_llm_cache(model, "stub:model", deterministic=False)
    enh_mod._seeded(model)
    settings = LLMCacheSettings(path=str(tmp_path / "llm.sqlite"))
    messages = [{"role": "user", "content": "Question: q\n\nHypothetical answer:"}]

    with llm_cache_scope(settings, seed=0) as scope:
        first = [model.invoke(messages, seed=s).content for s in (0, 1)]
        again = [model.invoke(messages, seed=s).content for s in (0, 1)]
    assert first == ["draft A", "draft B"] and again == first
    assert (scope.hits, scope.misses) == (2, 2)
