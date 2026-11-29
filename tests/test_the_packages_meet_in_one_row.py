"""The recording, query-time, agentic and ingestion changes meet in one result row.

Each change was tested on its own. These tests run them together: the live
evaluation harness (``experiment._eval_live``) over the real search
orchestrator, with SPLADE, RAG-Fusion, the ensemble reranker, LLMLingua-2 and
CRAG on in one arm. CRAG's own searches go back through the same orchestrator,
as ``RAGBackend().search`` does in a run. Every model is a stub (bag-of-words
embedder, scripted LLMs, scaled cross-encoders, a compressor that keeps every
other word), so nothing is downloaded and no LLM is called.

* One row carries the search's stage counters, the gate's counters and the
  LLM calls of each stage; ingestion statistics stay with the index build.
* The scored list is the same ten parent documents whichever gate or
  compression the arm adds: they change only the final context.
* Query rewrites are cached on disk, readable by many jobs read-only.
* The enrichment cache keys on the model and on the chunk text.
* One switch makes every stage strict.
"""

from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from lasagna.knowledge_evaluation_sdk import experiment as exp
from lasagna.knowledge_evaluation_sdk.benchmarks._base import BenchmarkSample
from lasagna.knowledge_evaluation_sdk.runner import BenchmarkTask
from lasagna.utils.token_usage import record_usage
from tests._recording_stubs import (
    COMMON_OPENING,
    generation_rows,
    harness_fixture,
    retrieval_rows,
)
from tests import test_query_time_levels as qry
from tests.test_query_time_levels import (
    BASE,
    DOCS,
    LLMLINGUA,
    MODEL_A,
    MODEL_B,
    QUERIES,
    SESSION,
    StubLLM,
    StubSplade,
    aug_mod,
    enh_mod,
    hybrid,
    registry,
)

# The query-time tests' fixtures: the real orchestrator over their corpus, the
# two scaled cross-encoders and the LLMLingua-2 stand-in.
orchestrator = qry.orchestrator
cross_encoders = qry.cross_encoders
fake_llmlingua = qry.fake_llmlingua

pytestmark = pytest.mark.skipif(
    not hybrid.BM25_FALLBACK_AVAILABLE, reason="rank_bm25 not installed"
)


@pytest.fixture
def harness(monkeypatch):
    yield from harness_fixture(monkeypatch)


# ---------------------------------------------------------------- stubs


class MeteredRewriter(StubLLM):
    """QRY's scripted rewriter, counted by the usage meter as a provider's model is."""

    model_name = "stub-rewriter"

    def invoke(self, messages, **kw):
        reply = super().invoke(messages, **kw)
        record_usage(
            SimpleNamespace(
                content=reply.content,
                usage_metadata={"input_tokens": 20, "output_tokens": 10},
                response_metadata={"model_name": self.model_name},
            )
        )
        return reply


@pytest.fixture
def rewriter(monkeypatch):
    state = SimpleNamespace(calls=[])

    def get_chat_model(settings, temperature=0.0, max_tokens=None):
        return MeteredRewriter(state.calls, temperature)

    provider = SimpleNamespace(get_chat_model=get_chat_model)
    for mod in (enh_mod, aug_mod):
        monkeypatch.setattr(mod, "get_llm_provider", lambda: provider)
        monkeypatch.setattr(mod, "resolve_model_settings", lambda **k: {"model_name": "stub"})
    return state


#: CRAG's evaluator grades every passage of QUERIES[0] correct and of
#: QUERIES[1] incorrect, so a run takes two of its three actions.
CRAG_GRADES = {QUERIES[0]: "correct", QUERIES[1]: "incorrect"}


class GateAndGenerator:
    """The one chat model the harness and CRAG are given: grades, rewrites, answers."""

    model_name = "stub-generator"

    def __init__(self):
        self.prompts: List[str] = []

    def _reply(self, prompt: Any) -> Any:
        if isinstance(prompt, list):
            text = "\n".join(str(getattr(m, "content", m)) for m in prompt)
        else:
            text = str(prompt)
        self.prompts.append(text)
        question = next((q for q in QUERIES if q in text), "")
        if text.startswith("You are a relevance grader"):
            content = CRAG_GRADES.get(question, "ambiguous")
        elif text.startswith("The passages retrieved for the question below"):
            # Another question the rewriter knows, so the corrective search
            # finds passages the evaluator did not reject.
            content = QUERIES[(QUERIES.index(question) + 2) % len(QUERIES)]
        elif text.startswith(COMMON_OPENING) or text.startswith("Answer the question using"):
            content = "Paris"
        else:
            raise AssertionError("unexpected prompt: " + text[:120])
        message = SimpleNamespace(
            content=content,
            usage_metadata={"input_tokens": 40, "output_tokens": 2},
            response_metadata={"model_name": self.model_name, "system_fingerprint": "fp"},
        )
        record_usage(message)
        return message

    def invoke(self, prompt, **kw):
        return self._reply(prompt)

    async def ainvoke(self, prompt, **kw):
        return self._reply(prompt)


class OrchestratorPipeline:
    """``KnowledgePipeline.query`` over the real orchestrator: the arm's settings as
    per-query overrides, and the ensemble reranker when the arm names its members."""

    #: Settings the harness may change per track, passed on as the arm's.
    PASSED = set(BASE) | {
        "sparse_method",
        "enable_rag_fusion",
        "rag_fusion_n_queries",
        "reranker_model",
        "ensemble_reranker_models",
        "ensemble_reranker_weights",
        "ensemble_reranker_fusion",
        "compression_method",
        "compression_ratio",
        "llmlingua_model",
        "enable_speculative_rag",
        "speculative_n_drafts",
        "agentic_pipeline",
    }

    def __init__(self, orchestrator):
        self.o = orchestrator
        self._config: Dict[str, Any] = {}
        self._component_names: Dict[str, str] = {}
        self._instances: Dict[str, Any] = {}
        self.calls: List[Dict[str, Any]] = []

    def query(self, question, top_k, session_id, config):
        level = {k: v for k, v in config.items() if k in self.PASSED}
        self.calls.append({"top_k": top_k, **level})
        extra = {}
        if level.get("ensemble_reranker_models"):
            extra["_reranker_override"] = registry.get("reranker", "ensemble")
        return self.o.search(
            question, SESSION, top_k=top_k, query_config_overrides={**BASE, **level}, **extra
        )


def run_arm(harness, monkeypatch, orchestrator, overrides, tracks, questions=QUERIES[:2]):
    """One arm through ``_eval_live`` over the orchestrator; returns (result, pipeline)."""
    from lasagna.api import rag_backend
    from lasagna.core import pipeline as pipeline_mod

    pipe = OrchestratorPipeline(orchestrator)
    harness.corpus_to_valid = {doc: doc for doc in DOCS}
    harness.generator = GateAndGenerator()
    monkeypatch.setattr(
        pipeline_mod.KnowledgePipeline, "from_profile", classmethod(lambda cls, p: pipe)
    )
    # The loop's searches: the pipeline's own search, as in a run.
    monkeypatch.setattr(rag_backend, "RAGBackend", lambda: orchestrator)
    # The fixture indexed BM25 already, so the harness's prebuild is skipped.
    monkeypatch.setattr(
        rag_backend,
        "get_rag_backend",
        lambda: SimpleNamespace(
            embedding_manager=SimpleNamespace(model_name="bow", dimension=512),
            hybrid_searcher=SimpleNamespace(_legacy_native_serves=lambda *a: True),
        ),
    )
    samples = [
        BenchmarkSample(
            query_id=f"q{i}",
            question=q,
            expected_docs={"seine": 1},
            ground_truth="Paris",
        )
        for i, q in enumerate(questions)
    ]
    task = BenchmarkTask(
        benchmark_name="smoke",
        config_name="arm",
        run_index=0,
        seed=42,
        mode="live",
        config_overrides={"generation_fixed_context": True, **overrides},
        tracks=tuple(tracks),
    )
    return asyncio.run(exp._eval_live(task, samples)), pipe


SPLADE = {"enable_hybrid_search": True, "sparse_method": "splade"}
FUSION = {"enable_rag_fusion": True}
ENSEMBLE = {
    "enable_reranking": True,
    "reranker_model": MODEL_A,
    "ensemble_reranker_models": [MODEL_A, MODEL_B],
    "ensemble_reranker_weights": [0.5, 0.5],
    "ensemble_reranker_fusion": "rrf",
}
CRAG = {"enable_crag": True, "use_agentic_rag": False}
EVERYTHING = {**SPLADE, **FUSION, **ENSEMBLE, **LLMLINGUA, **CRAG}


@pytest.fixture
def splade(monkeypatch):
    stub = StubSplade()
    monkeypatch.setattr(hybrid, "_get_splade_encoder", lambda name=None: stub)
    return stub


# ---------------------------------------------------------------- (a) one row


def test_one_row_carries_the_search_the_gate_and_the_llm_calls_of_each_stage(
    harness, monkeypatch, orchestrator, splade, cross_encoders, fake_llmlingua, rewriter
):
    result, _ = run_arm(harness, monkeypatch, orchestrator, EVERYTHING, ("generation",))
    assert result.error is None, result.error
    rows = generation_rows(result)
    assert len(rows) == 2
    for row in rows:
        t = row["_trace"]
        # Query time (QRY): hybrid SPLADE, RAG-Fusion, the ensemble, LLMLingua-2.
        assert t["sparse.hits"] > 0
        assert t["n_search_queries"] >= 2
        assert t["llm_calls.query_enhancer"] >= 1
        assert t["query_rewrites"] >= 1
        assert t["rerank.models_called"] == 2
        assert t["rerank.models"] == sorted([MODEL_A, MODEL_B])
        assert t["rerank.mmr_applied"] == 0
        assert 0.3 <= t["compression.ratio"] <= 0.7
        # The gate (AGT).
        assert t["gate.level"] == "crag"
        assert t["gate.crag_evaluations"] >= 1
        assert t["llm_calls.gate"] == t["gate.llm_calls"] > 0
        assert t["gate.failed_open"] == 0
        # The LLM calls of each stage (REC's meter, by the stage that made them).
        usage = row["_stage_usage"]
        assert usage["query_enhancer"]["llm_calls"] >= 1
        assert usage["crag"]["llm_calls"] == t["gate.llm_calls"]
        assert t["llm_calls.crag"] == t["gate.llm_calls"]
        assert usage["generation_common"]["llm_calls"] == 1
        # The scored list's distinct parents are a retrieval-row counter only.
        assert t["distinct_parent_docs"] is None
        # Ingestion statistics belong to the index build, never to a row.
        assert not any(k.startswith(("contextual_", "raptor_")) for k in t)
    # SPLADE expands queries beyond their own words, on average.
    assert sum(r["_trace"]["sparse.expansion_terms"] for r in rows) > 0
    # Two of CRAG's three actions across the run's queries.
    assert {r["_trace"]["gate.crag_action"] for r in rows} == {"correct", "incorrect"}
    # The ingest stats stay on the task, with the corpus.
    assert "ingest_stats" not in rows[0]


# ---------------------------------------------------------------- (b) scored list


@pytest.mark.parametrize(
    "first_stage",
    [
        pytest.param({"enable_mmr": True, "mmr_lambda": 0.5}, id="mmr"),
        pytest.param(ENSEMBLE, id="ensemble"),
        pytest.param(FUSION, id="fusion"),
    ],
)
def test_the_scored_list_is_ten_parents_whatever_gate_or_compression_follows(
    harness,
    monkeypatch,
    orchestrator,
    cross_encoders,
    fake_llmlingua,
    rewriter,
    first_stage,
):
    after = {
        "none": {},
        "crag": CRAG,
        "self_rag": {"use_agentic_rag": True, "agentic_pipeline": "self_rag"},
        "speculative": {"enable_speculative_rag": True, "use_agentic_rag": False},
        "llmlingua2": LLMLINGUA,
    }
    scored = {}
    for name, gate in after.items():
        result, pipe = run_arm(
            harness, monkeypatch, orchestrator, {**first_stage, **gate}, ("retrieval",)
        )
        assert result.error is None, (name, result.error)
        rows = retrieval_rows(result)
        for row in rows:
            assert row["scored_list_len"] == 10
            assert len(set(row["_retrieved_ids"])) == 10
            assert row["_trace"]["distinct_parent_docs"] == 10
            assert row["_trace"]["llm_calls.gate"] == 0
            assert row["_trace"]["compression.ratio"] == 1.0
        # The list is scored before the gate and the compression: both are off
        # in every call the retrieval track makes.
        for call in pipe.calls:
            assert call["enable_crag"] is False
            assert call["enable_context_compression"] is False
            assert call["use_agentic_rag"] is False
        scored[name] = [row["_retrieved_ids"] for row in rows]
    assert all(lists == scored["none"] for lists in scored.values()), scored


def test_compression_and_the_gate_change_only_the_final_context(
    harness, monkeypatch, orchestrator, fake_llmlingua, rewriter
):
    plain, _ = run_arm(harness, monkeypatch, orchestrator, {}, ("retrieval", "generation"))
    squeezed, _ = run_arm(
        harness, monkeypatch, orchestrator, LLMLINGUA, ("retrieval", "generation")
    )
    gated, _ = run_arm(harness, monkeypatch, orchestrator, CRAG, ("retrieval", "generation"))
    ids = [[r["_retrieved_ids"] for r in retrieval_rows(x)] for x in (plain, squeezed, gated)]
    assert ids[0] == ids[1] == ids[2]

    def final(result):
        return [[c["text"] for c in r["_final_context"]] for r in generation_rows(result)]

    for base, short in zip(final(plain), final(squeezed)):
        assert len(base) == len(short) == 5
        assert sum(len(t.split()) for t in short) < sum(len(t.split()) for t in base)
    # CRAG graded and read five passages, the count every other arm reads.
    for row in generation_rows(gated):
        assert 1 <= row["final_context_n"] <= 5
        assert row["_trace"]["gate.crag_evaluations"] == 5


# ---------------------------------------------------------------- (c) rewrite cache


def _cached_rows(path):
    with sqlite3.connect(str(path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM enrichment").fetchone()[0]


def _hyde(orchestrator, cache_dir, mode, query=QUERIES[0]):
    from lasagna.core.strict import strict
    from tests.test_query_time_levels import _search

    with strict():
        out = _search(
            orchestrator,
            query,
            enable_hyde=True,
            hyde_n_docs=3,
            hyde_embedding_strategy="average",
            hyde_temperature=0.7,
            query_rewrite_cache_dir=str(cache_dir),
            query_rewrite_cache_mode=mode,
        )
    return out[0].chunk.metadata["trace"]


def test_query_rewrites_are_written_once_and_read_by_read_only_jobs(
    orchestrator, rewriter, tmp_path
):
    from lasagna.processing.enrichment_cache import EnrichmentCacheMiss
    from lasagna.retrieval.enhancement import rewrite_cache

    rewrite_cache._STORES.clear()
    warm = _hyde(orchestrator, tmp_path, "readwrite")
    assert warm["llm_calls"]["query_enhancer"] == 3
    assert warm["hyde"]["distinct_drafts"] == 3
    # Three drafts, three seeds, three entries.
    assert _cached_rows(tmp_path / rewrite_cache.FILENAME) == 3
    seeds = sorted(kw.get("seed") for _, _, kw, _ in rewriter.calls)
    assert seeds == [0, 1, 2]

    # Another job, on a copy, read-only: the same three drafts, no LLM call.
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / rewrite_cache.FILENAME).write_bytes((tmp_path / rewrite_cache.FILENAME).read_bytes())
    before = len(rewriter.calls)
    for mode in ("readonly", "frozen"):
        rewrite_cache._STORES.clear()
        again = _hyde(orchestrator, shared, mode)
        assert again.get("llm_calls", {}).get("query_enhancer", 0) == 0
        assert again["rewrite_cache"]["hits"] == 3
        assert again["query_rewrites"] == 3
        assert again["hyde"]["distinct_drafts"] == 3
    assert len(rewriter.calls) == before
    # The read-only modes never write; frozen refuses what it does not hold
    # (HyDE, strict, reports the drafts it could not get).
    rewrite_cache._STORES.clear()
    with pytest.raises((EnrichmentCacheMiss, RuntimeError)):
        _hyde(orchestrator, shared, "frozen", query=QUERIES[1])
    assert _cached_rows(shared / rewrite_cache.FILENAME) == 3
    rewrite_cache._STORES.clear()


def test_the_rewrite_key_names_the_model_the_seed_and_the_prompt():
    from lasagna.retrieval.enhancement.rewrite_cache import key_for

    llm = SimpleNamespace(model_name="m1", temperature=0.7, max_tokens=200)
    msgs = [{"role": "user", "content": "Write a passage answering: q?"}]
    base = key_for(llm, msgs, seed=0)
    assert key_for(llm, msgs, seed=0) == base
    assert key_for(llm, msgs, seed=1) != base
    assert key_for(SimpleNamespace(model_name="m2", temperature=0.7), msgs, seed=0) != base
    assert key_for(llm, [{"role": "user", "content": "Other: q?"}], seed=0) != base
    with pytest.raises(ValueError, match="names"):
        key_for(SimpleNamespace(), msgs)


# ---------------------------------------------------------------- (d) enrichment key


def test_the_enrichment_key_changes_with_the_model_and_the_chunking(tmp_path):
    """The model is in the key; the chunking is in it through the chunk text in the prompt."""
    from lasagna.processing.contextual import ContextualEnricher
    from lasagna.processing.enrichment_cache import EnrichmentCache

    document = " ".join(f"Sentence {i} about the river Seine and Paris." for i in range(60))
    store = EnrichmentCache(str(tmp_path))

    class Model:
        def __init__(self, name):
            self.model_name, self.temperature, self.calls = name, 0.0, 0

        def invoke(self, prompt):
            self.calls += 1
            return SimpleNamespace(content="A passage about the Seine.")

    def keys(model, size):
        chunks = [document[i : i + size] for i in range(0, len(document), size)]
        enricher = ContextualEnricher(llm_provider=model, store=store, strict=True)
        return {enricher._store_key(enricher._prompt(document, c)) for c in chunks}

    a = Model("gen-a")
    k_a800 = keys(a, 800)
    assert keys(Model("gen-a"), 800) == k_a800  # same model, same chunks: same entries
    assert not keys(Model("gen-b"), 800) & k_a800  # another generator: other entries
    assert not keys(a, 500) & k_a800  # another chunk size: other entries


def test_the_corpus_key_names_the_enrichment_model(monkeypatch):
    """Two runs whose contexts were written by different generators never share a corpus."""
    from lasagna.knowledge_evaluation_sdk import cost

    def key(model):
        monkeypatch.setattr(cost, "generator_model_name", lambda: model)
        task = BenchmarkTask(
            benchmark_name="smoke",
            config_name="arm",
            run_index=0,
            config_overrides={"enable_contextual_retrieval": True, "chunk_size": 800},
        )
        return exp._corpus_cache_key(task)

    assert key("gen-a") != key("gen-b")
    monkeypatch.setattr(cost, "generator_model_name", lambda: "gen-a")
    fixed = BenchmarkTask(
        benchmark_name="smoke",
        config_name="arm",
        run_index=0,
        config_overrides={"enable_contextual_retrieval": True, "chunk_size": 500},
    )
    assert exp._corpus_cache_key(fixed) != key("gen-a")


# ---------------------------------------------------------------- (f) one strict switch


def test_one_variable_makes_every_stage_strict(monkeypatch):
    from lasagna.core import strict as strict_mod

    monkeypatch.delenv(strict_mod.STRICT_ENV, raising=False)
    assert strict_mod.strict_stages() is False
    with strict_mod.strict():  # the harness's switch, unchanged
        assert strict_mod.strict_stages() is True
    monkeypatch.setenv(strict_mod.STRICT_ENV, "true")
    assert strict_mod.strict_stages() is True
    # A thread started without the harness's context is strict too.
    import threading

    seen = []
    t = threading.Thread(target=lambda: seen.append(strict_mod.strict_stages()))
    t.start()
    t.join()
    assert seen == [True]
    monkeypatch.setenv(strict_mod.STRICT_ENV, "maybe")
    with pytest.raises(ValueError, match=strict_mod.STRICT_ENV):
        strict_mod.strict_stages()


def test_under_the_switch_a_level_that_cannot_run_raises(monkeypatch, orchestrator, splade):
    """SPLADE with no encoder, outside any harness: the variable alone makes it raise."""
    from lasagna.core import strict as strict_mod
    from tests.test_query_time_levels import _search

    def broken(name=None):
        raise RuntimeError("SPLADE weights not cached")

    monkeypatch.setattr(hybrid, "_get_splade_encoder", broken)
    monkeypatch.setenv(strict_mod.STRICT_ENV, "1")
    with pytest.raises(Exception, match="SPLADE|splade"):
        _search(orchestrator, QUERIES[0], **SPLADE)


# ---------------------------------------------------------------- (e) one limiter


def test_every_stage_model_the_provider_builds_books_the_shared_limiter(monkeypatch):
    """Enricher, RAPTOR, query rewrites, HyDE, the loops' gates, the drafter, the
    verifier and the generator all get their model from the provider, which gives
    every model the usage callback that books the shared limiter. The copies the
    loops (another temperature) and the harness (an API seed) make keep it."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    import lasagna.providers as providers
    from lasagna.agentic.loops._base import llm_with_temperature
    from lasagna.core import rate_limiter
    from lasagna.knowledge_evaluation_sdk.recording import with_api_seed
    from lasagna.processing.chunker.llm_chunkers import _chat_model
    from lasagna.providers.llm_provider import SimpleLLMProvider

    monkeypatch.setattr(
        SimpleLLMProvider,
        "_build_chat_model",
        lambda self, settings, temperature=None, max_tokens=None: FakeListChatModel(
            responses=["ok"] * 10
        ),
    )
    monkeypatch.setattr(SimpleLLMProvider, "_resolve_model", lambda self, s: ("openai", "m"))
    provider = SimpleLLMProvider()
    monkeypatch.setattr(providers, "get_llm_provider", lambda: provider)
    limiter = rate_limiter.LLMCallLimiter(requests_per_minute=60_000)
    rate_limiter.configure_llm_limiter(limiter)
    try:
        models = {
            "contextual enricher and RAPTOR (_chat_model)": _chat_model("enrichment", None, 64),
            "query rewrites and HyDE (get_chat_model)": provider.get_chat_model(
                {"model_name": "m", "max_tokens": 64}, temperature=0.7
            ),
            "generator, drafter, verifier (get_llm)": provider.get_llm(),
            "a loop's gate at its temperature": llm_with_temperature(provider.get_llm(), 0.3),
            "the generator with the API seed": with_api_seed(provider.get_llm(), 7),
        }
        for name, model in models.items():
            before = limiter.stats["calls"]
            model.invoke("hello")
            assert limiter.stats["calls"] == before + 1, name
    finally:
        rate_limiter.configure_llm_limiter(None)
