"""A provider's content-filter refusal is recorded as data: never retried, never a crash.

Azure-hosted models refuse a small share of medical, financial and debate
text. A refusal is a deterministic property of the model and the input, so
every layer records it and moves on:

* enrichment keeps the chunk without a context (or leaves a RAPTOR summary
  out), caches the refusal for frozen readers, counts it, and fails the build
  only above ``RAG_ENRICHMENT_MAX_REFUSED_SHARE`` (0.02);
* a refused query rewrite is cached as refused and the search uses the query;
* a refused gate call fails closed (the passage does not pass, the draft is
  not verified) and the sample continues;
* a refused answer is an empty answer flagged ``answer_refused<suffix>``,
  scored as an abstention on an answerable question, never judged;
* a refused judgement is ``judge_refused<suffix>``, never judged again.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage

from lasagna.core.rate_limiter import (
    ContentFilterRefusal,
    is_content_filter_refusal,
    is_retryable,
    raise_if_filtered,
)
from lasagna.core.strict import strict

MESSAGE = (
    "litellm.ContentPolicyViolationError: AzureException - The response was filtered due to "
    "the prompt triggering Azure OpenAI's content management policy"
)


def refusal() -> openai.BadRequestError:
    request = httpx.Request("POST", "https://proxy/v1/chat/completions")
    body = {"error": {"message": MESSAGE, "code": "content_filter"}}
    response = httpx.Response(400, request=request, json=body)
    return openai.BadRequestError(
        f"Error code: 400 - {MESSAGE}", response=response, body=body["error"]
    )


# ---------------------------------------------------------------------------
# The classifier and the transport
# ---------------------------------------------------------------------------


def test_the_classifier_knows_a_refusal_and_nothing_retries_it():
    assert is_content_filter_refusal(refusal()) and not is_retryable(refusal())
    try:
        try:
            raise refusal()
        except Exception as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert is_content_filter_refusal(outer)
    request = httpx.Request("POST", "https://proxy/v1")
    plain = openai.BadRequestError(
        "Error code: 400 - bad param", response=httpx.Response(400, request=request), body={}
    )
    assert not is_content_filter_refusal(plain)
    limited = openai.RateLimitError(
        "content_filter busy", response=httpx.Response(429, request=request), body={}
    )
    assert not is_content_filter_refusal(limited)
    assert is_content_filter_refusal(ContentFilterRefusal("x"))
    with pytest.raises(ContentFilterRefusal):
        raise_if_filtered(
            AIMessage(content="", response_metadata={"finish_reason": "content_filter"})
        )
    ok = AIMessage(content="fine", response_metadata={"finish_reason": "stop"})
    assert raise_if_filtered(ok) is ok


def test_the_transport_tells_a_refusal_from_an_annotated_reply():
    from lasagna.core.llm_transport import _refused

    assert _refused(400, json.dumps({"error": {"message": MESSAGE}}))
    assert not _refused(400, json.dumps({"error": {"message": "max_tokens too large"}}))
    assert _refused(200, json.dumps({"choices": [{"finish_reason": "content_filter"}]}))
    # Azure annotates ordinary replies with content_filter_results: no refusal.
    assert not _refused(
        200, json.dumps({"choices": [{"finish_reason": "stop", "content_filter_results": {}}]})
    )


# ---------------------------------------------------------------------------
# Enrichment
# ---------------------------------------------------------------------------


class Refusing:
    """A chat model that refuses any prompt naming FORBIDDEN and answers the rest."""

    model_name = "stub-azure"
    temperature = 0.0
    max_tokens = 64

    def __init__(self):
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        text = str(prompt)
        tail = text.rsplit("CHUNK", 1)[-1] if "CHUNK" in text else text
        if "FORBIDDEN" in tail or ("CHUNK" not in text and "FORBIDDEN" in text):
            raise refusal()
        return SimpleNamespace(content="a context", response_metadata={"finish_reason": "stop"})


def _config(tmp_path, mode="readwrite"):
    return SimpleNamespace(
        contextual_max_document_chars=50_000,
        enrichment_cache_dir=str(tmp_path),
        enrichment_cache_mode=mode,
    )


def test_a_refused_chunk_is_kept_without_context_cached_and_counted(tmp_path, monkeypatch):
    from lasagna.processing import enrichment_cache
    from lasagna.processing.enrichment import IngestEnrichment

    monkeypatch.setenv("RAG_ENRICHMENT_MAX_REFUSED_SHARE", "0.5")
    enrichment_cache._CACHES.clear()
    chunks = ["CHUNK one about rivers.", "CHUNK two FORBIDDEN text.", "CHUNK three about rivers."]
    llm = Refusing()
    first = IngestEnrichment(_config(tmp_path), llm=llm, strict=True)
    out = first.contextualize("doc_a", " ".join(chunks), chunks)
    assert [c for _, c in out] == ["a context", "", "a context"]
    assert out[1][0] == chunks[1]  # the chunk alone, as indexed text
    r = first.refusals()
    assert (
        r["refused_chunks"] == ["doc_a#1"]
        and r["requests"] == 3
        and r["refused_share"] == pytest.approx(1 / 3)
    )
    first.check_refusals()  # within the 0.5 allowed here
    assert first.summary()["content_filter"]["refused"] == 1

    # A frozen reader gets the same outcome from the cache, with no call and no miss.
    enrichment_cache._CACHES.clear()
    frozen = IngestEnrichment(_config(tmp_path, "frozen"), llm=Refusing(), strict=True)
    again = frozen.contextualize("doc_a", " ".join(chunks), chunks)
    assert [c for _, c in again] == ["a context", "", "a context"]
    assert frozen.refusals()["refused_chunks"] == ["doc_a#1"]
    assert frozen._enricher.llm_calls == 0 and frozen.store.misses == 0


def test_more_refusals_than_allowed_fail_the_build(tmp_path, monkeypatch):
    from lasagna.processing import enrichment_cache
    from lasagna.processing.enrichment import EnrichmentFailed, IngestEnrichment

    monkeypatch.delenv("RAG_ENRICHMENT_MAX_REFUSED_SHARE", raising=False)  # 0.02
    enrichment_cache._CACHES.clear()
    chunks = [f"CHUNK {i} rivers." for i in range(9)] + ["CHUNK FORBIDDEN."]
    enrichment = IngestEnrichment(_config(tmp_path), llm=Refusing(), strict=True)
    enrichment.contextualize("d", " ".join(chunks), chunks)
    with pytest.raises(EnrichmentFailed, match="refused 1 of 10"):
        enrichment.check_refusals()


def test_any_other_error_still_raises_under_strict(tmp_path):
    from lasagna.processing import enrichment_cache
    from lasagna.processing.enrichment import EnrichmentFailed, IngestEnrichment

    class Down(Refusing):
        def invoke(self, prompt):
            raise ConnectionError("the endpoint is down")

    enrichment_cache._CACHES.clear()
    with pytest.raises(EnrichmentFailed, match="ConnectionError"):
        IngestEnrichment(_config(tmp_path), llm=Down(), strict=True).contextualize(
            "d", "doc", ["CHUNK x"]
        )


def test_a_refused_raptor_summary_leaves_its_node_out():
    import numpy as np

    from lasagna.retrieval.raptor import RaptorTreeBuilder

    class Embedder:
        def encode_documents_batch(self, texts, show_progress=False):
            return [self.encode_document(t) for t in texts]

        def encode_document(self, text, use_cache=False):
            v = np.random.default_rng(abs(hash(text)) % (2**32)).normal(size=4)
            return v / np.linalg.norm(v)

    builder = RaptorTreeBuilder(
        embedding_manager=Embedder(),
        llm_provider=Refusing(),
        max_cluster_size=2,
        max_levels=1,
        strict=True,
    )
    texts = ["FORBIDDEN passage", "FORBIDDEN other"] + [f"passage {i} on rivers" for i in range(6)]
    tree = builder.build(texts=texts)
    summaries = [n for n in tree.all_nodes() if n.level == 1]
    assert (
        builder.refused_levels
        and len(summaries) + len(builder.refused_levels) == builder.summary_requests
    )


class _Embedder:
    def encode_documents_batch(self, texts, show_progress=False):
        return [self.encode_document(t) for t in texts]

    def encode_document(self, text, use_cache=False):
        import numpy as np

        v = np.random.default_rng(abs(hash(text)) % (2**32)).normal(size=4)
        return v / np.linalg.norm(v)


def test_a_document_whose_summaries_were_all_refused_keeps_its_leaves(tmp_path):
    from lasagna.processing import enrichment_cache
    from lasagna.processing.enrichment import IngestEnrichment

    enrichment_cache._CACHES.clear()
    config = SimpleNamespace(
        **vars(_config(tmp_path)), raptor_max_cluster_size=10, raptor_max_levels=2
    )
    llm = Refusing()
    enrichment = IngestEnrichment(config, raptor_llm=llm, strict=True)
    chunks = [f"FORBIDDEN passage {i}" for i in range(4)]
    assert enrichment.raptor_nodes("doc_r", chunks, _Embedder()) == []
    r = enrichment.refusals()
    assert r["refused_summaries"] and all(
        s.startswith("doc_r@level") for s in r["refused_summaries"]
    )
    s = enrichment.summary()
    assert s["raptor_refused_documents"] == ["doc_r"] and s["raptor_failed_documents"] == []
    assert s["raptor_trees"] == 0


def test_a_tree_with_no_summary_and_no_refusal_still_fails(tmp_path, monkeypatch):
    from lasagna.processing import enrichment_cache
    from lasagna.processing.enrichment import EnrichmentFailed, IngestEnrichment
    from lasagna.retrieval.raptor import RaptorTreeBuilder

    enrichment_cache._CACHES.clear()
    monkeypatch.setattr(
        RaptorTreeBuilder,
        "build",
        lambda self, texts, embeddings=None: SimpleNamespace(all_nodes=lambda: []),
    )
    enrichment = IngestEnrichment(_config(tmp_path), raptor_llm=Refusing(), strict=True)
    with pytest.raises(EnrichmentFailed, match="no summary node was written for 3 chunks"):
        enrichment.raptor_nodes("doc_e", ["a", "b", "c"], _Embedder())


# ---------------------------------------------------------------------------
# Query rewrites
# ---------------------------------------------------------------------------


def test_a_refused_rewrite_is_cached_as_refused_and_raised_as_a_refusal(tmp_path):
    from lasagna.retrieval import trace as search_trace
    from lasagna.retrieval.enhancement import rewrite_cache

    class Model:
        model_name = "stub-rewriter"
        temperature = 0.0

    def refuse():
        raise refusal()

    rewrite_cache._STORES.clear()
    rewrite_cache.bind(
        SimpleNamespace(query_rewrite_cache_dir=str(tmp_path), query_rewrite_cache_mode="readwrite")
    )
    messages = [{"role": "user", "content": "rewrite: a hard question"}]
    with search_trace.search_trace() as t, pytest.raises(ContentFilterRefusal):
        rewrite_cache.invoke(Model(), messages, refuse)
    assert t.get("rewrite.refused") == 1
    with search_trace.search_trace() as t2, pytest.raises(ContentFilterRefusal, match="cached"):
        rewrite_cache.invoke(Model(), messages, lambda: 1 / 0)  # served from the cache, no call
    assert t2.get("rewrite.refused") == 1 and t2.get("rewrite_cache.served_llm_calls") == 1


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


class ScriptedRefusals:
    """A loop model: refuses prompts naming FORBIDDEN, grades 'correct', answers 'Paris'."""

    model_name = "stub-gate"
    temperature = 0.0

    async def ainvoke(self, messages, stop=None, **kw):
        prompt = messages[-1].content if isinstance(messages, list) else str(messages)
        if "FORBIDDEN" in prompt:
            raise refusal()
        if prompt.startswith("You are a relevance grader"):
            return AIMessage(content="correct")
        return AIMessage(content="Paris")

    def bind(self, **kw):
        return self


async def test_crag_fails_a_refused_grade_closed_and_continues(monkeypatch):
    from lasagna.agentic.loops.crag import CRAGPipeline
    from tests._loop_stubs import hit, install_backend, pipeline_input

    q = "Where is the Seine?"
    install_backend(
        monkeypatch, {q: [hit("a", "FORBIDDEN text"), hit("b", "The Seine is in Paris.")]}
    )

    class RefusesTheGrade(ScriptedRefusals):
        async def ainvoke(self, messages, stop=None, **kw):
            prompt = messages[-1].content
            if prompt.startswith("You are a relevance grader") and "FORBIDDEN" in prompt:
                raise refusal()
            if prompt.startswith("You are a relevance grader"):
                return AIMessage(content="correct")
            return AIMessage(content="Paris")  # the answer reads both passages

    with strict():
        result = await CRAGPipeline().run(pipeline_input(q, RefusesTheGrade(), top_k=2))
    trace = result.metrics.loop_trace
    assert trace["crag_grades"] == ["incorrect", "correct"] and trace["crag_action"] == "correct"
    assert (
        trace["counters"]["gate.refused_calls"] == 1
        and trace["counters"]["gate.answer_refused"] == 0
    )
    assert result.agent_summary == "Paris"


async def test_crag_with_its_answer_refused_has_no_answer_and_says_why(monkeypatch):
    from lasagna.agentic.loops.crag import CRAGPipeline
    from tests._loop_stubs import hit, install_backend, pipeline_input

    q = "FORBIDDEN question?"
    install_backend(monkeypatch, {q: [hit("b", "The Seine is in Paris.")]})

    class GradesFine(ScriptedRefusals):
        async def ainvoke(self, messages, stop=None, **kw):
            prompt = messages[-1].content
            if prompt.startswith("You are a relevance grader"):
                return AIMessage(content="correct")
            return await super().ainvoke(messages, stop, **kw)

    with strict():
        result = await CRAGPipeline().run(pipeline_input(q, GradesFine(), top_k=1))
    counters = result.metrics.loop_trace["counters"]
    assert result.agent_summary == "" and counters["gate.answer_refused"] == 1


async def test_speculative_drafts_refused_leave_no_verified_draft_without_raising():
    from lasagna.agentic.speculative_rag import SpeculativeRAG

    arm = {"enable_speculative_rag": True, "use_agentic_rag": False, "speculative_n_drafts": 2}
    with strict():
        result = await SpeculativeRAG.from_config(arm, ScriptedRefusals()).run(
            "FORBIDDEN?", ["p1", "p2", "p3"]
        )
    assert (
        result.answer == ""
        and result.answer_refused
        and result.trace["counters"]["gate.answer_refused"] == 1
    )


# ---------------------------------------------------------------------------
# Answers and judges in the harness
# ---------------------------------------------------------------------------


@pytest.fixture
def harness(monkeypatch):
    from tests._recording_stubs import harness_fixture

    yield from harness_fixture(monkeypatch)


def test_a_refused_answer_is_data_scored_as_an_abstention(harness):
    from tests._recording_stubs import corpus, generation_rows, sample

    gen = harness.generator
    original = gen._reply

    def reply(prompt):
        if "question 1?" in str(prompt):
            gen.prompts.append(str(prompt))
            raise refusal()
        return original(prompt)

    gen._reply = reply
    gen.common = "tardigrade"
    result = harness.run(corpus(12, 1), [sample(0), sample(1)])
    assert result.error is None, result.error
    rows = {r["_sample_id"]: r for r in generation_rows(result)}
    bad, good = rows["q1"], rows["q0"]
    for sfx in ("_pipeline", "_common"):
        assert bad[f"answer_refused{sfx}"] == 1.0 and bad[f"answer_failed{sfx}"] == 0.0
        assert bad[f"correct{sfx}"] == 0.0 and bad[f"faithfulness_abst0{sfx}"] == 0.0
        assert f"faithfulness{sfx}" not in bad and bad[f"abstained{sfx}"] == 0.0
        assert good[f"answer_refused{sfx}"] == 0.0 and good[f"faithfulness{sfx}"] == 1.0
    assert result.metrics["answers_refused_pipeline"] == 1.0
    assert result.metrics["generations_failed_pipeline"] == 0.0
    from tests._recording_stubs import Judge

    assert all("" not in j["answers"] for j in Judge.judged)  # a refused answer is never judged


def test_a_refused_judgement_is_its_own_lost_score_and_not_judged_again(harness, monkeypatch):
    from lasagna.core import llm_transport
    from tests._recording_stubs import Judge, corpus, exp_ragas, generation_rows, sample

    calls = []

    class RefusingJudge(Judge):
        def evaluate_detailed(self, questions, answers, contexts, ground_truths=None, **kw):
            calls.append(list(questions))
            rows = []
            for q in questions:
                if q == "question 1?":
                    seen = llm_transport._REFUSALS.get()
                    if seen is not None:
                        seen.append("judge-model")  # what the gated transport records
                    rows.append({"faithfulness": float("nan")})
                else:
                    rows.append({"faithfulness": 1.0})
            return exp_ragas.DetailedEvalResult(aggregate={"faithfulness": 1.0}, per_sample=rows)

    monkeypatch.setattr(exp_ragas, "RAGASEvaluator", RefusingJudge)
    harness.generator.common = "tardigrade"
    result = harness.run(
        corpus(12, 1),
        [sample(0), sample(1)],
        overrides={"judge_metrics": ["faithfulness"], "judge_retries": 2},
    )
    rows = {r["_sample_id"]: r for r in generation_rows(result)}
    assert rows["q1"]["judge_refused_pipeline"] == 1.0
    assert "judge_score_missing_pipeline" not in rows["q1"]
    assert math.isnan(rows["q1"].get("faithfulness_pipeline", math.nan))
    assert calls == [
        ["question 0?", "question 1?"],
        ["question 1?"],
    ]  # one re-judge, then never again
    assert result.metrics["judge_refusals_pipeline"] == 1.0


# ---------------------------------------------------------------------------
# Empty answers: none asked for on an empty final context, or empty twice
# ---------------------------------------------------------------------------


def test_an_empty_final_context_asks_for_no_answer_and_scores_an_abstention(harness):
    """A gate that kept no passage: the common answer is not requested, and the
    empty answers are abstentions, not failed generations."""
    from lasagna.knowledge_evaluation_sdk import recording
    from tests._recording_stubs import Judge, corpus, generation_rows, sample

    def meta(question, config):
        return {recording.META_FINAL_CONTEXT: []} if "question 1?" in question else {}

    gen = harness.generator
    gen.common = "tardigrade"
    result = harness.run(corpus(12, 1), [sample(0), sample(1)], meta=meta)
    assert result.error is None, result.error
    rows = {r["_sample_id"]: r for r in generation_rows(result)}
    empty, full = rows["q1"], rows["q0"]
    assert not any("question 1?" in p for p in gen.prompts)  # no answer asked for
    for sfx in ("_pipeline", "_common"):
        assert empty[f"answer_skipped_empty_context{sfx}"] == 1.0
        assert empty[f"answer_failed{sfx}"] == 0.0 and empty[f"abstained{sfx}"] == 1.0
        assert empty[f"correct{sfx}"] == 0.0 and empty[f"faithfulness_abst0{sfx}"] == 0.0
        assert empty[f"claim_count{sfx}"] == 0.0 and empty[f"contains_answer{sfx}"] == 0.0
        assert f"faithfulness{sfx}" not in empty
        assert full[f"answer_skipped_empty_context{sfx}"] == 0.0
        assert result.metrics[f"answers_skipped_empty_context{sfx}"] == 1.0
        assert result.metrics[f"generations_failed{sfx}"] == 0.0
    assert all("" not in j["answers"] for j in Judge.judged)  # never judged


def test_an_empty_answer_is_asked_once_more_and_if_still_empty_scored_and_flagged(harness):
    from tests._recording_stubs import corpus, generation_rows, sample

    gen = harness.generator
    original = gen._reply
    empties = {"left": 1}

    def reply(prompt):
        message = original(prompt)
        if "question 1?" in str(prompt) and empties["left"] > 0:
            empties["left"] -= 1
            message.content = ""  # empty once: the retry answers
        if "question 2?" in str(prompt):
            message.content = ""  # empty every time: failed
        return message

    gen._reply = reply
    gen.common = "tardigrade"
    result = harness.run(corpus(12, 1), [sample(0), sample(1), sample(2)])
    rows = {r["_sample_id"]: r for r in generation_rows(result)}
    once, twice = rows["q1"], rows["q2"]
    assert once["answer_empty_retried_pipeline"] == 1.0 and once["answer_failed_pipeline"] == 0.0
    assert once["_answer_pipeline"] == "tardigrade" and once["answer_empty_retried_common"] == 0.0
    # The arm's prompt is the common prompt here, so its answer is the common one too:
    # asked twice, both empty.
    assert twice["_answer_common_reused"] is True
    assert sum("question 2?" in p for p in gen.prompts) == 2
    assert twice["answer_empty_retried_pipeline"] == 1.0
    for sfx in ("_pipeline", "_common"):
        assert twice[f"answer_failed{sfx}"] == 1.0
        assert twice[f"answer_skipped_empty_context{sfx}"] == 0.0
        assert twice[f"abstained{sfx}"] == 1.0 and twice[f"correct{sfx}"] == 0.0
        assert twice[f"faithfulness_abst0{sfx}"] == 0.0 and f"faithfulness{sfx}" not in twice
        assert result.metrics[f"answers_failed{sfx}"] == 1.0
