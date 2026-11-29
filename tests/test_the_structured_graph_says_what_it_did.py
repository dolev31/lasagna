"""The structured agentic graph leaves a trace of what it did, as the loops do.

Every node runs inside ``trace.graph_node``: its runs are counted and the LLM
calls it makes are attributed to the usage-meter stage ``gate.<node>``. The
graph's last node turns the counts into one trace (``method:
structured_graph``) with the calls by node, the hops, rewrites and
regenerations, the gate verdicts, the final context with its documents, the
realized compression ratio and the document-awareness snippet count. The
trace travels on the metrics, on the first passage, and to an observer.

A content-filter refusal inside the graph is data under strict stages: a
refused gate call fails closed and is recorded, a refused answer is an empty
answer flagged ``answer_refused``. Any other failure of a node that cannot
run raises under strict stages, as the quality gates already did.

The model here is scripted by the kind of prompt it receives, and records the
meter stage each call ran under, so a test counts calls two ways: by the
model, and by the trace.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from lasagna.agentic import trace as agentic_trace
from lasagna.agentic.graph_builder import BuiltinStructuredPipeline, build_rag_graph
from lasagna.agentic.trace import TRACE_KEY, GraphTrace, call_llm, graph_node
from lasagna.core.rate_limiter import ContentFilterRefusal
from lasagna.core.strict import strict
from lasagna.utils.token_usage import _active_stage
from tests._loop_stubs import hit, install_backend, pipeline_input

Q = "Where did Joe Biden study law?"
REWRITTEN = "Joe Biden law degree university"

GOLD = [
    hit(f"g{i}", f"GOLD-{i}: fact {i} on the law school.", document_id=f"doc-g{i}")
    for i in range(8)
]
NOISE = [hit(f"n{i}", f"NOISE-{i}: weather report.", document_id=f"doc-n{i}") for i in range(2)]
SECOND = [
    hit(f"s{i}", f"GOLD-{10 + i}: second hop fact.", document_id=f"doc-s{i}") for i in range(3)
]

#: The kind of each prompt, by a phrase only that prompt has.
KINDS = (
    ("refine", "extract only the information that is directly relevant"),
    ("generate", "knowledge-retrieval assistant"),
    ("hallucination", "hallucination auditor"),
    ("quality", "answer quality evaluator"),
    ("rewrite", "search query optimizer"),
)
#: The node that makes each kind of call.
NODE_OF = {
    "refine": "refine_chunks",
    "generate": "generate",
    "hallucination": "check_hallucination",
    "quality": "check_answer_quality",
    "rewrite": "rewrite_query",
}


def refine(prompt: str) -> str:
    """Keep a gold passage's line, drop a noise passage."""
    found = re.search(r"(GOLD|NOISE)-\d+[^\n]*", prompt)
    return "NOT_RELEVANT" if found.group(1) == "NOISE" else found.group(0)


class PromptLLM:
    """Replies by the kind of prompt; the last reply of a kind repeats.

    Records each call's kind and the usage-meter stage it ran under. A reply
    that is an exception is raised.
    """

    model_name = "scripted-graph-model"

    def __init__(self, **scripts):
        self.scripts = {kind: list(replies) for kind, replies in scripts.items()}
        self.calls = []

    async def ainvoke(self, messages, **kwargs):
        prompt = messages[-1].content if isinstance(messages, list) else str(messages)
        kind = next(k for k, marker in KINDS if marker in prompt)
        self.calls.append((kind, _active_stage.get()))
        script = self.scripts[kind]
        reply = script.pop(0) if len(script) > 1 else script[0]
        if callable(reply):
            reply = reply(prompt)
        if isinstance(reply, BaseException):
            raise reply
        return reply if isinstance(reply, AIMessage) else AIMessage(content=reply)

    def by_node(self):
        counts = {}
        for kind, _ in self.calls:
            counts[NODE_OF[kind]] = counts.get(NODE_OF[kind], 0) + 1
        return counts


def config(**settings):
    values = dict(
        enable_hallucination_check=True,
        enable_answer_quality_check=True,
        max_quality_check_attempts=2,
        max_agent_iterations=3,
        chunk_refinement_method="auto",
        auto_refine_avg_length_threshold=1000,
        auto_refine_chunk_count_threshold=7,
        refinement_model={"platform": "fake", "model_name": "refiner"},
        agent_temperature=0.0,
        enable_crag=False,
        crag_web_search_fallback=False,
        chunk_cite_retrieval={"strategy": "fixed", "fixed_size": 20},
        enable_query_decomposition=False,
        enable_hyde=False,
        agentic_hyde_strategy="off",
        use_final_search=False,
        enable_context_compression=False,
        coverage_scorer_mode="keyword",
        document_awareness_enabled=True,
    )
    values.update(settings)
    return SimpleNamespace(**values)


@pytest.fixture
def graph_world(monkeypatch):
    """The graph's search and its refinement model, both stand-ins."""
    from lasagna.agentic.nodes import refine_chunks, retrieve

    backend = install_backend(monkeypatch, {Q: GOLD[:4] + NOISE + GOLD[4:], REWRITTEN: SECOND})
    monkeypatch.setattr(retrieve, "_embed_query_for_dedup", lambda query: None)
    monkeypatch.setattr(retrieve, "_find_semantically_similar_query", lambda *a, **k: None)
    world = SimpleNamespace(backend=backend, llm=None)

    def chat_model(settings, temperature=0.0, **kwargs):
        return world.llm  # the refinement model is the same scripted model

    monkeypatch.setattr(
        refine_chunks, "get_llm_provider", lambda: SimpleNamespace(get_chat_model=chat_model)
    )
    return world


async def run_graph(world, llm, cfg):
    world.llm = llm
    with agentic_trace.observe_agentic_traces() as seen:
        result = await BuiltinStructuredPipeline().run(pipeline_input(Q, llm, cfg, top_k=10))
    return result, seen


# ---------------------------------------------------------------------------
# Calls per node, and the trace's keys
# ---------------------------------------------------------------------------


async def test_one_pass_counts_ten_refinements_one_answer_and_two_gate_calls(graph_world):
    llm = PromptLLM(
        refine=[refine],
        generate=["Biden studied law at Syracuse [1]."],
        hallucination=["supported"],
        quality=["addresses_question"],
    )
    result, seen = await run_graph(graph_world, llm, config())
    trace = result.metrics.loop_trace

    # The graph's definition: auto-refinement above 7 passages (one call
    # each), one answer, one call per quality gate.
    expected = {
        "refine_chunks": 10,
        "generate": 1,
        "check_hallucination": 1,
        "check_answer_quality": 1,
    }
    assert trace["llm_calls_by_stage"] == expected == llm.by_node()
    assert trace["llm_calls"] == 13 and len(trace["llm_call_ms"]) == 13
    # Each call ran under its node's meter stage.
    assert all(stage == f"gate.{NODE_OF[kind]}" for kind, stage in llm.calls)

    assert trace["method"] == "structured_graph"
    assert trace["iterations"] == 1 and trace["rewrites"] == 0
    assert trace["generations"] == 1 and trace["regenerations"] == 0
    assert trace["queries"] == [Q]
    assert trace["gate_decisions"] == [
        {"gate": "hallucination", "label": "supported", "error": ""},
        {"gate": "answer_quality", "label": "addresses_question", "error": ""},
    ]
    assert trace["refinement"]["calls"] == 10 and trace["refinement"]["chunks_filtered"] == 2
    hop = trace["hops"][0]
    assert hop["refined"] and hop["retrieved"][4:6] == ["n0", "n1"]
    assert hop["kept"] == [f"g{i}" for i in range(8)]
    # The final context, with each passage's own document.
    assert trace["final_context"] == [
        {"chunk_id": f"g{i}", "document_id": f"doc-g{i}"} for i in range(8)
    ]
    assert trace["compression_ratio"] is None  # compression off
    assert trace["document_awareness_enabled"] is True
    # No document's opening is stored here, so no prompt carried a snippet
    # (test_the_graph_gives_its_answer_document_context stores them).
    assert trace["document_awareness_snippets"] == 0
    assert "document_awareness_context" not in trace
    assert trace["answer_refused"] is False and trace["refused_calls"] == 0
    assert trace["errors"] == []
    assert trace["models"]["generate"] == "scripted-graph-model"
    assert set(trace["node_runs"]) >= {
        "plan_retrieval",
        "retrieve",
        "refine_chunks",
        "grade_documents",
        "generate",
        "check_hallucination",
        "check_answer_quality",
        "select_chunks",
        "final_search",
        "format_output",
    }

    counters = trace["counters"]
    assert counters["gate.level"] == "structured_graph"
    assert counters["llm_calls.gate"] == 13 and counters["gate.iterations"] == 1
    assert counters["graph.refinement_calls"] == 10
    assert counters["graph.hallucination_checks"] == counters["graph.answer_quality_checks"] == 1
    assert counters["graph.hallucination_verdict"] == "supported"
    assert counters["graph.answer_quality_verdict"] == "addresses_question"
    assert counters["gate.final_context_size"] == 8 and counters["gate.answer_refused"] == 0

    # The same trace on the first passage, and once to the observer.
    assert result.chunks[0]["metadata"][TRACE_KEY] == trace
    assert seen == [trace]
    assert result.agent_summary == "Biden studied law at Syracuse [1]."


async def test_a_rewrite_and_a_regeneration_are_counted(graph_world):
    llm = PromptLLM(
        refine=[refine],
        generate=["First answer.", "Second answer.", "Third answer."],
        hallucination=["not_supported", "supported", "supported"],
        quality=["does_not_address", "addresses_question"],
        rewrite=[REWRITTEN],
    )
    result, _ = await run_graph(graph_world, llm, config(max_quality_check_attempts=4))
    trace = result.metrics.loop_trace

    # generate, hallucination (not supported), rewrite, second hop (3
    # passages, not refined), generate, hallucination, quality (does not
    # address), generate again, hallucination, quality.
    assert (
        trace["llm_calls_by_stage"]
        == llm.by_node()
        == {
            "refine_chunks": 10,
            "generate": 3,
            "check_hallucination": 3,
            "check_answer_quality": 2,
            "rewrite_query": 1,
        }
    )
    assert trace["iterations"] == 2 and trace["queries"] == [Q, REWRITTEN]
    assert [h["refined"] for h in trace["hops"]] == [True, False]
    assert trace["rewrites"] == 1
    assert trace["generations"] == 3 and trace["regenerations"] == 2
    assert [(d["gate"], d["label"]) for d in trace["gate_decisions"]] == [
        ("hallucination", "not_supported"),
        ("hallucination", "supported"),
        ("answer_quality", "does_not_address"),
        ("hallucination", "supported"),
        ("answer_quality", "addresses_question"),
    ]
    counters = trace["counters"]
    assert counters["graph.rewrites"] == 1 and counters["graph.regenerations"] == 2
    assert counters["graph.hops"] == 2 and counters["llm_calls.gate"] == 19
    assert result.agent_summary == "Third answer."
    assert all(stage == f"gate.{NODE_OF[kind]}" for kind, stage in llm.calls)


async def test_the_realized_compression_ratio_is_read_from_each_search(graph_world, monkeypatch):
    from lasagna.retrieval import trace as search_trace

    class CompressingBackend(graph_world.backend):
        def search(self, query, session_id, top_k=None, **kwargs):
            # As the orchestrator notes it after compressing the passages.
            search_trace.note("compression.ratio", 0.5 if query == Q else 0.4)
            return super().search(query, session_id, top_k=top_k, **kwargs)

    from lasagna.api import rag_backend

    monkeypatch.setattr(rag_backend, "RAGBackend", CompressingBackend)
    llm = PromptLLM(
        refine=[refine],
        generate=["One.", "Two."],
        hallucination=["not_supported", "supported"],
        quality=["addresses_question"],
        rewrite=[REWRITTEN],
    )
    with search_trace.search_trace():
        result, _ = await run_graph(graph_world, llm, config(enable_context_compression=True))
    trace = result.metrics.loop_trace
    assert trace["compression_ratios"] == [0.5, 0.4]
    assert trace["compression_ratio"] == pytest.approx(0.45)
    assert trace["counters"]["graph.compression_ratio"] == pytest.approx(0.45)

    # With compression off the value in the search trace is not this arm's.
    llm = PromptLLM(
        refine=[refine],
        generate=["One."],
        hallucination=["supported"],
        quality=["addresses_question"],
    )
    with search_trace.search_trace():
        result, _ = await run_graph(graph_world, llm, config())
    assert result.metrics.loop_trace["compression_ratio"] is None


async def test_a_node_override_is_traced_too(graph_world):
    async def my_generate(state):
        reply = await call_llm(state["llm"], [AIMessage(content="knowledge-retrieval assistant")])
        return {"generation": reply.content, "agent_summary": reply.content}

    llm = PromptLLM(
        refine=[refine],
        generate=["Mine."],
        hallucination=["supported"],
        quality=["addresses_question"],
    )
    graph_world.llm = llm
    result = await BuiltinStructuredPipeline(node_overrides={"generate": my_generate}).run(
        pipeline_input(Q, llm, config(), top_k=10)
    )
    assert result.metrics.loop_trace["llm_calls_by_stage"]["generate"] == 1
    assert ("generate", "gate.generate") in llm.calls


def test_the_graph_state_starts_with_an_empty_trace():
    from lasagna.agentic.graph_state import build_initial_state

    state = build_initial_state("q", "s", 5, None, None)
    recorder = state["graph_trace"]
    assert isinstance(recorder, GraphTrace) and recorder.llm_calls_by_stage == {}
    assert build_rag_graph() is not None  # every node wraps cleanly


# ---------------------------------------------------------------------------
# What an evaluation reads from the results
# ---------------------------------------------------------------------------


async def test_the_evaluation_reads_the_final_context_with_its_documents(graph_world):
    from lasagna.api._search_orchestrator import SearchOrchestrator
    from lasagna.knowledge_evaluation_sdk import recording

    llm = PromptLLM(
        refine=[refine],
        generate=["Syracuse [1]."],
        hallucination=["supported"],
        quality=["addresses_question"],
    )
    result, _ = await run_graph(graph_world, llm, config())
    results = SearchOrchestrator._convert_agentic_results(None, result, "arm-session")

    # Each search result carries its passage's document, not a placeholder.
    assert [recording.doc_id_of(r) for r in results] == [f"doc-g{i}" for i in range(8)]
    first = recording.first_metadata(results)
    assert first["_agentic_answer"] == "Syracuse [1]."
    final = recording.final_context_from_metadata(first, results)
    assert [d for _, d in final] == [f"doc-g{i}" for i in range(8)]
    assert recording.gold_recall(["doc-g0", "doc-g7"], [d for _, d in final]) == 1.0
    counters = recording.trace_counters(first, results, {}, {}, [])
    assert counters["gate.level"] == "structured_graph" and counters["graph.hops"] == 1
    assert counters["llm_calls.gate"] == 13


# ---------------------------------------------------------------------------
# Refusals are data under strict stages; other failures raise
# ---------------------------------------------------------------------------

FILTERED = AIMessage(content="", response_metadata={"finish_reason": "content_filter"})


@pytest.mark.parametrize(
    ("node", "name", "key", "failing", "gate"),
    [
        (
            "check_hallucination_node",
            "check_hallucination",
            "hallucination_check",
            "not_supported",
            "hallucination",
        ),
        (
            "check_answer_quality_node",
            "check_answer_quality",
            "answer_quality",
            "does_not_address",
            "answer_quality",
        ),
    ],
)
@pytest.mark.parametrize(
    "refusal",
    [FILTERED, ContentFilterRefusal("the prompt triggered the content management policy")],
)
async def test_a_refused_gate_call_is_data_under_strict_stages(
    node, name, key, failing, gate, refusal
):
    from lasagna.agentic.nodes import quality_gates

    class Refusing:
        async def ainvoke(self, messages):
            if isinstance(refusal, BaseException):
                raise refusal
            return refusal

    state = {
        "llm": Refusing(),
        "generation": "Syracuse.",
        "original_question": Q,
        "graded_chunks": [SimpleNamespace(content="GOLD: Syracuse.")],
        "quality_check_attempts": 0,
        "session_config": None,
    }
    recorder = GraphTrace()
    with strict(), graph_node(recorder, name):
        out = await getattr(quality_gates, node)(state)  # does not raise

    assert out[key] == failing  # failed closed
    decision = out["quality_gate_decisions"][-1]
    assert decision["gate"] == gate and decision["refused"] is True
    assert decision["error"].startswith("ContentFilterRefusal")
    assert recorder.refused_calls == 1 and recorder.refused_stages == [name]
    assert recorder.llm_calls_by_stage == {name: 1}


async def test_a_refused_gate_inside_the_graph_does_not_stop_it(graph_world):
    llm = PromptLLM(
        refine=[refine],
        generate=["Syracuse [1]."],
        hallucination=[FILTERED],
        quality=["addresses_question"],
    )
    with strict():
        result, _ = await run_graph(graph_world, llm, config(max_quality_check_attempts=1))
    trace = result.metrics.loop_trace
    assert trace["refused_calls"] == 1 and trace["refused_stages"] == ["check_hallucination"]
    assert trace["gate_decisions"][0]["refused"] is True
    assert trace["counters"]["gate.refused_calls"] == 1
    assert trace["counters"]["gate.answer_refused"] == 0
    assert result.agent_summary == "Syracuse [1]."


async def test_a_refused_answer_is_an_empty_answer_flagged_refused(graph_world):
    from lasagna.knowledge_evaluation_sdk.experiment import _loop_refused

    llm = PromptLLM(
        refine=[refine],
        generate=[ContentFilterRefusal("the prompt triggered the content management policy")],
        hallucination=["supported"],
        quality=["addresses_question"],
    )
    with strict():
        result, seen = await run_graph(graph_world, llm, config())
    trace = result.metrics.loop_trace
    assert result.agent_summary == ""
    assert trace["answer_refused"] is True and trace["counters"]["gate.answer_refused"] == 1
    assert trace["refused_stages"] == ["generate"]
    # No answer, so no gate graded one.
    assert trace["llm_calls_by_stage"] == {"refine_chunks": 10, "generate": 1}
    assert _loop_refused(seen, result.chunks[0]["metadata"], {}) is True


async def test_a_failed_answer_raises_under_strict_and_is_recorded_when_serving(graph_world):
    llm = PromptLLM(refine=[refine], generate=[ConnectionError("gateway down")])
    with strict(), pytest.raises(RuntimeError, match="could not write the answer"):
        await run_graph(graph_world, llm, config(enable_hallucination_check=False))

    llm = PromptLLM(
        refine=[refine],
        generate=[ConnectionError("gateway down")],
        hallucination=["supported"],
        quality=["addresses_question"],
    )
    result, _ = await run_graph(graph_world, llm, config())
    trace = result.metrics.loop_trace
    assert trace["errors"] == [{"stage": "generate", "error": "ConnectionError: gateway down"}]
    assert trace["counters"]["gate.errors"] == 1
    assert trace["llm_calls_by_stage"].get("generate", 0) == 0  # a failed call is not a call made


async def test_a_failed_refinement_raises_under_strict_and_a_refused_one_keeps_the_passage(
    graph_world,
):
    llm = PromptLLM(refine=[ConnectionError("gateway down")])
    with strict(), pytest.raises(RuntimeError, match="Chunk refinement failed"):
        await run_graph(graph_world, llm, config())

    llm = PromptLLM(
        refine=[FILTERED],
        generate=["Syracuse."],
        hallucination=["supported"],
        quality=["addresses_question"],
    )
    with strict():
        result, _ = await run_graph(graph_world, llm, config())
    trace = result.metrics.loop_trace
    assert trace["refused_calls"] == 10 and set(trace["refused_stages"]) == {"refine_chunks"}
    assert len(trace["final_context"]) == 10  # each refused passage kept as it was


async def test_a_refused_rewrite_keeps_the_query_and_a_failed_one_raises_under_strict(graph_world):
    llm = PromptLLM(
        refine=[refine],
        generate=["One.", "Two."],
        hallucination=["not_supported", "supported"],
        quality=["addresses_question"],
        rewrite=[FILTERED],
    )
    with strict():
        result, _ = await run_graph(graph_world, llm, config())
    trace = result.metrics.loop_trace
    assert trace["refused_stages"] == ["rewrite_query"] and trace["rewrites"] == 1
    # The query was kept, so the graph did not search it again: one search,
    # and (as the released graph does) its passages refined a second time.
    assert trace["iterations"] == 1 and trace["queries"] == [Q, Q]
    assert trace["stop_reason"] == "query_stabilized"
    assert trace["llm_calls_by_stage"]["refine_chunks"] == 20

    llm = PromptLLM(
        refine=[refine],
        generate=["One."],
        hallucination=["not_supported"],
        rewrite=[ConnectionError("gateway down")],
    )
    with strict(), pytest.raises(RuntimeError, match="could not rewrite"):
        await run_graph(graph_world, llm, config())


async def test_call_llm_outside_a_graph_counts_nothing_and_still_classifies():
    class Filtered:
        async def ainvoke(self, messages):
            return FILTERED

    with pytest.raises(ContentFilterRefusal):
        await call_llm(Filtered(), ["x"])
    assert agentic_trace.current_graph_trace() is None


async def test_a_failed_search_raises_under_strict_and_is_recorded_when_serving(
    graph_world, monkeypatch
):
    from lasagna.api import rag_backend

    class Down(graph_world.backend):
        def search(self, query, session_id, top_k=None, **kwargs):
            raise ConnectionError("vector store down")

    monkeypatch.setattr(rag_backend, "RAGBackend", Down)
    llm = PromptLLM(refine=[refine], generate=["unused"])
    with strict(), pytest.raises(RuntimeError, match="search failed"):
        await run_graph(graph_world, llm, config())

    # Serving: no passages, the graph's own no-passage reply (only the answer
    # quality gate grades it), and the failure on record.
    llm = PromptLLM(quality=["does_not_address"])
    result, _ = await run_graph(graph_world, llm, config(max_quality_check_attempts=1))
    trace = result.metrics.loop_trace
    assert trace["errors"] == [{"stage": "retrieve", "error": "ConnectionError: vector store down"}]
    assert trace["llm_calls_by_stage"] == {"check_answer_quality": 1}
    assert trace["final_context"] == []
