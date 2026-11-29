"""What an agentic gate did on one question, in one shape for every level.

CRAG, the Self-RAG loop, Speculative RAG and the structured graph each decide
something about the passages or the answer: an action, a critique, a verified
draft, a quality-gate verdict. A measurement that compares them needs to count
those decisions and the LLM calls they cost, and to judge the answer against
the passages it was written from. Each level therefore leaves one trace (a
plain dict) with these keys:

``method``
    ``"crag"``, ``"self_rag"``, ``"speculative"`` or ``"structured_graph"``
    (the other loops use their own registry name).
``llm_calls`` / ``llm_calls_by_stage``
    LLM calls made for this question, in total and by stage (``evaluate``,
    ``rewrite``, ``generate``, ``retrieve_judgement``, ``isrel``, ``issup``,
    ``isuse``, ``draft``, ``verify``; the structured graph counts by node:
    ``refine_chunks``, ``generate``, ``check_hallucination``, ...).
``iterations``
    Retrieval rounds (CRAG, Self-RAG) or draft-and-verify rounds (Speculative).
``gate_decisions``
    One dict per decision the gate took, in order.
``final_context``
    ``[{"chunk_id", "document_id"}]`` for the passages the answer was written
    from, in the order it read them (Speculative RAG: their positions in the
    contexts it was given, since it receives text only).
``models``
    The model each stage called, by stage.
``counters``
    The same facts as flat counters a mechanism check reads (:func:`gate_counters`).

The trace travels three ways:

* on the result: ``AgenticRAGResult.metrics.loop_trace`` (the loops), or
  ``SpeculativeResult.trace`` (Speculative RAG);
* in the search results: the first ``SearchResult``'s
  ``chunk.metadata["_agentic_loop"]``, next to ``"_agentic_answer"``, when the
  level returned at least one passage;
* to an observer: inside :func:`observe_agentic_traces`, every trace a level
  finishes is appended to the list it yields, whether or not it returned
  passages. This is the one to read when the final context can be empty.

The structured graph's trace adds what its nodes did (:func:`structured_graph_trace`):
``iterations`` (searches the retrieve node ran), ``hops`` (one entry per pass
of the refine node: its query, the passages retrieved and kept, whether an
LLM refined them, the CRAG grade; a query the graph already searched is not
searched again, and the released graph refines its passages a second time),
``queries``, ``plan``, ``rewrites``, ``generations`` and ``regenerations``,
``node_runs``, ``llm_call_ms`` (each call's latency), ``compression_ratio``
(the share of tokens the search's context compression kept, mean over the
graph's searches; None when compression is off or was not seen),
``refinement`` (calls, passages dropped, tokens before and after),
``document_awareness_enabled`` and ``document_awareness_snippets`` (document
snippets placed in the graph's prompts, summed over the prompts: with document
awareness on, each answer the generate node asks for and each hallucination
check it is graded by carries one line per distinct source document of its
passages, at most ``max_documents_in_context``; see
:func:`lasagna.agentic.document_awareness.passage_snippets`),
``document_awareness_context`` (the lines the last answer's prompt carried,
present only when there were any: an evaluation appends them to the final
context without their passage numbers, so its judge reads the openings the
generator read), and
``refused_calls``, ``refused_stages``, ``answer_refused`` and ``errors``. Each
node runs inside :func:`graph_node`, which counts it and attributes its LLM
calls to the usage-meter stage ``gate.<node>``. The nodes make their calls
through :func:`call_llm`, which counts and times them and turns a
content-filter refusal into :class:`~lasagna.core.rate_limiter.ContentFilterRefusal`,
recorded as data. Calls made below a node by other code (HyDE drafts inside a
search, an LLM coverage scorer) are not in the trace's counts; the usage meter
counts them, HyDE drafts as ``query_enhancer`` and the rest as ``gate.<node>``.
"""

from __future__ import annotations

import contextvars
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple

#: Metadata key on the first search result that carries the trace.
TRACE_KEY = "_agentic_loop"

_TRACES: contextvars.ContextVar[Optional[List[Dict[str, Any]]]] = contextvars.ContextVar(
    "lasagna_agentic_traces", default=None
)


@contextmanager
def observe_agentic_traces() -> Iterator[List[Dict[str, Any]]]:
    """Collect the trace of every agentic level that finishes inside the block.

    Works across ``asyncio.to_thread`` and ``asyncio.run`` (both copy the
    context, and the list is shared by reference), so a caller can wrap a
    ``pipeline.query`` that runs in a worker thread.
    """
    seen: List[Dict[str, Any]] = []
    token = _TRACES.set(seen)
    try:
        yield seen
    finally:
        _TRACES.reset(token)


def record_trace(trace: Dict[str, Any]) -> None:
    """Hand a finished trace to the observer, if one is listening."""
    seen = _TRACES.get()
    if seen is not None:
        seen.append(dict(trace))


def model_name(llm: Any) -> str:
    """The model identifier a chat model was built with, or its class name."""
    from langchain_core.runnables import RunnableBinding

    target = llm.bound if isinstance(llm, RunnableBinding) else llm
    for attr in ("model_name", "model", "model_id", "deployment_name"):
        value = getattr(target, attr, None)
        if isinstance(value, str) and value:
            return value
    return type(target).__name__


#: LLM-call stages that are Self-RAG's reflection (its critic's judgements).
_REFLECTION_STAGES = ("retrieve_judgement", "isrel", "issup", "isuse")


def gate_counters(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Flat counters for one question's trace, named for a mechanism check.

    Every level: ``gate.level``, ``gate.llm_calls`` (also as ``llm_calls.gate``),
    ``gate.iterations``, ``gate.decisions``, ``gate.final_context_size``,
    ``gate.errors`` (calls that could not grade and failed closed) and
    ``gate.failed_open`` (calls that could not grade and let the answer pass:
    no level has such a path, so it is 0).

    CRAG adds ``gate.crag_evaluations``, ``gate.crag_action`` and
    ``gate.crag_corrective_searches``; Self-RAG ``gate.reflection_calls``,
    ``gate.refinements`` and ``gate.reflection_passed``; Speculative RAG
    ``speculative.drafts``, ``speculative.contexts`` (passages it was given),
    ``speculative.verifier_calls``,
    ``speculative.drafter_model`` and ``speculative.verifier_model``; the
    structured graph ``graph.hops``, ``graph.rewrites``, ``graph.generations``,
    ``graph.regenerations``, ``graph.refinement_calls``,
    ``graph.hallucination_checks``, ``graph.answer_quality_checks``,
    ``graph.hallucination_verdict`` and ``graph.answer_quality_verdict`` (the
    last label, "" when the gate did not run), ``graph.compression_ratio`` and
    ``graph.document_awareness_snippets``. For the structured graph
    ``gate.errors`` counts calls that failed with anything but a refusal.
    """
    method = trace.get("method", "")
    by_stage = trace.get("llm_calls_by_stage") or {}
    decisions = trace.get("gate_decisions") or []
    errors = trace.get("errors") or trace.get("evaluator_errors") or []
    calls = int(trace.get("llm_calls", 0))
    counters: Dict[str, Any] = {
        "gate.level": method,
        "gate.llm_calls": calls,
        "llm_calls.gate": calls,
        "gate.iterations": int(trace.get("iterations", 0)),
        "gate.decisions": len(decisions),
        "gate.final_context_size": len(trace.get("final_context") or []),
        "gate.errors": len(errors),
        "gate.failed_open": 0,
        # Calls the provider's content filter refused (each failed closed), and
        # whether the level's own answer was refused.
        "gate.refused_calls": int(trace.get("refused_calls", 0) or 0),
        "gate.answer_refused": int(bool(trace.get("answer_refused"))),
    }
    if method == "crag":
        counters["gate.crag_evaluations"] = int(by_stage.get("evaluate", 0))
        counters["gate.crag_action"] = trace.get("crag_action", "")
        counters["gate.crag_corrective_searches"] = max(0, int(trace.get("iterations", 1)) - 1)
    elif method == "self_rag":
        reflections = [d for d in decisions if d.get("gate") == "reflection"]
        counters["gate.reflection_calls"] = sum(int(by_stage.get(s, 0)) for s in _REFLECTION_STAGES)
        counters["gate.refinements"] = int(trace.get("refinements", 0))
        counters["gate.reflection_passed"] = int(bool(reflections and reflections[-1]["passed"]))
    elif method == "speculative":
        models = trace.get("models") or {}
        counters["speculative.drafts"] = int(trace.get("n_drafts", 0))
        counters["speculative.contexts"] = int(trace.get("n_contexts", 0))
        counters["speculative.verifier_calls"] = int(by_stage.get("verify", 0))
        counters["speculative.drafter_model"] = models.get("draft", "")
        counters["speculative.verifier_model"] = models.get("verify", "")
    elif method == STRUCTURED_GRAPH:
        counters.update(_graph_counters(trace, by_stage, decisions))
    return counters


# ---------------------------------------------------------------------------
# The structured graph
# ---------------------------------------------------------------------------

#: The structured graph's ``method`` in its trace.
STRUCTURED_GRAPH = "structured_graph"

#: The graph-state key that holds the run's :class:`GraphTrace`.
GRAPH_TRACE_KEY = "graph_trace"

#: The graph-state and trace key of the snippet lines the latest answer's
#: prompt carried (set by the generate node when document awareness is on).
DOCUMENT_SNIPPETS_KEY = "document_awareness_context"


class GraphTrace:
    """What the structured graph's nodes did on one question, kept as they run.

    ``build_initial_state`` makes one per run and keeps it in the graph state
    under :data:`GRAPH_TRACE_KEY`; :func:`structured_graph_trace` turns it
    into the trace when the graph finishes. Calls run concurrently (chunk
    refinement), so updates take a lock.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        #: Times each node ran.
        self.node_runs: Dict[str, int] = {}
        #: LLM calls each node made (a refused call counts; a failed one does not).
        self.llm_calls_by_stage: Dict[str, int] = {}
        #: Each call's latency in milliseconds, in the order the calls ended.
        self.llm_call_ms: List[float] = []
        #: The model each node called, by node.
        self.models: Dict[str, str] = {}
        self.refused_calls = 0
        self.refused_stages: List[str] = []
        #: Calls that failed with anything but a refusal: ``{"stage", "error"}``.
        self.errors: List[Dict[str, str]] = []
        #: Whether the latest answer the generate node asked for was refused.
        self.answer_refused = False
        #: The share of tokens each search's context compression kept.
        self.compression_ratios: List[float] = []
        #: Document-awareness snippets that reached a prompt of the graph.
        self.document_awareness_snippets = 0

    def ran(self, node: str) -> None:
        with self._lock:
            self.node_runs[node] = self.node_runs.get(node, 0) + 1

    def called(self, node: str, llm: Any, ms: float, refused: bool = False) -> None:
        name = model_name(llm)
        with self._lock:
            self.llm_calls_by_stage[node] = self.llm_calls_by_stage.get(node, 0) + 1
            self.llm_call_ms.append(round(ms, 3))
            self.models.setdefault(node, name)
            if refused:
                self.refused_calls += 1
                self.refused_stages.append(node)

    def failed(self, node: str, exc: BaseException) -> None:
        with self._lock:
            self.errors.append({"stage": node, "error": f"{type(exc).__name__}: {exc}"[:300]})


#: The node running now, with its run's trace (None outside a graph node).
_NODE: contextvars.ContextVar[Optional[Tuple[GraphTrace, str]]] = contextvars.ContextVar(
    "lasagna_graph_node", default=None
)


def current_graph_trace() -> Optional[GraphTrace]:
    """The trace of the graph run whose node is running now, if any."""
    current = _NODE.get()
    return current[0] if current is not None else None


@contextmanager
def graph_node(recorder: Optional[GraphTrace], name: str) -> Iterator[None]:
    """Run one node of the structured graph: counted in ``recorder``, its LLM
    calls attributed to the usage-meter stage ``gate.<name>``.

    Nothing is counted when ``recorder`` is None (a state built by hand),
    but the meter's stage still applies.
    """
    from lasagna.utils.token_usage import llm_stage

    token = _NODE.set((recorder, name) if recorder is not None else None)
    try:
        if recorder is not None:
            recorder.ran(name)
        with llm_stage(f"gate.{name}"):
            yield
    finally:
        _NODE.reset(token)


async def call_llm(llm: Any, messages: Any, **kwargs: Any) -> Any:
    """One LLM call a node of the structured graph makes; returns the raw reply.

    Counted and timed under the node running now (:func:`graph_node`). A
    content-filter refusal, a provider's 400 or a reply cut with
    ``finish_reason`` ``content_filter``, is counted, recorded under
    ``refused_calls`` and raised as ``ContentFilterRefusal`` for the node to
    record as data. Any other failure is recorded under ``errors`` and raised.
    """
    from lasagna.core.rate_limiter import (
        ContentFilterRefusal,
        is_content_filter_refusal,
        raise_if_filtered,
    )

    current = _NODE.get()
    started = time.perf_counter()
    try:
        response = await (llm.ainvoke(messages, **kwargs) if kwargs else llm.ainvoke(messages))
        raise_if_filtered(response)
    except Exception as exc:
        ms = (time.perf_counter() - started) * 1000
        if not is_content_filter_refusal(exc):
            if current is not None:
                current[0].failed(current[1], exc)
            raise
        if current is not None:
            current[0].called(current[1], llm, ms, refused=True)
        if isinstance(exc, ContentFilterRefusal):
            raise
        stage = current[1] if current is not None else "graph"
        raise ContentFilterRefusal(f"{stage}: {exc}") from exc
    if current is not None:
        current[0].called(current[1], llm, (time.perf_counter() - started) * 1000)
    return response


def note_search_compression(config: Any, results: Any) -> None:
    """Record the share of tokens the search that returned ``results`` kept.

    The search notes it as ``compression.ratio`` in the open search trace
    (:mod:`lasagna.retrieval.trace`), which the graph's searches join. It is
    read only when compression is on and the search returned passages: then
    this search compressed and set it, so the value is this search's own.
    """
    recorder = current_graph_trace()
    if recorder is None or not results or not getattr(config, "enable_context_compression", False):
        return
    from lasagna.retrieval import trace as search_trace

    open_trace = search_trace.current()
    ratio = open_trace.get("compression.ratio") if open_trace is not None else None
    if isinstance(ratio, (int, float)):
        with recorder._lock:
            recorder.compression_ratios.append(float(ratio))


def note_failure(exc: BaseException) -> None:
    """Record, under ``errors``, a failure the node running now fell back from."""
    current = _NODE.get()
    if current is not None:
        current[0].failed(current[1], exc)


def note_answer(refused: bool) -> None:
    """Record whether the answer the generate node just asked for was refused."""
    recorder = current_graph_trace()
    if recorder is not None:
        recorder.answer_refused = refused


def note_document_snippets(count: int) -> None:
    """Record ``count`` document-awareness snippets in the prompt the node running now sends."""
    recorder = current_graph_trace()
    if recorder is not None and count:
        with recorder._lock:
            recorder.document_awareness_snippets += count


def structured_graph_trace(
    state: Dict[str, Any], final_citations: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """The structured graph's trace for one question, from its final state.

    ``final_citations`` are the passages the answer's context ends with, as
    ``format_output_node`` builds them. A state with no :class:`GraphTrace`
    (built by hand) gives a trace with no calls counted.
    """
    recorder = state.get(GRAPH_TRACE_KEY)
    if not isinstance(recorder, GraphTrace):
        recorder = GraphTrace()
    config = state.get("session_config")
    hop_data = list(state.get("hop_data") or [])
    with recorder._lock:
        by_stage = dict(recorder.llm_calls_by_stage)
        node_runs = dict(recorder.node_runs)
        ratios = list(recorder.compression_ratios)
        trace: Dict[str, Any] = {
            "method": STRUCTURED_GRAPH,
            "llm_calls": sum(by_stage.values()),
            "llm_calls_by_stage": by_stage,
            "llm_call_ms": list(recorder.llm_call_ms),
            "models": dict(recorder.models),
            "node_runs": node_runs,
            "refused_calls": recorder.refused_calls,
            "refused_stages": list(recorder.refused_stages),
            "errors": [dict(e) for e in recorder.errors],
            "document_awareness_snippets": recorder.document_awareness_snippets,
        }
        answer_refused = recorder.answer_refused
    generations = node_runs.get("generate", 0)
    hops = [_hop_record(hop) for hop in hop_data]
    decisions = [dict(d) for d in state.get("quality_gate_decisions") or []]
    decisions += [
        {"gate": "crag", "hop": h["hop"], "grade": h["crag_grade"]} for h in hops if h["crag_grade"]
    ]
    rag_metrics = list(state.get("rag_metrics_list") or [])
    trace.update(
        stop_reason=state.get("stop_reason") or "graph_complete",
        plan={
            "complexity": state.get("query_complexity", ""),
            "sub_queries": list(state.get("sub_queries") or []),
        },
        iterations=int(state.get("hop_count", len(hop_data)) or 0),
        hops=hops,
        queries=[h["query"] for h in hops],
        rewrites=int(state.get("rewrite_count", 0) or 0),
        generations=generations,
        regenerations=max(0, generations - 1),
        gate_decisions=decisions,
        answer_refused=bool(answer_refused and not str(state.get("generation") or "").strip()),
        final_context=[
            {"chunk_id": str(c.get("chunk_id", "")), "document_id": str(c.get("document_id", ""))}
            for c in final_citations
        ],
        compression_ratio=round(sum(ratios) / len(ratios), 6) if ratios else None,
        compression_ratios=ratios,
        refinement={
            "calls": by_stage.get("refine_chunks", 0),
            "chunks_filtered": sum(int(m.get("chunks_filtered", 0)) for m in rag_metrics),
            "tokens_before": sum(int(m.get("tokens_before", 0)) for m in rag_metrics),
            "tokens_after": sum(int(m.get("tokens_after", 0)) for m in rag_metrics),
        },
        document_awareness_enabled=bool(getattr(config, "document_awareness_enabled", False)),
    )
    snippets = [str(line) for line in state.get(DOCUMENT_SNIPPETS_KEY) or []]
    if snippets:
        trace[DOCUMENT_SNIPPETS_KEY] = snippets
    trace["counters"] = gate_counters(trace)
    return trace


def _hop_record(hop: Any) -> Dict[str, Any]:
    chunks = list(getattr(hop, "retrieved_chunks", None) or [])
    return {
        "hop": int(getattr(hop, "hop_index", 0) or 0),
        "query": str(getattr(hop, "query_used", "") or ""),
        "retrieved": [str(c.chunk_id) for c in chunks],
        "kept": [str(c.chunk_id) for c in chunks if getattr(c, "refinement_kept", False)],
        "refined": not bool(getattr(hop, "refinement_skipped", False))
        and bool(getattr(hop, "tokens_before_refinement", 0)),
        "hyde_used": bool(getattr(hop, "hyde_used", False)),
        "crag_grade": str(getattr(hop, "crag_grade", "") or ""),
    }


def _last_label(decisions: List[Dict[str, Any]], gate: str) -> str:
    labels = [d.get("label", "") for d in decisions if d.get("gate") == gate]
    return str(labels[-1]) if labels else ""


def _graph_counters(
    trace: Dict[str, Any], by_stage: Dict[str, Any], decisions: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """The structured graph's own counters (``graph.*``) for a mechanism check."""
    return {
        "graph.hops": int(trace.get("iterations", 0)),
        "graph.rewrites": int(trace.get("rewrites", 0)),
        "graph.generations": int(trace.get("generations", 0)),
        "graph.regenerations": int(trace.get("regenerations", 0)),
        "graph.refinement_calls": int(by_stage.get("refine_chunks", 0)),
        "graph.hallucination_checks": int(by_stage.get("check_hallucination", 0)),
        "graph.answer_quality_checks": int(by_stage.get("check_answer_quality", 0)),
        "graph.hallucination_verdict": _last_label(decisions, "hallucination"),
        "graph.answer_quality_verdict": _last_label(decisions, "answer_quality"),
        "graph.compression_ratio": trace.get("compression_ratio"),
        "graph.document_awareness_snippets": int(trace.get("document_awareness_snippets", 0)),
    }
