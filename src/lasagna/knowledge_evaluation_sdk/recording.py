"""What a live evaluation records beside its scores, and the rules it scores answers by.

The harness (``experiment._eval_live``) calls these helpers; they hold no state
and make no LLM call, so each rule here can be tested on its own.

**Two answers per sample.** Every arm's generation row carries the arm's own
answer (suffix ``_pipeline``: the agentic loop's, the verified speculative
draft, or the arm's generator) and an answer written by one common prompt from
the arm's final context (suffix ``_common``). Each has its own metrics, so the
contribution of the context can be told from that of the answer stage.

**The abstention rule.** An answer abstains when :func:`is_abstention_answer`
says so (see there). On an answerable question an abstention scores
``correct = 0`` and ``faithfulness_abst0 = 0``, and its plain ``faithfulness``
is left out: an abstention makes no claim, so the judge's faithfulness is
undefined for it, and a pipeline that abstains must not score as faithful. On
an unanswerable question (SQuAD v2) an abstention is the correct answer
(``correct = 1``) and anything else is wrong (``correct = 0``). An empty answer
is a failed generation, not an abstention: its metrics are left out and
``answer_failed`` is 1.

**Metadata read from pipeline results.** Values the pipeline exposes on the
first result's ``chunk.metadata`` under these keys (each optional):

==================================  ===============================================
``_stage_timings``                  ``{stage: milliseconds}`` from the search
                                    orchestrator (``hyde_ms``, ``rerank_ms``, ...)
``_final_context``                  the passages the arm's own answer was written
                                    from: a list of strings, or of dicts with
                                    ``text``/``content`` and ``doc_id``/``document_id``
``_final_context_doc_ids``          parent document ids, parallel to a string list
                                    in ``_final_context``
``_agentic_answer``                 the agentic level's own answer (a loop, CRAG,
                                    Self-RAG), read whether or not
                                    ``use_agentic_rag`` is set
``_agentic_loop``                   the level's trace: ``final_context``
                                    (``[{chunk_id, document_id}]``), ``models``,
                                    ``llm_calls_by_stage``, ``counters`` (flat
                                    names, merged into ``_trace``), and for the
                                    structured graph with document awareness
                                    ``document_awareness_context`` (snippet lines
                                    its answer's prompt carried, appended to the
                                    final context without their passage numbers)
``_routing_tier_used``              the tier that served the query
``_gate_decisions``                 gate and evaluator actions (CRAG, quality gates)
``trace``                           the search's stage counters
                                    (:mod:`lasagna.retrieval.trace`: query
                                    rewrites, queries searched, sparse hits,
                                    rerankers, MMR, compression), nested
``_trace``                          trace counters for the manipulation check,
                                    ``{dotted name: value}`` or nested dicts (see
                                    :data:`TRACE_COUNTERS`); these win over the
                                    harness's own
==================================  ===============================================

And on *every* result's ``chunk.metadata``, ``_trace_chunk``: facts about that
chunk fixed at ingestion (:data:`CHUNK_TRACE`), which the harness adds up over
the chunks of the scored list (retrieval rows) or of the final context
(generation rows).

Every other underscore-prefixed key on the first result's metadata is copied,
JSON-safe, into the row's ``_pipeline_meta``.

**Trace counters.** Each row carries ``_trace``: every name in
:data:`TRACE_COUNTERS`, None where nothing measured it (never 0 for unknown).
The harness fills ``distinct_parent_docs``, ``embedding.dim``,
``speculative.drafts``, ``speculative.verifier_calls`` and
``llm_calls.<stage>`` for every stage its meter saw (a pipeline stage that
wraps its calls in ``token_usage.llm_stage("<stage>")`` is counted under its
own name); the rest come from the pipeline's ``_trace`` and ``_trace_chunk``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PIPELINE = "_pipeline"
COMMON = "_common"
JUDGE2 = "_judge2"

META_STAGE_TIMINGS = "_stage_timings"
META_FINAL_CONTEXT = "_final_context"
META_FINAL_CONTEXT_DOC_IDS = "_final_context_doc_ids"
META_AGENTIC_ANSWER = "_agentic_answer"
META_TRACE = "_trace"
META_AGENTIC_LOOP = "_agentic_loop"
#: In that trace: the document-awareness lines the structured graph's answer
#: prompt carried after its passages (lasagna.agentic.trace.DOCUMENT_SNIPPETS_KEY).
LOOP_DOCUMENT_SNIPPETS = "document_awareness_context"
META_TRACE_CHUNK = "_trace_chunk"
#: The search's own stage counters (``lasagna.retrieval.trace``): nested dicts,
#: on every result the outermost search returns.
META_SEARCH_TRACE = "trace"

#: Pipeline metadata keys recorded elsewhere in the row, or too large to copy.
_NOT_COPIED = frozenset(
    {
        META_AGENTIC_ANSWER,
        "_agentic_formatted_context",
        META_FINAL_CONTEXT,
        META_STAGE_TIMINGS,
        META_TRACE,
    }
)

#: The prompt every arm's common answer is written with. Unchanged from the
#: harness's own answer prompt, so an arm with no generator of its own writes
#: its pipeline answer with it too.
COMMON_PROMPT = (
    "Answer the following question in ONE concise sentence "
    "based only on the provided context. "
    "Do not explain or elaborate. "
    "{abstain}\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\nAnswer:"
)


def common_prompt(question: str, passages: Sequence[str], abstain: str = "") -> str:
    """The common answer prompt over ``passages``, in the order given."""
    return COMMON_PROMPT.format(abstain=abstain, context="\n\n".join(passages), question=question)


# ---------------------------------------------------------------------------
# Configuration and provenance
# ---------------------------------------------------------------------------


def canonical_json(value: Any) -> str:
    """Sorted, compact JSON; anything JSON cannot hold is written as its string."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def resolved_config(
    settings: Mapping[str, Any],
    components: Mapping[str, Any],
    harness: Mapping[str, Any],
    profile: Optional[str],
    models: Mapping[str, Any],
) -> Dict[str, Any]:
    """One track's resolved configuration, redacted, with the sha256 of its canonical JSON.

    ``settings`` is the dict the track's queries were made with (every stage
    setting, completed by the harness), ``components`` the named components,
    ``harness`` the measuring settings, ``models`` the generator and judge
    asked for. The digest is over the redacted record, so it can be
    recomputed from the results file.
    """
    from lasagna.core.provenance import redact

    record = redact(
        {
            "profile": profile,
            "settings": dict(settings),
            "components": dict(components),
            "harness": dict(harness),
            "models": dict(models),
        }
    )
    record = json.loads(canonical_json(record))
    return {"config": record, "sha256": hashlib.sha256(canonical_json(record).encode()).hexdigest()}


def seeds(task: Any, sample: Any = None) -> Dict[str, Any]:
    """The seeds a row was produced under.

    ``_task_seed`` and ``_run_index`` from the task; ``_design_seed`` and
    ``_distractor_seed`` from the arm's harness keys or, failing that, from the
    sample's metadata (a benchmark adapter that drew distractors records its
    seed there). None when nothing passed one in.
    """
    overrides = getattr(task, "config_overrides", None) or {}
    meta = (getattr(sample, "metadata", None) or {}) if sample is not None else {}
    return {
        "_task_seed": getattr(task, "seed", None),
        "_run_index": getattr(task, "run_index", None),
        "_design_seed": overrides.get("design_seed", meta.get("design_seed")),
        "_distractor_seed": overrides.get("distractor_seed", meta.get("distractor_seed")),
    }


def with_api_seed(llm: Any, seed: Optional[int]) -> Any:
    """``llm`` with ``seed`` sent on each call, where its client takes one.

    LangChain chat models that declare a ``seed`` field (OpenAI, Ollama and
    others) get a copy with it set; any other model is returned unchanged and
    the caller records that no seed was sent.
    """
    if seed is None or llm is None:
        return llm
    fields = getattr(type(llm), "model_fields", None) or {}
    if "seed" in fields:
        try:
            return llm.model_copy(update={"seed": int(seed)})
        except Exception:  # noqa: BLE001 - an unseeded model is recorded as such
            return llm
    return llm


def takes_seed(llm: Any) -> bool:
    """Whether ``llm`` sends a seed with its calls."""
    return getattr(llm, "seed", None) is not None


# ---------------------------------------------------------------------------
# Search results
# ---------------------------------------------------------------------------


def doc_id_of(result: Any) -> Optional[str]:
    """The parent document id of a search result, in the store's (validated) ids."""
    chunk = getattr(result, "chunk", None)
    if chunk is not None and getattr(chunk, "document_id", None):
        return str(chunk.document_id)
    document = getattr(result, "document", None)
    if document is not None and getattr(document, "document_id", None):
        return str(document.document_id)
    if getattr(result, "document_id", None):
        return str(result.document_id)
    return None


def parent_documents(results: Sequence[Any]) -> List[Dict[str, Any]]:
    """Each parent document once, in the order its first chunk ranks.

    ``rank`` is the position in this de-duplicated list (the rank the IR
    metrics use); ``chunk_rank`` the position of the document's first chunk
    in the list the pipeline returned.
    """
    seen: set = set()
    out: List[Dict[str, Any]] = []
    for chunk_index, result in enumerate(results):
        doc_id = doc_id_of(result)
        if not doc_id or doc_id in seen:
            continue
        seen.add(doc_id)
        out.append(
            {
                "doc_id": doc_id,
                "score": float(getattr(result, "score", 0.0) or 0.0),
                "rank": len(out) + 1,
                "chunk_rank": chunk_index + 1,
            }
        )
    return out


def first_metadata(results: Sequence[Any]) -> Dict[str, Any]:
    """The first result's chunk metadata, where the pipeline stamps per-query values."""
    if not results:
        return {}
    chunk = getattr(results[0], "chunk", None)
    meta = getattr(chunk, "metadata", None)
    return dict(meta) if isinstance(meta, Mapping) else {}


def stage_timings(meta: Mapping[str, Any]) -> Dict[str, float]:
    """``_stage_timings`` from pipeline metadata, as floats; empty when absent."""
    raw = meta.get(META_STAGE_TIMINGS)
    if not isinstance(raw, Mapping):
        return {}
    out: Dict[str, float] = {}
    for name, value in raw.items():
        try:
            out[str(name)] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def pipeline_metadata(meta: Mapping[str, Any]) -> Dict[str, Any]:
    """Every underscore-prefixed key of the pipeline's metadata not recorded elsewhere, JSON-safe."""
    picked = {k: v for k, v in meta.items() if str(k).startswith("_") and k not in _NOT_COPIED}
    return json.loads(canonical_json(picked)) if picked else {}


def _chunk_id_of(result: Any) -> Optional[str]:
    chunk = getattr(result, "chunk", None)
    value = getattr(chunk, "chunk_id", None) or getattr(result, "chunk_id", None)
    return str(value) if value else None


def final_context_from_metadata(
    meta: Mapping[str, Any], results: Sequence[Any] = ()
) -> Optional[List[Tuple[str, Optional[str]]]]:
    """The passages and parent ids the pipeline says its own answer was written from.

    ``_final_context`` when present; else the agentic trace's
    ``_agentic_loop.final_context`` (chunk and document ids), matched to the
    returned ``results`` by chunk id, followed by the trace's
    ``document_awareness_context`` lines when it has them (the structured
    graph's document snippets, which its answer's prompt carried after the
    passages; they name no document, so gold recall counts passages only).
    None when the pipeline says neither (the harness then uses the passages
    the search returned). :func:`final_context_parts` gives the two apart.
    """
    parts = final_context_parts(meta, results)
    if parts is None:
        return None
    passages, lines = parts
    return passages + [(line, None) for line in lines]


def final_context_parts(
    meta: Mapping[str, Any], results: Sequence[Any] = ()
) -> Optional[Tuple[List[Tuple[str, Optional[str]]], List[str]]]:
    """:func:`final_context_from_metadata` in two parts: the passages, then the snippet lines.

    The lines are the structured graph's document-awareness lines as recorded:
    each names the document's opening, without the passage numbers the
    answer's prompt gave it (:func:`~lasagna.agentic.document_awareness.recorded_snippet`),
    since those number that prompt's passages, not the final context's. They
    follow passages only: a final context with none has no lines.
    """
    raw = meta.get(META_FINAL_CONTEXT)
    if isinstance(raw, (list, tuple)):
        ids = meta.get(META_FINAL_CONTEXT_DOC_IDS)
        ids = list(ids) if isinstance(ids, (list, tuple)) else []
        out: List[Tuple[str, Optional[str]]] = []
        for i, item in enumerate(raw):
            if isinstance(item, Mapping):
                text = item.get("text", item.get("content", ""))
                doc_id = item.get("doc_id", item.get("document_id"))
            else:
                text, doc_id = item, (ids[i] if i < len(ids) else None)
            if text:
                out.append((str(text), str(doc_id) if doc_id else None))
        return out, []
    loop = meta.get(META_AGENTIC_LOOP)
    final = loop.get("final_context") if isinstance(loop, Mapping) else None
    if not isinstance(final, (list, tuple)) or not any(
        isinstance(f, Mapping) and f.get("chunk_id") for f in final
    ):
        return None
    by_chunk = {}
    for result in results:
        chunk_id = _chunk_id_of(result)
        content = getattr(getattr(result, "chunk", None), "content", None)
        if chunk_id and content:
            by_chunk.setdefault(chunk_id, (str(content), doc_id_of(result)))
    out = []
    for item in final:
        if not isinstance(item, Mapping):
            continue
        hit = by_chunk.get(str(item.get("chunk_id")))
        if hit:
            doc_id = item.get("document_id") or hit[1]
            out.append((hit[0], str(doc_id) if doc_id else None))
    snippets = loop.get(LOOP_DOCUMENT_SNIPPETS)
    lines: List[str] = []
    if out and isinstance(snippets, (list, tuple)) and any(snippets):
        from lasagna.agentic.document_awareness import recorded_snippet

        lines = [recorded_snippet(str(line)) for line in snippets if line]
    return out, lines


def gold_recall(gold: Iterable[str], doc_ids: Iterable[Optional[str]]) -> Optional[float]:
    """Share of gold documents among ``doc_ids``; None when there is no gold."""
    gold_set = {g for g in gold if g}
    if not gold_set:
        return None
    present = {d for d in doc_ids if d}
    return len(gold_set & present) / len(gold_set)


def missing_gold(
    samples: Iterable[Any], corpus_to_valid: Mapping[str, Any]
) -> Dict[str, List[str]]:
    """``{query_id: [gold ids not in the corpus]}`` over samples with relevance labels."""
    out: Dict[str, List[str]] = {}
    for sample in samples:
        gone = [
            doc
            for doc, grade in (getattr(sample, "expected_docs", None) or {}).items()
            if doc not in corpus_to_valid
        ]
        if gone:
            out[str(getattr(sample, "query_id", ""))] = sorted(gone)
    return out


def missing_gold_message(missing: Mapping[str, List[str]], benchmark: str) -> str:
    """The error that stops a run whose queries' gold documents are not in its corpus."""
    n_docs = sum(len(v) for v in missing.values())
    first = list(missing.items())[:5]
    shown = "; ".join(f"{q}: {', '.join(ids[:3])}" for q, ids in first)
    return (
        f"{len(missing)} queries of '{benchmark}' have gold documents missing from the "
        f"corpus ({n_docs} documents; first: {shown}). Their retrieval and gold-recall "
        f"scores would count a document no configuration could retrieve. Fix the corpus "
        f"(or raise max_corpus_docs), or set RAG_EVAL_ALLOW_MISSING_GOLD=true to score "
        f"them anyway."
    )


# ---------------------------------------------------------------------------
# Trace counters (the manipulation check's contract)
# ---------------------------------------------------------------------------

#: Every counter the manipulation check reads, by its exact name. A row's
#: ``_trace`` holds each, None where nothing measured it.
TRACE_COUNTERS = (
    "distinct_parent_docs",
    "embedding.dim",
    "embedding.max_seq_length",
    "embedding.query_prefixed",
    "chunk.parent_merges",
    "chunk.boundary_model_calls",
    "chunk.window_sentences",
    "enrich.contextual_chunks",
    "enrich.raptor_summary_nodes",
    "sparse.hits",
    "sparse.expansion_terms",
    "llm_calls.query_enhancer",
    "query_rewrites",
    "rewrite_cache.hits",
    "n_search_queries",
    "hyde.drafts_requested",
    "hyde.drafts",
    "hyde.distinct_drafts",
    "hyde.refused_drafts",
    "rerank.models_called",
    "rerank.mmr_applied",
    "compression.ratio",
    "llm_calls.gate",
    "gate.level",
    "gate.crag_evaluations",
    "gate.crag_action",
    "gate.reflection_calls",
    "gate.failed_open",
    "speculative.drafts",
    "speculative.contexts",
    "speculative.verifier_calls",
    "llm.attempts",
    "llm.retries",
    "llm.timeouts",
)

#: Per-chunk ``_trace_chunk`` key -> (row counter, how it is combined over chunks).
CHUNK_TRACE = {
    "enrich.contextual": ("enrich.contextual_chunks", "sum"),
    "enrich.raptor_summary": ("enrich.raptor_summary_nodes", "sum"),
    "chunk.window_sentences": ("chunk.window_sentences", "max"),
    "chunk.boundary_model_calls": ("chunk.boundary_model_calls", "sum"),
}


def _flatten(value: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if isinstance(item, Mapping):
            out.update(_flatten(item, name + "."))
        else:
            out[name] = item
    return out


def trace_counters(
    first_meta: Mapping[str, Any],
    chunks: Sequence[Any],
    stage_usage: Mapping[str, Mapping[str, float]],
    own: Optional[Mapping[str, Any]] = None,
    loop_traces: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    """A row's ``_trace``: every :data:`TRACE_COUNTERS` name, None where unmeasured.

    Filled, each overriding the one before: ``llm_calls.<stage>`` from the
    row's meter; ``own`` (what the harness measured itself); the chunks'
    ``_trace_chunk`` facts combined per :data:`CHUNK_TRACE` (only when some
    chunk carries one); the ``counters`` of each agentic trace
    (``loop_traces``, then ``_agentic_loop`` on the metadata); the search's
    stage counters (``trace``, :mod:`lasagna.retrieval.trace`); and the
    pipeline's ``_trace``. Names outside :data:`TRACE_COUNTERS` are kept.
    """
    out: Dict[str, Any] = dict.fromkeys(TRACE_COUNTERS)
    for stage, usage in stage_usage.items():
        calls = usage.get("llm_calls")
        if calls is not None:
            out[f"llm_calls.{stage}"] = int(calls)
    out.update({k: v for k, v in (own or {}).items() if v is not None})
    combined: Dict[str, Any] = {}
    for result in chunks:
        meta = getattr(getattr(result, "chunk", None), "metadata", None)
        facts = meta.get(META_TRACE_CHUNK) if isinstance(meta, Mapping) else None
        if not isinstance(facts, Mapping):
            continue
        for key, (name, how) in CHUNK_TRACE.items():
            value = facts.get(key)
            if value is None:
                continue
            if name not in combined:
                combined[name] = value
            elif how == "sum":
                combined[name] += value
            else:
                combined[name] = max(combined[name], value)
    out.update(combined)
    loops = list(loop_traces)
    if isinstance(first_meta.get(META_AGENTIC_LOOP), Mapping):
        loops.append(first_meta[META_AGENTIC_LOOP])
    for loop in loops:
        counters = loop.get("counters") if isinstance(loop, Mapping) else None
        if isinstance(counters, Mapping):
            out.update(_flatten(counters))
    for key in (META_SEARCH_TRACE, META_TRACE):
        raw = first_meta.get(key)
        if isinstance(raw, Mapping):
            out.update(_flatten(raw))
    return json.loads(canonical_json(out))


def transport_counters(by_model: Mapping[str, Mapping[str, int]]) -> Dict[str, Any]:
    """A row's ``llm.attempts``, ``llm.retries`` and ``llm.timeouts`` (all models), and
    ``llm.by_model`` (per model), from its meter's HTTP attempts."""
    totals = {"llm.attempts": 0, "llm.retries": 0, "llm.timeouts": 0}
    for counts in by_model.values():
        totals["llm.attempts"] += int(counts.get("attempts", 0))
        totals["llm.retries"] += int(counts.get("retries", 0))
        totals["llm.timeouts"] += int(counts.get("timeouts", 0))
    return {**totals, "llm.by_model": {m: dict(c) for m, c in by_model.items()}}


class CountingLLM:
    """Delegates to a model and counts its ``invoke``/``ainvoke`` calls (the speculative verifier)."""

    def __init__(self, llm: Any) -> None:
        self._llm = llm
        self.calls = 0

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self._llm.invoke(*args, **kwargs)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return await self._llm.ainvoke(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------


def is_abstention_answer(text: str) -> bool:
    """The abstention detector: a non-empty answer that declines to answer.

    True for the reply the abstain instruction asks for (``unanswerable``,
    ``no answer``) and for an answer whose first sentence opens with a refusal
    (``I don't know``, ``The context does not ...``, ``There is no
    information ...``), after a lead-in such as ``Sorry,`` or ``Based on the
    context,``, with no ``but``/``however`` after it
    (``answer_metrics.is_abstention``). An empty answer is not an abstention:
    it is a failed generation.
    """
    if not text or not text.strip():
        return False
    from .experiment import _is_abstention_answer

    return _is_abstention_answer(text)


def answer_metrics(answer: str, sample: Any, suffix: str) -> Dict[str, float]:
    """The judge-free metrics of one answer, under ``suffix``.

    ``answer_failed`` (1 for an empty answer, whose other metrics are left
    out), ``exact_match``, ``token_f1``, ``contains_answer`` (answer recall),
    ``abstained``, ``claim_count`` (:func:`answer_metrics.claim_count`),
    ``answer_chars`` and ``answer_words``; and ``correct`` where the
    abstention rule decides it without a judge.
    """
    from .answer_metrics import claim_count, strip_citations
    from .experiment import _is_unanswerable, _reference_scores

    if not (answer or "").strip():
        return {f"answer_failed{suffix}": 1.0}
    scores = _reference_scores(answer, sample)
    abstained = is_abstention_answer(answer)
    flat = strip_citations(answer)
    out = {
        f"answer_failed{suffix}": 0.0,
        f"exact_match{suffix}": scores["exact_match"],
        f"token_f1{suffix}": scores["token_f1"],
        f"contains_answer{suffix}": scores["contains_answer"],
        f"abstained{suffix}": 1.0 if abstained else 0.0,
        f"claim_count{suffix}": float(claim_count(answer)),
        f"answer_chars{suffix}": float(len(flat.strip())),
        f"answer_words{suffix}": float(len(flat.split())),
    }
    rule = rule_correctness(answer, _is_unanswerable(sample))
    if rule is not None:
        out[f"correct{suffix}"] = rule
    return out


def rule_correctness(answer: str, unanswerable: bool) -> Optional[float]:
    """Correctness the abstention rule decides without a judge, or None when a judge must.

    An unanswerable question is answered correctly only by an abstention; an
    abstention on an answerable question is wrong. An empty answer is not
    scored.
    """
    if not (answer or "").strip():
        return None
    abstained = is_abstention_answer(answer)
    if unanswerable:
        return 1.0 if abstained else 0.0
    if abstained:
        return 0.0
    return None


def apply_abstention_rule(
    row: Dict[str, Any], suffix: str, answerable: bool, judge: str = ""
) -> None:
    """``faithfulness_abst0`` for one answer, and plain faithfulness left out for an abstention.

    Only for an answerable question; ``abstained{suffix}`` must already be on
    the row. ``judge`` is the judge's suffix (``""`` for the primary judge,
    ``_judge2`` for the second). A row with neither an abstention nor a
    faithfulness score gets no ``faithfulness_abst0``.
    """
    if not answerable:
        return
    plain, abst0 = f"faithfulness{suffix}{judge}", f"faithfulness_abst0{suffix}{judge}"
    if row.get(f"abstained{suffix}") == 1.0:
        row.pop(plain, None)
        row[abst0] = 0.0
    elif plain in row:
        row[abst0] = row[plain]


def apply_refusal(row: Dict[str, Any], suffix: str, answerable: bool) -> None:
    """Score an answer the provider's content filter refused (``answer_refused<suffix>``).

    Recorded as data, scored as the design scores an abstention on an
    answerable question: correctness 0, ``faithfulness_abst0`` 0, the other
    answer metrics 0, plain faithfulness left out (nothing was judged, so it
    is no judge gap). Not a failed generation: ``answer_failed`` is 0.
    """
    row[f"answer_refused{suffix}"] = 1.0
    row[f"answer_failed{suffix}"] = 0.0
    row[f"abstained{suffix}"] = 0.0
    for name in (
        "exact_match",
        "token_f1",
        "contains_answer",
        "claim_count",
        "answer_chars",
        "answer_words",
    ):
        row[f"{name}{suffix}"] = 0.0
    row[f"correct{suffix}"] = 0.0
    row.pop(f"faithfulness{suffix}", None)
    if answerable:
        row[f"faithfulness_abst0{suffix}"] = 0.0
    else:
        row.pop(f"faithfulness_abst0{suffix}", None)


def apply_empty_answer(
    row: Dict[str, Any], suffix: str, answerable: bool, failed: bool = False
) -> None:
    """Score an answer that is empty as an abstention.

    Two cases. Not asked for because the final context was empty
    (``answer_skipped_empty_context<suffix>`` 1, ``answer_failed`` 0): a
    system with nothing to read says nothing. Or empty twice on a non-empty
    context (``failed``: ``answer_failed<suffix>`` stays 1, flagged). Either
    way: ``abstained`` 1, correctness by the abstention rule (0 on an
    answerable question, 1 on an unanswerable one), ``faithfulness_abst0`` 0
    on an answerable question, plain faithfulness left out (nothing was
    judged, so it is no judge gap), the other answer metrics 0.
    """
    row[f"answer_failed{suffix}"] = 1.0 if failed else 0.0
    row[f"answer_skipped_empty_context{suffix}"] = 0.0 if failed else 1.0
    row[f"abstained{suffix}"] = 1.0
    for name in (
        "exact_match",
        "token_f1",
        "contains_answer",
        "claim_count",
        "answer_chars",
        "answer_words",
    ):
        row[f"{name}{suffix}"] = 0.0
    row[f"correct{suffix}"] = 0.0 if answerable else 1.0
    row.pop(f"faithfulness{suffix}", None)
    if answerable:
        row[f"faithfulness_abst0{suffix}"] = 0.0
    else:
        row.pop(f"faithfulness_abst0{suffix}", None)


def references(sample: Any) -> List[str]:
    """The reference answer and its aliases."""
    gt = getattr(sample, "ground_truth", "") or ""
    aliases = getattr(sample, "ground_truth_answers", None) or []
    return [r for r in dict.fromkeys([gt, *aliases]) if r]


def numeric_keys(rows: Iterable[Mapping[str, Any]], suffixes: Sequence[str]) -> List[str]:
    """The numeric, non-underscore keys of ``rows`` that end with one of ``suffixes``."""
    keys = set()
    for row in rows:
        for key, value in row.items():
            if key.startswith("_") or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and key.endswith(tuple(suffixes)):
                keys.add(key)
    return sorted(keys)


def subset_indices(samples: Sequence[Any], query_ids: Iterable[str]) -> List[int]:
    """Positions of the samples whose query id is in ``query_ids``."""
    wanted = {str(q) for q in query_ids}
    return [i for i, s in enumerate(samples) if str(getattr(s, "query_id", "")) in wanted]
