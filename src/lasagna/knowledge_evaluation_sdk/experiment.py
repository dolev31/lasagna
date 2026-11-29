"""Experiment orchestrator — config loading, task generation, and execution.

Supports YAML and TOML experiment configs (auto-detected by file extension).
Generates the Cartesian product of benchmarks x pipeline configs x runs
and delegates execution to :class:`BenchmarkRunner`.

Example::

    from lasagna.knowledge_evaluation_sdk import Experiment

    # From a config file
    exp = Experiment.from_file("beir_sweep.yaml")
    results = await exp.run()
    print(results.to_markdown())

    # Programmatic
    exp = Experiment(
        config=ExperimentConfig(
            name="Quick Test",
            benchmarks=[BenchmarkSpec(name="beir/nfcorpus", n_samples=50)],
        )
    )
    results = await exp.run()
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import functools
import json
import math
import os
import re
import warnings
import time
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from loguru import logger

from .benchmarks import BenchmarkSample, benchmark_registry
from .benchmarks._base import BaseBenchmarkAdapter as _BaseBenchmarkAdapter
from .checkpoint import CheckpointManager
from .results import BenchmarkResults, primary_metric
from .runner import HARNESS_KEYS, BenchmarkRunner, BenchmarkTask, TaskResult
from ..utils import degraded as _degraded
from ..utils.llm_cache import CacheStats, LLMCacheSettings, llm_cache_scope
from .cost import PriceTable

#: The unoverridden ``load_corpus``. An adapter still pointing at it ships no
#: corpus of its own, whatever else it can do.
_BASE_LOAD_CORPUS = _BaseBenchmarkAdapter.load_corpus


# ---------------------------------------------------------------------------
# Ingestion-time config keys
# ---------------------------------------------------------------------------

# Keys that affect document processing / chunking at ingestion time.
# Experiments that include any of these keys in config_overrides require a
# separate corpus session per config variant (ingestion_per_config mode).
_INGESTION_TIME_KEYS = frozenset(
    {
        "docling_enabled",
        "docling_mode",
        "docling_pdf_backend",
        "docling_ocr_enabled",
        "docling_table_structure",
        "docling_max_tokens",
        "chunking_strategy",
        "chunk_size",
        "chunk_overlap",
        "enable_hierarchical",
        "parent_chunk_size",
        "child_chunk_size",
        "window_size",
        "semantic_threshold",
        "embedding_model",
        "embedding_dim",
        "embedding_truncate_dim",
        "enable_contextual_retrieval",
        "enable_late_chunking",
        "enable_raptor",
        "raptor_max_cluster_size",
        "raptor_max_levels",
        "enable_graph_retrieval",
        # Two graph arms that differ in the extraction model or the entity
        # types build different graphs, so each gets a corpus of its own.
        "graph_extraction_model",
        "graph_entity_types",
        "collection_name",
    }
)


@functools.lru_cache(maxsize=1)
def _ingestion_time_keys() -> frozenset:
    """Every setting that changes what gets ingested: the list above plus each
    setting the stage map files under chunking, embedding or document
    processing.

    The list alone went stale: settings added with new chunkers
    (semantic_breakpoint_method, chunk_unit, ...) were missing, so an arm
    sweeping only one of them reused the control's corpus and measured nothing.
    """
    from lasagna.core.config import RAGConfig, rag_config

    from .stages import stage_of

    known = set(getattr(rag_config, "_config", {}) or {})
    known |= {n for n, v in vars(RAGConfig).items() if isinstance(v, property)}
    derived = {k for k in known if stage_of(k) in ("chunker", "embedder", "document_processor")}
    return frozenset(_INGESTION_TIME_KEYS | derived)


# Keys that affect ingestion *behavior* (e.g., whether BM25 tokenization
# happens during upload) but do NOT affect corpus identity.  These are
# propagated as ingestion overrides so DocumentPipeline respects them, but
# are NOT included in the corpus cache signature — different values share
# the same indexed corpus.
_INGESTION_RUNTIME_KEYS = frozenset(
    {
        "enable_hybrid_search",
        # Where contextual and RAPTOR output is cached, and whether the ingest
        # may write it: the text indexed is the same either way. Without
        # these an arm's cache settings never reached its ingest.
        "enrichment_cache_dir",
        "enrichment_cache_mode",
    }
)

# Benchmarks that share the same corpus.jsonl file can reuse the same indexed
# session.  This avoids re-ingesting 3K+ docs for every new benchmark track.
_SHARED_CORPUS_KEY: Dict[str, str] = {
    "private_eval/retrieval": "private_eval/retrieval_corpus",
    "private_eval/e2e_generation": "private_eval/e2e_corpus",
    "private_eval/hallucination": "private_eval/retrieval_corpus",
    # Deprecated: kept for backward compat with old YAML configs
    "private_eval/generation": "private_eval/e2e_corpus",
}

# Maps benchmark names to corpus identifiers for ingestion signature.
# Benchmarks sharing the same corpus_id reuse the same ingestion.
_CORPUS_ID_MAP: Dict[str, str] = {
    "private_eval/retrieval": "retrieval_corpus",
    "private_eval/e2e_generation": "e2e_corpus",
    "private_eval/hallucination": "retrieval_corpus",
    "private_eval/generation": "e2e_corpus",
}


from lasagna.utils.token_usage import EVAL, SYSTEM, TokenUsage, UsageMeter, llm_stage  # noqa: E402
from . import recording as _recording  # noqa: E402
from .runner import MissingGoldError  # noqa: E402
from lasagna.core.strict import (  # noqa: E402
    ContextPresentation,
    lost_in_the_middle,
    observe_reranking,
    observe_routing,
    present_context_order,
)

# There was a `_get_cost_rates` here, and a `_DEFAULT_COST_TABLE` behind it,
# converting token counts to dollars. Both are gone. The token counts they
# multiplied were always zero -- read from a `chunk.metadata` key nothing ever
# wrote -- so every dollar figure this package ever printed was `$0.00000`, and
# the rates were applied at the *judge's* price regardless of which model did
# the work. Prices are also not a property of a run: they change, they differ by
# tier and commitment, and a rate frozen into a published bundle is
# indistinguishable from a measurement to anyone reading it later. Tokens are
# reported; multiply by what you actually pay. A sweep that asks for a dollar
# figure (`prices:`) gets `cost_usd_estimate` from `cost.py`, labelled as an
# estimate, with the table and rates recorded beside it.


def _is_abstention_answer(text: str) -> bool:
    """Quick check whether an answer is an abstention (no LLM call needed)."""
    if not text or not text.strip():
        return True
    if text.strip().strip(".!").strip().lower() in ("unanswerable", "no answer"):
        return True  # the reply _ABSTAIN_INSTRUCTION asks for
    from .answer_metrics import is_abstention

    return is_abstention(text)


#: Added to the answer prompt only for a benchmark that has unanswerable
#: questions (SQuAD v2), so every other benchmark's prompt is unchanged.
_ABSTAIN_INSTRUCTION = "If the context does not contain the answer, reply exactly: unanswerable. "


def _is_unanswerable(sample: Any) -> bool:
    """Whether the benchmark marks this question as having no answer.

    Marked by the adapter, not inferred from an empty ``ground_truth``: an empty
    answer elsewhere is missing data, while SQuAD v2's unanswerable half is the
    skill the benchmark exists to measure. Both used to be dropped, so a
    system that never abstains scored EM 1.000 where the official rule gives
    0.505.
    """
    return bool((getattr(sample, "metadata", None) or {}).get("unanswerable"))


def _no_answer_em(answer: str) -> float:
    """SQuAD v2's rule for an unanswerable question, made explicit: correct only
    if the system abstained. An empty answer here means generation failed (it
    is counted as a failure), so it does not count as an abstention."""
    return 1.0 if answer.strip() and _is_abstention_answer(answer) else 0.0


def _answerability_split(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """The official script's has_ans / no_ans breakdown, when there are both."""
    no = [r for r in rows if r.get("_answerable") == 0.0 and "exact_match" in r]
    if not no:
        return {}
    has = [r for r in rows if r.get("_answerable") == 1.0 and "exact_match" in r]
    out: Dict[str, float] = {"n_unanswerable": float(len(no))}
    for name, group in (("has_ans", has), ("no_ans", no)):
        if group:
            out[f"exact_match_{name}"] = sum(r["exact_match"] for r in group) / len(group)
            out[f"token_f1_{name}"] = sum(r.get("token_f1", 0.0) for r in group) / len(group)
            # Abstaining on an answerable question is over-refusal; on an
            # unanswerable one it is RGB's negative rejection.
            out.update(
                {f"{k}_{name}": v for k, v in _mean_present(group, ("abstention_rate",)).items()}
            )
    return out


#: Per-query answer metrics beside exact match and token F1, each averaged over
#: the rows that carry it. A row without one was not scored for it (no
#: reference, no citations, a judge that could not decide), which is not 0.
_ANSWER_METRICS = (
    "rouge_l",
    "contains_answer",
    "abstention_rate",
    "answer_similarity",
    "citation_recall",
    "citation_precision",
)


def _mean_present(rows: List[Dict[str, Any]], keys: Iterable[str]) -> Dict[str, float]:
    """The mean of each key over the rows that have it; keys no row has are left out."""
    out: Dict[str, float] = {}
    for key in keys:
        values = [float(r[key]) for r in rows if key in r]
        if values:
            out[key] = sum(values) / len(values)
    return out


def _answer_scores(answer: str, sample: Any) -> Dict[str, float]:
    """ROUGE-L, answer containment and abstention for one generated answer.

    The same branches as exact match and token F1 beside them: an
    unanswerable question is right only if the system abstained, and an empty
    answer (generation failed) scores 0. Abstention is left out for an empty
    answer, since nothing was chosen.
    """
    from .answer_metrics import contains_answer, rouge_l

    gt = getattr(sample, "ground_truth", "") or ""
    aliases = getattr(sample, "ground_truth_answers", None) or []
    if _is_unanswerable(sample):
        out = dict.fromkeys(("rouge_l", "contains_answer"), _no_answer_em(answer))
    elif gt.strip() and answer.strip():
        out = {
            "rouge_l": rouge_l(answer, gt, aliases=aliases),
            "contains_answer": contains_answer(answer, gt, aliases=aliases),
        }
    else:
        out = {"rouge_l": 0.0, "contains_answer": 0.0}
    if answer.strip():
        out["abstention_rate"] = 1.0 if _is_abstention_answer(answer) else 0.0
    return out


def _reference_scores(answer: str, sample: Any) -> Dict[str, float]:
    """Exact match, token F1 and :func:`_answer_scores` for one answer.

    Scored without citation markers, as ALCE does.
    """
    from .answer_metrics import exact_match, strip_citations, token_f1

    answer = strip_citations(answer)
    gt = getattr(sample, "ground_truth", "") or ""
    aliases = getattr(sample, "ground_truth_answers", None) or []
    if _is_unanswerable(sample):
        em = f1 = _no_answer_em(answer)
    elif gt.strip() and answer.strip():
        em = exact_match(answer, gt, aliases=aliases)
        f1 = token_f1(answer, gt, aliases=aliases)
    else:
        em = f1 = 0.0
    return {"exact_match": em, "token_f1": f1, **_answer_scores(answer, sample)}


#: The answer metrics an agentic arm gets on both answers: its loop's own
#: (``_agentic``) and the harness's, written from the loop's passages
#: (``_regen``). The unsuffixed key is the loop's where it answered, as for the
#: judged metrics. Citation quality is left out: ``[n]`` numbers the passages
#: the harness's generator was shown.
_SCORED_ON_EITHER_ANSWER = (
    "exact_match",
    "token_f1",
    "rouge_l",
    "contains_answer",
    "abstention_rate",
    "answer_similarity",
)


def _add_answer_similarity(
    rows: List[Dict[str, Any]],
    answers: List[str],
    samples: List[Any],
    key: str = "answer_similarity",
) -> None:
    """``answer_similarity`` (or ``key``) on each row that has a reference, in one batch.

    Left out, with a warning, when the embedder cannot be loaded (offline with
    no cached copy) or ``RAG_EVAL_SIMILARITY_MODEL=none``: the rest of the
    task's metrics do not depend on it.
    """
    from .answer_metrics import answer_similarity, load_similarity_encoder, similarity_model_name

    model = similarity_model_name()
    if model.lower() in ("none", "off", "false", "0"):
        return
    references = [
        []
        if _is_unanswerable(s)
        else [
            getattr(s, "ground_truth", "") or "",
            *(getattr(s, "ground_truth_answers", None) or []),
        ]
        for s in samples
    ]
    try:
        scores = answer_similarity(answers, references, load_similarity_encoder(model))
    except Exception as exc:
        logger.warning(
            f"answer_similarity not computed: could not run embedder {model!r} "
            f"[{type(exc).__name__}]: {exc}"
        )
        return
    for row, score in zip(rows, scores):
        if score is not None:
            row[key] = score


def _add_citation_scores(
    rows: List[Dict[str, Any]], answers: List[str], contexts: List[List[str]]
) -> Optional[str]:
    """ALCE citation recall and precision on the rows whose answer cites.

    ``[n]`` refers to the n-th context the generator was shown (``contexts``,
    the list RAGAS judges). An answer with no citation gets neither key, so a
    generator that does not cite reports no citation metric rather than 0.
    Returns a failure reason when answers cite and the judge scored none.
    """
    from .answer_metrics import citation_precision_recall, has_citations

    cited = [i for i, a in enumerate(answers) if has_citations(a)]
    if not cited:
        return None
    judge = _build_judge_llm()
    if judge is None:
        logger.warning(
            f"{len(cited)} answers cite passages but no judge could be built; "
            f"citation_recall/precision are not reported. Set OPENAI_API_KEY (or "
            f"RAG_EVAL_JUDGE_API_KEY), and RAG_EVAL_JUDGE_MODEL to choose the judge."
        )
        return None
    from .judge import entailment_judge

    entails = entailment_judge(judge)
    scored = 0
    for i in cited:
        result = citation_precision_recall(answers[i], contexts[i], entails)
        if result is not None:
            rows[i].update(result)
            scored += 1
    if scored < len(cited):
        logger.warning(
            f"citation metrics: the judge scored {scored} of {len(cited)} citing answers"
        )
    if scored:
        return None
    from .ragas_evaluator import cut_off_note

    return _no_usable_scores(["citation_recall"], cut_off_note(judge))


def _observe_agentic_traces():
    """``lasagna.agentic.trace.observe_agentic_traces()`` where it exists, else a list that stays empty."""
    try:
        from lasagna.agentic.trace import observe_agentic_traces
    except ImportError:
        return contextlib.nullcontext([])
    return observe_agentic_traces()


#: How the harness's answer call reports a content-filter refusal.
_REFUSED_ERROR = "ContentFilterRefusal"


def _loop_refused(loop_traces: Any, first_meta: Dict[str, Any], own: Dict[str, Any]) -> bool:
    """Whether an agentic level's own answer was refused by the content filter."""
    traces = list(loop_traces or [])
    loop = first_meta.get("_agentic_loop") if isinstance(first_meta, dict) else None
    if isinstance(loop, dict):
        traces.append(loop)
    for t in traces:
        if isinstance(t, dict) and (
            t.get("answer_refused") or (t.get("counters") or {}).get("gate.answer_refused")
        ):
            return True
    return bool((own or {}).get("gate.answer_refused"))


def sample_timeout_s() -> float:
    """``RAG_EVAL_SAMPLE_TIMEOUT_S`` (default 300): one sample's search (where an
    agentic loop makes all its calls) or answer step may take this long.

    A loop's calls are many and sequential (Self-RAG-style reflects on each
    passage), so a sweep with such arms sets it generously.
    """
    raw = (os.environ.get("RAG_EVAL_SAMPLE_TIMEOUT_S") or "").strip()
    try:
        value = float(raw) if raw else 300.0
    except ValueError:
        raise ValueError(f"RAG_EVAL_SAMPLE_TIMEOUT_S={raw!r} is not a number") from None
    if value <= 0:
        raise ValueError(f"RAG_EVAL_SAMPLE_TIMEOUT_S must be positive, got {value}")
    return value


def client_retries(llm: Any) -> bool:
    """Whether ``llm``'s own client retries a failed request (an OpenAI-compatible
    model: through the gated transport, RAG_EVAL_LLM_MAX_RETRIES times, honouring
    Retry-After). Then the harness does not retry the call again: one layer."""
    if llm is None or not hasattr(llm, "max_retries"):
        return False
    return getattr(llm, "max_retries", None) != 0


async def _run_speculative(
    config: Dict[str, Any],
    llm: Any,
    question: str,
    contexts: List[str],
    ask: Callable,
    meter: UsageMeter,
) -> Dict[str, Any]:
    """One speculative RAG run (drafts, then verification), its answer the verified draft.

    ``SpeculativeRAG.from_config(config, llm).run`` where the class has it,
    which returns the verified draft, its passages and a trace; otherwise the
    older constructor and ``generate``. Never falls back to another answer:
    a run that fails, after ``ask``'s retries, leaves the answer empty.
    Returns ``answer``, ``ms``, ``error``, ``final_contexts`` and the trace
    ``counters``.
    """
    from lasagna.agentic.speculative_rag import SpeculativeRAG

    out: Dict[str, Any] = {"final_contexts": [], "counters": {}}
    if hasattr(SpeculativeRAG, "from_config") and hasattr(SpeculativeRAG, "run"):
        spec = SpeculativeRAG.from_config(config, llm)

        async def _speculate():
            result = await spec.run(question, contexts)
            out["result"] = result
            return result.answer

        verifier = None
    else:
        verifier = _recording.CountingLLM(llm)
        spec = SpeculativeRAG(
            draft_llm=llm,
            verifier_llm=verifier,
            n_drafts=int(config.get("speculative_n_drafts", 3)),
            subset_size=int(config.get("speculative_subset_size", 3)),
        )

        async def _speculate():
            answer, drafts = await spec.generate(query=question, contexts=contexts)
            out["drafts"] = len(drafts)
            return answer

    # Never re-run as a whole: each draft and verification call is retried by
    # the model's client, and drafts already written are kept.
    out["answer"], out["ms"], out["error"] = await ask(
        _speculate, meter, "generation_pipeline", whole_run=True
    )
    result = out.pop("result", None)
    if result is not None:
        out["final_contexts"] = list(getattr(result, "final_contexts", None) or [])
        trace = getattr(result, "trace", None) or {}
        out["counters"] = dict(trace.get("counters") or {}) if isinstance(trace, dict) else {}
    elif verifier is not None:
        out["counters"] = {
            "speculative.drafts": out.pop("drafts", None),
            "speculative.verifier_calls": verifier.calls,
        }
    return out


async def _judge_answer_sets(
    answer_sets: Dict[str, List[str]],
    order: List[str],
    reused: List[bool],
    indices: List[int],
    questions: List[str],
    contexts: List[List[str]],
    ground_truths: List[str],
    metric_names: List[str],
    build_judge: Callable[[], Any],
    meter: UsageMeter,
    report: Optional[Dict[str, Dict[str, Any]]] = None,
    retries: int = 0,
) -> tuple:
    """RAGAS on each answer set, one pass per set, over ``indices``.

    ``retries``: an answer that comes back without every metric is judged
    again, up to that many more times (a new call: the judge is not
    deterministic); the scores a retry recovers fill the gaps only.

    ``report``, when given, gets per answer set the judge's replies cut off at
    its output-token limit (``cut_off_replies``) and the answers it judged
    that came back without every metric (``missing``, their indices), so a
    lost judgement is counted, never silently absent.

    Returns ``(scores, aggregates, failures)``: ``scores[suffix][i]`` the
    per-sample scores of answer ``i`` in that set, ``aggregates[suffix]`` each
    pass's aggregate, and the failure notes of passes the judge could not
    score. Empty answers are skipped; a common answer reused from the pipeline
    is not judged again but copied from it.
    """
    from .ragas_evaluator import RAGASEvaluator

    common = _recording.COMMON
    scores: Dict[str, Dict[int, Dict[str, float]]] = {s: {} for s in answer_sets}
    aggregates: Dict[str, Dict[str, float]] = {}
    failures: List[str] = []
    for suffix in order:
        answers = answer_sets[suffix]
        picked = [
            i
            for i in indices
            if (answers[i] or "").strip() and not (suffix == common and reused[i])
        ]
        if not picked:
            continue

        built: List[Any] = []

        def _in_thread(_picked, _answers=answers, _built=built):
            # Entered inside the worker thread, where the judge's calls happen;
            # RAGAS calls asyncio.run() itself, which deadlocks on a running loop.
            with meter, meter.scope(EVAL):
                judge = build_judge()
                _built.append(judge)
                evaluator = RAGASEvaluator(llm=judge)
                return evaluator.evaluate_detailed(
                    questions=[questions[i] for i in _picked],
                    answers=[_answers[i] for i in _picked],
                    contexts=[contexts[i] for i in _picked],
                    ground_truths=[ground_truths[i] for i in _picked],
                    metrics=metric_names,
                    batch_size=4,
                )

        # 45-min timeout: guards against hung LLM gateway connections.
        result = await asyncio.wait_for(asyncio.to_thread(_in_thread, picked), timeout=2700)
        if getattr(result, "failed_metrics", None):
            failures.append(
                _no_usable_scores(result.failed_metrics, getattr(result, "cut_off_note", ""))
            )
        aggregates[suffix] = dict(result.aggregate or {})
        for j, i in enumerate(picked):
            if j < len(result.per_sample or []):
                scores[suffix][i] = dict(result.per_sample[j])

        def _gaps() -> List[int]:
            return [
                i
                for i in picked
                if any(_absent(scores[suffix].get(i, {}).get(m)) for m in metric_names)
            ]

        attempts: Dict[int, int] = {}
        #: Answers whose judgement the judge's content filter refused: a lost
        #: score of its own kind (judge_refused), never judged again.
        refused: set = set()
        for _retry in range(max(0, int(retries))):
            gaps = [i for i in _gaps() if i not in refused]
            if not gaps:
                break
            from lasagna.core.llm_transport import watch_refusals

            from .ragas_evaluator import rejudging

            # One answer at a time, so a refusal is the answer's: a new call
            # (RAG_EVAL_JUDGE_RETRY_EXTRA_BODY can bypass a response cache).
            for i in gaps:
                attempts[i] = attempts.get(i, 0) + 1
                with rejudging(), watch_refusals() as seen:
                    again = await asyncio.wait_for(asyncio.to_thread(_in_thread, [i]), timeout=2700)
                if seen:
                    refused.add(i)
                    continue
                if again.per_sample:
                    have = scores[suffix].setdefault(i, {})
                    for m, v in dict(again.per_sample[0]).items():
                        if _absent(have.get(m)) and not _absent(v):
                            have[m] = v
        if report is not None:
            from .ragas_evaluator import cut_off_replies

            report[suffix] = {
                "cut_off_replies": sum(cut_off_replies(j) for j in built if j is not None),
                "missing": [i for i in _gaps() if i not in refused],
                "refused": sorted(refused),
                # Extra judgements per answer index (re-judged after a missing score).
                "rejudged": attempts,
            }
    for i, was_reused in enumerate(reused):
        if was_reused and i in scores.get(_recording.PIPELINE, {}):
            scores[common][i] = dict(scores[_recording.PIPELINE][i])
    return scores, aggregates, failures


def _absent(value: Any) -> bool:
    """A judged metric that came back with no score (missing, None or NaN)."""
    if value is None:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def _note_lost_judgements(
    rows: List[Dict[str, Any]],
    report: Dict[str, Dict[str, Any]],
    metrics: Dict[str, Any],
    judge: str = "",
) -> None:
    """Flag each answer whose judgement was lost, and count the losses on the task.

    ``judge_score_missing{suffix}{judge}`` is 1.0 on a row whose answer was
    judged and came back without a score; the task gets
    ``judge_cut_off_replies{suffix}{judge}`` (replies cut off at the judge's
    output-token limit, ``RAG_EVAL_JUDGE_MAX_TOKENS``) and
    ``judge_scores_missing{suffix}{judge}``.
    """
    for suffix, seen in report.items():
        for i in seen["missing"]:
            if i < len(rows):
                rows[i][f"judge_score_missing{suffix}{judge}"] = 1.0
        for i in seen.get("refused") or []:
            if i < len(rows):
                rows[i][f"judge_refused{suffix}{judge}"] = 1.0
        metrics[f"judge_refusals{suffix}{judge}"] = float(len(seen.get("refused") or []))
        for i, n in (seen.get("rejudged") or {}).items():
            if i < len(rows):
                rows[i][f"judge_rejudged{suffix}{judge}"] = float(n)
        # Not "judge_rejudged...": the rows' key of that name is averaged into the task metrics.
        metrics[f"judge_answers_rejudged{suffix}{judge}"] = float(len(seen.get("rejudged") or {}))
        metrics[f"judge_cut_off_replies{suffix}{judge}"] = float(seen["cut_off_replies"])
        metrics[f"judge_scores_missing{suffix}{judge}"] = float(len(seen["missing"]))
        if seen["missing"]:
            logger.warning(
                f"The judge{judge or ''} left {len(seen['missing'])} answers{suffix} without a "
                f"score ({seen['cut_off_replies']} replies cut off at its output-token limit; "
                f"RAG_EVAL_JUDGE_MAX_TOKENS raises it)"
            )


def _score_correctness(
    rows: List[Dict[str, Any]],
    samples: List[Any],
    answer_sets: Dict[str, List[str]],
    reused: List[bool],
    build_judge: Callable[[], Any],
    meter: UsageMeter,
    extra: str = "",
    indices: Optional[List[int]] = None,
) -> Optional[str]:
    """``correct{suffix}{extra}`` on each row: by the abstention rule, else by the judge.

    One binary judgement per answer (``judge.correctness_judge``), four at a
    time, each paced by the shared limiter through the judge's client. A
    judgement that fails is left out, not counted wrong. Returns a failure
    reason when answers needed the judge and it scored none of them.
    """
    import concurrent.futures
    import contextvars

    from .judge import correctness_judge

    jobs = []
    for i in indices if indices is not None else range(len(samples)):
        for suffix, answers in answer_sets.items():
            answer = answers[i] or ""
            if not answer.strip():
                continue
            rule = _recording.rule_correctness(answer, _is_unanswerable(samples[i]))
            if rule is not None:
                rows[i][f"correct{suffix}{extra}"] = rule
            elif not (suffix == _recording.COMMON and reused[i]):
                jobs.append((i, suffix, answer))
    if jobs:
        judge_llm = build_judge()
        if judge_llm is None:
            logger.warning(
                f"{len(jobs)} answers need a correctness judgement but no judge could be "
                f"built; correct{extra} is left out for them."
            )
            return None
        judge = correctness_judge(judge_llm)

        def _one(job):
            i, suffix, answer = job
            own = UsageMeter()
            with own, own.scope(EVAL):
                verdict = judge(samples[i].question, answer, _recording.references(samples[i]))
            return job, verdict, own

        # Each job runs in a copy of this thread's context (the LLM cache
        # scope, strict mode), taken here, one per job.
        from lasagna.core.rate_limiter import clamp_to_inflight

        # Four at a time, never above the judge's calls-in-flight cap.
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=clamp_to_inflight(4, judge_llm)
        ) as pool:
            futures = [pool.submit(contextvars.copy_context().run, _one, job) for job in jobs]
            outcomes = [f.result() for f in futures]
        scored = 0
        for (i, suffix, _), verdict, own in outcomes:
            meter.merge(own)
            if verdict is not None:
                rows[i][f"correct{suffix}{extra}"] = 1.0 if verdict else 0.0
                scored += 1
        if scored < len(jobs):
            logger.warning(f"correctness: the judge scored {scored} of {len(jobs)} answers")
    for i in indices if indices is not None else range(len(samples)):
        key = f"correct{_recording.PIPELINE}{extra}"
        if reused[i] and key in rows[i]:
            rows[i][f"correct{_recording.COMMON}{extra}"] = rows[i][key]
    if jobs and not scored:
        return _no_usable_scores([f"correct{extra}"])
    return None


def _no_usable_scores(metrics: List[str], cut_off_note: str = "") -> str:
    """The task's error when the judge scored none of ``metrics``, with why when known."""
    message = "judge produced no usable scores for " + ", ".join(metrics)
    return f"{message}: {cut_off_note}" if cut_off_note else message


def _generation_failure(failed: int, total: int, cut_off: int, detail: str = "") -> str:
    """The task's error when too many answers came back empty, with the cut-offs among them.

    ``cut_off`` counts the replies that came back empty at their output-token
    limit while the answers were made (#114): a reasoning model can spend the
    limit before it answers, and the error then says so instead of only "could
    not be generated". The generator's and the loops' limit is ``llm_max_tokens``.
    """
    message = f"{failed} of {total} answers could not be generated"
    if detail:
        message += f" ({detail})"
    if cut_off:
        from lasagna.providers.llm_provider import default_max_tokens

        replies = "reply" if cut_off == 1 else "replies"
        message += (
            f"; {cut_off} LLM {replies} came back empty at their output-token limit, which "
            f"a reasoning model can spend before it answers (the generator's and the "
            f"loops' limit is {default_max_tokens()}: raise RAG_LLM_MAX_TOKENS)"
        )
    return message


def _per_query_costs(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """System tokens and LLM calls per query, as named aggregates.

    Summed over a query's rows first (an end-to-end query has a retrieval row
    and a generation row, two stages of one answer), then averaged over
    queries. Named ``*_per_query`` because no single row carries that sum.
    """
    totals: Dict[Any, List[float]] = {}
    for i, row in enumerate(rows):
        if "llm_calls" not in row:
            continue
        acc = totals.setdefault(row.get("_sample_id", i), [0.0, 0.0, 0.0])
        acc[0] += float(row.get("input_tokens", 0.0))
        acc[1] += float(row.get("output_tokens", 0.0))
        acc[2] += float(row["llm_calls"])
    if not totals:
        return {}
    n = len(totals)
    return {
        "input_tokens_per_query": sum(t[0] for t in totals.values()) / n,
        "output_tokens_per_query": sum(t[1] for t in totals.values()) / n,
        "llm_calls_per_query": sum(t[2] for t in totals.values()) / n,
    }


def _record_eval_usage(result: TaskResult, meter: UsageMeter) -> None:
    """Attach the judge's spend to a result, separately from the system's."""
    usage = meter.usage(EVAL)
    result.eval_input_tokens += usage.input_tokens
    result.eval_output_tokens += usage.output_tokens
    result.eval_llm_calls += usage.llm_calls


# ---------------------------------------------------------------------------
# Pure helper functions — imported from _helpers.py (zero third-party deps)
# ---------------------------------------------------------------------------
from ._helpers import (  # noqa: E402
    apply_canonical_metric_mapping,
    build_bm25_docs,
    filter_nonempty_agentic_indices,
)


# ---------------------------------------------------------------------------
# Config data classes
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkSpec:
    """Specifies a single benchmark to evaluate.

    ``path`` names your own data instead of a registered benchmark: a JSONL or
    CSV file, or a BEIR folder (``docs/own-data.md``). ``generate_tasks``
    registers it and replaces ``name`` with ``local/<stem>@<content hash>``, or
    ``<name>@<content hash>`` when ``name`` is given.
    """

    name: str = ""
    split: str = "test"
    n_samples: Optional[int] = None
    filters: Dict[str, Any] = field(default_factory=dict)
    path: str = ""


@lru_cache(maxsize=1)
def _boolean_config_flags() -> frozenset:
    """Every boolean setting the pipeline actually has.

    Read off a live default config rather than kept as a hand-written list.
    A list would be a second copy of the schema, it would drift, and the way it
    fails is a factorial rejecting a flag that exists or -- worse -- accepting
    one that does not and reporting an interaction between two settings the
    pipeline ignored.
    """
    try:
        from lasagna.core.config import RAGConfig

        return frozenset(k for k, v in RAGConfig()._config.items() if isinstance(v, bool))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Could not enumerate config flags for validation: {exc}")
        return frozenset()


#: Flag pairs that route to the same branch, so a 2x2 over them cannot produce
#: four distinct behaviours.
#:
#: A curated list, and honestly so: whether two flags are independent is a
#: property of the code paths they gate, and no static check proves it. What
#: this does is stop the traps already paid for.
#:
#: ``enable_rag_fusion`` and ``enable_query_expansion`` are OR'd into one
#: condition (`_search_orchestrator.py:319`) that delegates to
#: ``search_multi_query``; the only difference is which setting supplies
#: ``n_variations``, and both default to 3. So "expansion only", "fusion only"
#: and "both" all run the identical search -- three of the four cells collapse,
#: and the interaction comes out exactly 0 with a confident interval around it.
#: This shipped as a worked example twice: once as `query_enhancers: [hyde,
#: null]`, and once as the "fix" for it.
_COUPLED_FLAG_PAIRS: Dict[frozenset, str] = {
    frozenset({"enable_rag_fusion", "enable_query_expansion"}): (
        "both are OR'd into the same branch in SearchOrchestrator.search "
        "(_search_orchestrator.py:319) and delegate to search_multi_query; "
        "with rag_fusion_n_queries == max_query_variations == 3 the 'expansion', "
        "'fusion' and 'both' cells run identical searches"
    ),
}


def _short_factor_name(flag: str) -> str:
    """`enable_reranking` -> `reranking`, for readable arm names."""
    for prefix in ("enable_", "use_"):
        if flag.startswith(prefix):
            return flag[len(prefix) :]
    return flag


@dataclass
class FactorialSpec:
    """A 2x2: two techniques, each on and off, all four combinations.

    The design that answers "do these two compose?", which neither a component
    sweep nor a list of override dicts could express here before.

    The dimension lists (``rerankers``, ``chunkers``, ...) have no *off* level
    -- a ``None`` entry is a silent no-op, not a disabled feature -- and the
    ``config_overrides`` branch that can express "off" disables the dimension
    lists and names its arms ``config_0``, ``config_1``. The shipped
    ``beir_sweep.yaml`` demonstrated the trap: ``query_enhancers: [hyde, null]``
    produced two arms that were byte-identical, and it had been in the
    repository as an example.

    Factors are boolean **config flags**, not component slots. A slot has no
    off level, so "reranker off" is not something the four cells can express.
    """

    #: Two boolean settings, e.g. ``enable_hyde`` and ``enable_reranking``.
    factor_a: str = ""
    factor_b: str = ""
    #: Applied to all four cells. Use for settings that must not vary, such as
    #: ``enable_query_classification: false``, which otherwise overwrites
    #: ``hybrid_alpha`` per query and silently blurs the arms together.
    held_fixed: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.factor_a and self.factor_b)

    def validate(self) -> None:
        """Refuse a design that cannot measure what it claims to.

        Checked here rather than at run time. A factorial that is wrong costs a
        full sweep before anyone finds out, and what it reports on the way out
        is an interaction estimate -- a number that looks exactly like a real
        one.
        """
        if not self.factor_a or not self.factor_b:
            raise ValueError("A factorial needs both `factor_a` and `factor_b`.")
        if self.factor_a == self.factor_b:
            raise ValueError(
                f"factor_a and factor_b are both {self.factor_a!r}. A 2x2 over one "
                "factor has an interaction of zero by construction."
            )

        coupled = _COUPLED_FLAG_PAIRS.get(frozenset({self.factor_a, self.factor_b}))
        if coupled:
            raise ValueError(
                f"{self.factor_a!r} and {self.factor_b!r} cannot form a 2x2: {coupled}. "
                "The interaction would be zero by construction."
            )

        flags = _boolean_config_flags()
        for role, name in (("factor_a", self.factor_a), ("factor_b", self.factor_b)):
            if name in _COMPONENT_KEYS:
                raise ValueError(
                    f"{role}={name!r} is a component slot, not a boolean flag. A "
                    f"slot has no 'off' level, so the 2x2 cannot be built from "
                    f"it. Use the flag that disables the stage instead, for "
                    f"example `enable_reranking` rather than `reranker`."
                )
            if name not in flags:
                from lasagna.core._text import did_you_mean

                suggestions = sorted(f for f in flags if f.startswith(("enable_", "use_")))
                raise ValueError(
                    f"{role}={name!r} is not a known boolean setting"
                    f"{did_you_mean(str(name), flags)}. "
                    f"Candidates: {', '.join(suggestions[:12])}, ... "
                    f"({len(suggestions)} in total)."
                )

    def cells(self) -> List[Dict[str, Any]]:
        """The four arms, named and with their levels recorded in the overrides.

        ``config_overrides`` travels onto every ``TaskResult``, so the levels
        can be read back out of a results file without parsing config names.
        """
        self.validate()
        short_a = _short_factor_name(self.factor_a)
        short_b = _short_factor_name(self.factor_b)

        return [
            {
                "name": name,
                "overrides": {
                    **dict(self.held_fixed),
                    self.factor_a: level_a,
                    self.factor_b: level_b,
                },
            }
            for name, level_a, level_b in (
                ("neither", False, False),
                (short_a, True, False),
                (short_b, False, True),
                (f"{short_a}+{short_b}", True, True),
            )
        ]


@dataclass
class PipelineSweepSpec:
    """Specifies which pipeline components to sweep."""

    base_profile: str = "standard"
    rerankers: List[str] = field(default_factory=list)
    embedders: List[str] = field(default_factory=list)
    chunkers: List[str] = field(default_factory=list)
    query_enhancers: List[str] = field(default_factory=list)
    generators: List[str] = field(default_factory=list)
    config_overrides: List[Dict[str, Any]] = field(default_factory=list)
    factorial: FactorialSpec = field(default_factory=FactorialSpec)


@dataclass
class ExperimentConfig:
    """Full experiment specification."""

    name: str = "experiment"
    description: str = ""
    benchmarks: List[BenchmarkSpec] = field(default_factory=list)
    pipeline: PipelineSweepSpec = field(default_factory=PipelineSweepSpec)
    mode: str = "auto"
    n_runs: int = 1
    #: What repeated runs vary. "run" (default) keeps the query subset
    #: fixed so +/- std reflects pipeline nondeterminism -- which is what
    #: reports have always implied. "sample" redraws each run, the old
    #: behaviour, which measures sampling variance instead.
    variance_source: str = "run"
    n_samples: Optional[int] = None
    seed: int = 42
    max_concurrency: int = 4
    checkpoint_dir: str = ""
    output_dir: str = ""
    output_formats: List[str] = field(default_factory=lambda: ["markdown", "json"])
    judge_model: str = ""  # LLM model for RAGAS judge (default: DEFAULT_JUDGE_MODEL)
    ingestion_per_config: bool = False  # True = each config variant gets its own corpus session
    max_corpus_docs: int = 0  # 0 = no limit; >0 = cap corpus size (e.g. 500 for pilot runs)
    #: The share of a corpus's documents that may fail to ingest (0 to 0.1)
    #: before every task on it fails. None by default: a partial corpus scores
    #: lower and the number would read as the method's.
    ingest_failure_tolerance: float = 0.0
    #: Evaluation tracks to run: "retrieval", "generation", or both (the
    #: default). A component sweep scored on retrieval needs no LLM or RAGAS.
    tracks: List[str] = field(default_factory=lambda: ["retrieval", "generation"])
    #: The LLM response cache (``llm_cache:``): on unless set false, the CLI
    #: passes ``--no-cache`` or ``LASAGNA_LLM_CACHE=0``. Replays deterministic
    #: calls only; see :mod:`lasagna.utils.llm_cache`.
    llm_cache: LLMCacheSettings = field(default_factory=LLMCacheSettings)
    #: Rates for a dollar estimate (``prices:``, opt-in): ``builtin`` or a
    #: mapping of model to rates over the built-in table. None, the default,
    #: reports tokens only. See :mod:`lasagna.knowledge_evaluation_sdk.cost`.
    prices: Optional[PriceTable] = None
    #: Folder of the sweep file, where `module:function` components are found.
    #: Set by `Experiment.from_file`; not a YAML key.
    base_dir: str = ""
    _resolved_output_dir: Optional[str] = field(default=None, repr=False)

    def effective_output_dir(self) -> str:
        """Return the resolved output directory (stable across calls).

        When no explicit ``output_dir`` is set, generates a timestamped
        path once and caches it so that checkpoint clearing, the run
        itself, and the final display all point to the same directory.
        """
        if self.output_dir:
            return os.path.expanduser(self.output_dir)
        # Cache on first call so repeated accesses return the same path
        if self._resolved_output_dir is None:
            self._resolved_output_dir = os.path.join(
                _results_root(), f"{_slug(self.name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        return self._resolved_output_dir

    def latest_output_dir(self) -> Optional[str]:
        """The newest default output directory of this experiment that holds
        checkpoints, for ``--resume``; None when there is nothing to resume.

        Each run without ``output_dir`` writes to a new timestamped folder, so
        ``--resume`` used to look in a fresh, empty one and re-run every task.
        """
        root = Path(_results_root())
        if not root.is_dir():
            return None
        prefixes = {f"{_slug(self.name)}_", f"{self.name}_"}  # older runs kept the raw name
        candidates = [
            d
            for d in root.iterdir()
            if d.is_dir()
            and any(
                d.name.startswith(p) and re.fullmatch(r"\d{8}_\d{6}", d.name[len(p) :])
                for p in prefixes
            )
            and any((d / ".checkpoints").glob("*.json"))
        ]
        if not candidates:
            return None
        return str(max(candidates, key=lambda d: d.name[-15:]))

    def config_hash(self) -> str:
        blob = json.dumps(
            {
                "name": self.name,
                "benchmarks": [b.name for b in self.benchmarks],
                "pipeline": {
                    "base_profile": self.pipeline.base_profile,
                    "rerankers": self.pipeline.rerankers,
                    "embedders": self.pipeline.embedders,
                },
                "mode": self.mode,
                "n_runs": self.n_runs,
                "seed": self.seed,
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def _load_yaml(path: str) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML required for YAML configs: pip install pyyaml")
    with open(path) as f:
        try:
            return yaml.safe_load(f)
        except yaml.YAMLError as exc:
            # A ValueError, so the CLI prints this one line rather than a
            # 164-line traceback of the parser.
            mark = getattr(exc, "problem_mark", None)
            where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
            problem = getattr(exc, "problem", None) or str(exc)
            raise ValueError(f"not valid YAML{where}: {problem}") from None


def _load_toml(path: str) -> Dict[str, Any]:
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib  # Python 3.10 fallback
        except ImportError:
            raise ImportError("TOML parsing requires tomli for Python <3.11: pip install tomli")
    with open(path, "rb") as f:
        return tomllib.load(f)


def _embedder_collection_name(model: Optional[str], dim: Any) -> str:
    """The benchmark collection for one embedder (model and dimension)."""
    import hashlib

    emb_id = f"{model or 'default'}|{dim or 'default'}"
    return f"rag_bench_emb_{hashlib.md5(emb_id.encode()).hexdigest()[:8]}"


#: Registered rerankers that score with the configured cross-encoder model.
_CROSS_ENCODER_RERANKERS = frozenset(
    {"cross_encoder", "cross_encoder_adapted", "combined", "combined_adapted"}
)


#: The setting that names the model a built-in reranker component loads.
_RERANKER_MODEL_KEYS = {
    "colbert": "colbert_model",
    "llm_listwise": "llm_reranker_model",
    "llm_pointwise": "llm_reranker_model",
    "monot5": "monot5_model",
    "flashrank": "flashrank_model",
    "cohere": "cohere_rerank_model",
}


def _reranker_that_ran(component: Optional[str], task_config: Dict[str, Any]) -> Any:
    """The reranker a task ran, down to the model where the component has one.

    Two colbert arms with different checkpoints both recorded ``colbert``, so
    the held-fixed block could not tell them apart.
    """
    if not component or component in _CROSS_ENCODER_RERANKERS:
        return task_config.get("reranker_model")
    if component in ("ensemble", "ensemble_adapted"):
        models = task_config.get("ensemble_reranker_models") or [task_config.get("reranker_model")]
        return "ensemble:" + "+".join(str(m) for m in models)
    key = _RERANKER_MODEL_KEYS.get(component)
    model = task_config.get(key) if key else None
    return f"{component}:{model}" if model else component


def _drop_corpus_graph(session_id: str, collection_name: str) -> None:
    """Drop a stale corpus's graph with its vectors: its parts name deleted chunks."""
    try:
        from lasagna.core.database import get_rag_database
        from lasagna.retrieval.graph.graph_store import drop_loaded_graphs

        get_rag_database().drop_graphs(session_id, collection_name)
        drop_loaded_graphs(session_id)
    except Exception as exc:  # noqa: BLE001 - a re-ingest replaces each document's part
        logger.warning(f"Could not drop the stale corpus graph of {session_id}: {exc}")


class _DegradedTally:
    """The stages that fell back on one track of a task, counted by query.

    A stage that catches its own failure and carries on with less calls
    `lasagna.utils.degraded.record`, which collects it only inside
    ``degraded.collecting()``. REST, MCP and the SDK open one per request; the
    harness opened none, so every fallback during a benchmark reached the
    metrics counter and nothing a reader of the results sees (#50).

    Counted per reason too: hybrid search that falls back to BM25 fusion
    scores as hybrid search does, and one that then finds its BM25 index empty
    returns dense results only, which is the control's number (#52). One stage
    name covers both, so the reason says which happened, on how many queries.
    """

    #: A Milvus error message runs to a few hundred characters.
    _REASON_CHARS = 300
    #: Distinct reasons kept per stage; queries with others still count.
    _REASONS_KEPT = 3

    def __init__(self) -> None:
        self.queries = 0
        self._stages: Dict[str, Dict[str, Any]] = {}

    @contextlib.contextmanager
    def query(self):
        """Count one query, and what fell back while it ran."""
        from lasagna.core.provenance import redact

        self.queries += 1
        with _degraded.collecting() as stages:
            try:
                yield
            finally:
                reasons = _degraded.all_reasons()
                for stage in list(stages):
                    entry = self._stages.setdefault(stage, {"queries": 0, "reasons": []})
                    entry["queries"] += 1
                    dropped = False
                    for reason in reasons.get(stage, []):
                        # Bundles are published: no machine-local paths.
                        text = str(redact(reason))[: self._REASON_CHARS]
                        kept = next((r for r in entry["reasons"] if r["reason"] == text), None)
                        if kept is not None:
                            kept["queries"] += 1
                        elif len(entry["reasons"]) < self._REASONS_KEPT:
                            entry["reasons"].append({"reason": text, "queries": 1})
                        else:
                            dropped = True
                    if dropped:
                        # Said, not lost: a reason first seen after the cap (an
                        # index rebuilt empty mid-run) may be the one that
                        # changed the results.
                        entry["other_reasons"] = entry.get("other_reasons", 0) + 1

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        """``{stage: {"queries": n, "of": total, "reasons": [{"reason", "queries"}]}}``.

        ``other_reasons``, when present, counts the queries that also fell back
        for a reason past the cap.
        """
        return {
            stage: {**entry, "of": self.queries} for stage, entry in sorted(self._stages.items())
        }


def _ran_system(
    embedder_model: Any,
    embedder_dim: Any,
    ingestion: Optional[Dict[str, Any]],
    task_config: Dict[str, Any],
    reranker_component: Optional[str] = None,
) -> Dict[str, Any]:
    """What a live task actually ran with, for its held-fixed block."""
    from lasagna.core.config import rag_config

    ingestion = ingestion or {}

    def _ingest(name: str) -> Any:
        value = ingestion.get(name)
        return value if value is not None else getattr(rag_config, name, None)

    # The strategy that ran, not the one requested: structural settings
    # override it at ingest, in the order resolve_effective_strategy applies.
    from .stages import CHUNKER_DISPATCH_KEYS, effective_chunking_strategy

    chunker = effective_chunking_strategy({k: _ingest(k) for k in CHUNKER_DISPATCH_KEYS})
    try:
        from lasagna.retrieval.search.hybrid import STEMMER_AVAILABLE as bm25_stemming
    except Exception:  # pragma: no cover - hybrid search always importable here
        bm25_stemming = None
    return {
        "embedder_model": embedder_model,
        "embedder_dim": embedder_dim,
        "chunker": chunker,
        "chunk_size": _ingest("child_chunk_size")
        if chunker == "hierarchical"
        else _ingest("chunk_size"),
        "retriever_top_k": task_config.get("default_top_k"),
        # A named component that is not a cross-encoder reranks on its own,
        # so the configured cross-encoder model is not what ran.
        "reranker_model": _reranker_that_ran(reranker_component, task_config)
        if task_config.get("enable_reranking")
        else None,
        "vector_backend": getattr(rag_config, "vector_backend", None),
        "bm25_stemming": bm25_stemming,
    }


#: Rows one presence query may return; below Milvus's limit+offset ceiling.
_PRESENCE_QUERY_ROWS = 16_000


def _fresh_reads(backend: Any):
    """The backend's ``read_fresh`` block, or a plain one for a store without it.

    The census and the pre-flight compare what is stored with what was just
    written, so they must see every write (see ``VectorStoreAdapter.read_fresh``).
    """
    fresh = getattr(backend, "read_fresh", None)
    return fresh() if callable(fresh) else contextlib.nullcontext()


def _present_document_ids(
    backend: Any, collection_name: str, session_id: str, expected_ids: Any
) -> set:
    """Which of ``expected_ids`` already have chunks in this session.

    Asked in bounded batches (``document_id in [...]``) instead of listing the
    whole collection. The listing streamed every row through Milvus Lite's
    query iterator, which on a re-run or a resume could block forever at 0%
    CPU; this asks the question the pre-flight actually has, with a known
    number of plain queries. A batch whose reply fills the row cap is split
    and asked again, so a document with many chunks is never reported missing.
    """
    from lasagna.vector_backends.filters import FilterExpression as _FE

    ids = sorted(expected_ids)
    if not ids:
        return set()
    try:
        present: set = set()
        pending = [ids[i : i + 400] for i in range(0, len(ids), 400)]
        with _fresh_reads(backend):
            while pending:
                batch = pending.pop()
                rows = backend.query(
                    collection_name=collection_name,
                    filter_expr=_FE.and_(
                        _FE.eq("session_id", session_id), _FE.in_list("document_id", batch)
                    ),
                    output_fields=["document_id"],
                    limit=_PRESENCE_QUERY_ROWS,
                )
                if len(rows) >= _PRESENCE_QUERY_ROWS and len(batch) > 1:
                    half = len(batch) // 2
                    pending.extend([batch[:half], batch[half:]])
                    continue
                present.update(r.get("document_id") for r in rows if r.get("document_id"))
        return present
    except NotImplementedError:
        return set(
            backend.list_document_ids(
                collection_name=collection_name, session_id=session_id, limit=len(ids) + 1000
            )
        )


#: Seconds before a census count that failed is asked once more.
_RECOUNT_PAUSE = 2.0

#: Documents a corpus census reads at the end of each task (all, up to this).
_CENSUS_DOCUMENTS = 2_000


def _corpus_census(
    backend: Any, collection_name: str, session_id: str, document_ids: Any
) -> Dict[str, Any]:
    """What a published corpus holds, to compare at the end of each task.

    The documents (all, or an evenly spread ``_CENSUS_DOCUMENTS`` of them)
    and their chunks: a corpus another process deleted, or ingested again on
    top, differs in one or the other. A few queries, as the pre-flight asks.

    A Milvus Lite store records no ingest stamp: one process at a time opens
    it, so no other can ingest into it under this run. Processes that each
    keep their own Lite file but share one metadata store register the same
    document ids again, which changed the stamp and stopped every such run.
    """
    ids = sorted(document_ids)
    if len(ids) > _CENSUS_DOCUMENTS:
        step = len(ids) / _CENSUS_DOCUMENTS
        ids = [ids[int(i * step)] for i in range(_CENSUS_DOCUMENTS)]
    present, chunks = _count_present(backend, collection_name, session_id, ids)
    return {
        "collection": collection_name,
        "documents": ids,
        "present": present,
        "chunks": chunks,
        "ingest": None if getattr(backend, "is_lite", False) else _ingest_stamp(ids),
    }


def _ingest_stamp(ids: List[str]) -> Optional[str]:
    """A digest of when each of ``ids`` was registered, or None when it cannot be read.

    Ingesting registers every document with the time of that ingest
    (``upload_date``, in the metadata store the run already uses), so a corpus
    deleted and ingested again carries other times with the same counts. A
    store whose metadata another host keeps does not show an ingest on that
    host; the counts are all that is compared there.
    """
    import hashlib

    try:
        from lasagna.core.database import get_rag_database

        db = get_rag_database()
        stamps: Dict[str, Any] = {}
        for i in range(0, len(ids), 400):
            for row in db.get_documents_batch(ids[i : i + 400], include_soft_deleted=True):
                stamps[row["document_id"]] = row.get("upload_date")
    except Exception as exc:  # noqa: BLE001 - the counts still guard the result
        logger.debug(f"Could not read when the corpus was registered: {exc}")
        return None
    if not stamps:
        return None
    return hashlib.sha256(repr(sorted(stamps.items())).encode()).hexdigest()


def _count_present(backend: Any, collection_name: str, session_id: str, ids: List[str]) -> tuple:
    """``(documents with chunks, chunks)`` among ``ids`` in this session."""
    from lasagna.vector_backends.filters import FilterExpression as _FE

    documents: set = set()
    chunks = 0
    pending = [ids[i : i + 400] for i in range(0, len(ids), 400)]
    with _fresh_reads(backend):
        while pending:
            batch = pending.pop()
            rows = backend.query(
                collection_name=collection_name,
                filter_expr=_FE.and_(
                    _FE.eq("session_id", session_id), _FE.in_list("document_id", batch)
                ),
                output_fields=["document_id"],
                limit=_PRESENCE_QUERY_ROWS,
            )
            if len(rows) >= _PRESENCE_QUERY_ROWS and len(batch) > 1:
                half = len(batch) // 2
                pending.extend([batch[:half], batch[half:]])
                continue
            hits = [r.get("document_id") for r in rows if r.get("document_id")]
            documents.update(hits)
            chunks += len(hits)
    return len(documents), chunks


def _corpus_changed(corpus_info: Dict[str, Any]) -> Optional[str]:
    """Why the corpus a task searched is not the one published to it, or None.

    Another process on the same vector store (a Milvus or Qdrant server
    that two experiments share) could delete the corpus, or ingest it again
    on top, while this one evaluated against it, and the numbers it recorded
    described neither.
    """
    census = corpus_info.get("corpus_census")
    store = corpus_info.get("_census_store")
    if not census or store is None:
        return None
    session = corpus_info["session_id"]
    for attempt in (1, 2):
        try:
            present, chunks = _count_present(
                store(), census["collection"], session, census["documents"]
            )
            break
        except NotImplementedError:
            return None  # a store that cannot be asked; nothing was counted at the start either
        except Exception as exc:  # noqa: BLE001 - unknown is not "unchanged"
            if attempt == 1:
                time.sleep(_RECOUNT_PAUSE)  # one dropped connection is not a changed corpus
                continue
            return (
                f"The corpus of session {session} could not be counted at the end of this "
                f"task ({type(exc).__name__}: {exc}), so whether it changed while this run "
                f"used it is unknown; its numbers are not recorded. Run this one again."
            )
    rerun = (
        "Another process on the same vector store deleted it or ingested it again, so this "
        "task's numbers are not recorded. Run one experiment on a corpus at a time per "
        "vector store, then run this one again."
    )
    if (present, chunks) != (census["present"], census["chunks"]):
        return (
            f"The corpus of session {session} changed while this run used it: {present} of "
            f"{len(census['documents'])} documents checked have chunks now ({chunks} chunks), "
            f"against {census['present']} ({census['chunks']} chunks) when it was published. "
            f"{rerun}"
        )
    if census.get("ingest") and _ingest_stamp(census["documents"]) != census["ingest"]:
        return (
            f"The corpus of session {session} was ingested again while this run used it: it "
            f"holds the same counts ({present} documents, {chunks} chunks), but its documents "
            f"were registered at another time than when it was published. {rerun}"
        )
    return None


class _CorpusLock:
    """The corpus's store lock, held from the check of what is stored until it is published.

    ``corpus:<session>:<collection>`` in the metadata store: on PostgreSQL an
    advisory lock every host shares, on SQLite a lock file for the processes
    of one host. Without it a second experiment process took the first's
    ingest in progress for a stale partial corpus and deleted its vectors.
    Waited for without a limit (an ingest takes hours), saying so once a
    minute; a process that dies releases it. Milvus Lite admits one process
    per store, so there it is never contended. Machines that share a vector
    store but not a metadata store are not covered by it; the census at the
    end of each task (``_corpus_changed``) catches what changed under them.
    """

    def __init__(self):
        self._held = None

    async def take(self, session_id: str, collection: str) -> None:
        from lasagna.core.store_locks import StoreLockTimeout, store_lock

        name = f"corpus:{session_id}:{collection}"
        started, said = time.monotonic(), None
        while True:
            lock = store_lock(name, timeout=0)
            try:
                lock.__enter__()
            except StoreLockTimeout:
                now = time.monotonic()
                if said is None or now - said >= 60:
                    logger.warning(
                        f"Waiting for another process ingesting the corpus of session "
                        f"{session_id} into {collection!r} ({now - started:.0f} s so far); "
                        f"this run uses that corpus once it is published."
                    )
                    said = now
                await asyncio.sleep(1.0)
                continue
            self._held = lock
            return

    def release(self) -> None:
        held, self._held = self._held, None
        if held is not None:
            held.__exit__(None, None, None)


def _check_components_exist(pipeline_configs: List[Dict[str, Any]]) -> None:
    """Refuse a sweep that names a component the registry does not have.

    Checked before any corpus is ingested. The command line only sees
    components installed as ``lasagna_components`` entry points (or built in);
    one defined in a script the CLI never imports is not registered.
    """
    from lasagna.core.registry import registry

    unknown = []
    likely_typo = False
    for pc in pipeline_configs:
        for key, value in (pc.get("overrides") or {}).items():
            if key in _COMPONENT_KEYS and isinstance(value, str):
                known = registry.list(key).get(key, [])
                if not registry.has(key, value):
                    hint = _did_you_mean(value, known)
                    likely_typo = likely_typo or bool(hint)
                    unknown.append(
                        f"{pc.get('name')}: {key} {value!r}{hint} (registered: "
                        f"{', '.join(sorted(known))})"
                    )
    if unknown:
        # A misspelled built-in was told to install an entry point.
        advice = (
            "Correct the name, or name your own component by its import path "
            "(my_ideas:my_function)."
            if likely_typo
            else "Name your own component by its import path (my_ideas:my_function), "
            "or install it as a lasagna_components entry point "
            "(see docs/contributing-components.md)."
        )
        raise ValueError(
            "These arms name components that are not registered, so they would "
            "measure the default component instead: " + "; ".join(unknown) + ". " + advice
        )


def _check_benchmarks_exist(specs: List[BenchmarkSpec]) -> None:
    """Refuse a benchmark name nobody registered, before any task starts.

    ``benchmarks: [{name: smok}]`` printed "Starting experiment", then failed
    every task with a quoted ``KeyError`` listing every benchmark, and the dry
    run printed that list three times and exited 0. Every unknown name is
    named once, with the closest registered one. Entries given as a ``path``
    are registered before this runs, so their names are known.
    """
    from .benchmarks import benchmark_registry

    known = benchmark_registry.names()
    unknown = [spec.name for spec in specs if spec.name not in known]
    if unknown:
        names = ", ".join(f"{name!r}{_did_you_mean(name, known)}" for name in unknown)
        noun = "benchmark" if len(unknown) == 1 else "benchmarks"
        raise ValueError(f"Unknown {noun} {names}. `lasagna benchmark list` shows them all.")


def _check_profiles(pipeline_configs: List[Dict[str, Any]], base_profile: str = "") -> None:
    """Refuse an unknown profile name before any corpus is ingested.

    A misspelled ``--profile`` resolved to no ingestion defaults, so the run
    fell back to the settings-file embedder and failed much later on that
    model's download ("Could not load any embedding model ... bge-m3"),
    naming the wrong problem. The message names the key the name came from:
    a ``base_profile`` typo was reported "in arm 'reranker=cross_encoder'",
    an arm that names no profile.
    """
    from lasagna.core.session_config._profiles import ProfileMixin

    known = set(ProfileMixin._PROFILE_SPECS) | {"default"}
    profiles = f"Profiles: {', '.join(sorted(known))}."
    base = base_profile or "standard"
    if base not in known:
        raise ValueError(
            f"Unknown profile {base!r}{_did_you_mean(base, known)} in the sweep's "
            f"pipeline.base_profile. {profiles}"
        )
    for pc in pipeline_configs:
        name = pc.get("profile") or "standard"
        if name not in known:
            raise ValueError(
                f"Unknown profile {name!r}{_did_you_mean(name, known)} in the profile: "
                f"key of arm {pc.get('name')!r}. {profiles}"
            )


def _known_override_keys() -> set:
    """Every key an arm can set: settings, component slots and harness keys."""
    from lasagna.core.config import RAGConfig, rag_config

    keys = set(getattr(rag_config, "_config", {}) or {})
    keys |= {n for n, v in vars(RAGConfig).items() if isinstance(v, property)}
    return keys | set(_COMPONENT_KEYS) | set(HARNESS_KEYS) | _COMPONENT_SETTING_KEYS


#: Settings read by one component only, with no global default.
_COMPONENT_SETTING_KEYS = frozenset({"ensemble_reranker_models", "ensemble_reranker_weights"})


#: Settings every arm shares, read from the environment by the process, not
#: from an arm's overrides; an arm setting one would run the control's value
#: under its own name.
_PROCESS_SETTINGS = {"llm_max_tokens": "RAG_LLM_MAX_TOKENS"}


def _check_override_keys(pipeline_configs: List[Dict[str, Any]]) -> None:
    """Refuse an arm setting a key nothing reads, before any corpus is ingested.

    ``enable_rerankng: true`` reached no stage, so the arm ran the control's
    pipeline under its own name; the isolation check could not see it, since
    an unknown key belongs to no stage whose output it could compare.
    """
    known = _known_override_keys()
    for pc in pipeline_configs:
        shared = sorted(set(pc.get("overrides") or {}) & set(_PROCESS_SETTINGS))
        if shared:
            names = ", ".join(_PROCESS_SETTINGS[k] for k in shared)
            raise ValueError(
                f"Arm {pc.get('name')!r} sets {', '.join(shared)}, which every arm shares: "
                f"set {names} in the environment instead."
            )
        unknown = sorted(set(pc.get("overrides") or {}) - known)
        if not unknown:
            continue
        # The likely key, and where the rest are listed: printing all ~400 known
        # keys buried it among celery_broker_url and the like.
        parts = ", ".join(f"{k!r}{_did_you_mean(k, known)}" for k in unknown)
        raise ValueError(
            f"Unknown key(s) in arm {pc.get('name')!r}: {parts}. An arm names components "
            f"({', '.join(sorted(_COMPONENT_KEYS))}), harness keys "
            f"({', '.join(sorted(HARNESS_KEYS))}) or settings, listed in "
            f"docs/reference/settings.md."
        )


def _check_override_values(pipeline_configs: List[Dict[str, Any]]) -> None:
    """Refuse an arm whose settings the pipeline would refuse, before any corpus is ingested.

    An arm's settings are validated when its task applies them, so
    ``chunk_size: -5`` and ``hybrid_alpha: 7`` passed the dry run, failed two
    tasks of three mid-sweep, and the run still printed a "Next:" step. The
    same validator now checks every arm first (``validate_config``: the ranges
    and types in ``configurator/schema.py``, which the environment's ranges
    match), over the profile's settings as the task merges them. It checks
    validity only: the caps on what a session may store are not applied, so
    an arm may go past them.
    """
    import copy

    from lasagna.configurator.validation import validate_config
    from lasagna.core.pipeline import KnowledgePipeline

    profiles: Dict[str, Dict[str, Any]] = {}
    problems: List[str] = []
    for pc in pipeline_configs:
        settings = {
            k: v
            for k, v in (pc.get("overrides") or {}).items()
            if k not in _COMPONENT_KEYS and k not in HARNESS_KEYS
        }
        if not settings:
            continue
        profile = pc.get("profile") or "standard"
        if profile not in profiles:
            profiles[profile] = dict(KnowledgePipeline.from_profile(profile)._config)
        merged = copy.deepcopy(profiles[profile])
        merged.update(settings)
        result = validate_config(merged)
        problems.extend(
            f"arm {pc.get('name')!r}: {e['key']}: {e['message']}" for e in result.errors
        )
    if problems:
        raise ValueError(
            "These arms have settings the pipeline refuses, so their tasks would fail: "
            + "; ".join(problems)
            + ". Fix them in the sweep file; docs/reference/settings.md gives each "
            "setting's range."
        )


def _refuse_a_held_store() -> None:
    """Raise before a run makes its folder when another process holds the local store.

    With `lasagna serve` running, every task failed when it opened the store,
    after the run had printed its output folder. The CLI's benchmark commands
    move to a store of their own when the default one is held; a run started
    from Python is told how to do the same.
    """
    from lasagna.core.local_server import local_store_held, local_store_path

    if local_store_held():
        raise RuntimeError(
            f"Another process is using the local store at {local_store_path()} (a running "
            f"`lasagna serve`, an MCP server or another benchmark), so this experiment "
            f"cannot open it. Stop that process, or give the experiment a store of its "
            f"own: set RAG_DB_DIR=<another directory> before Python starts. `lasagna "
            f"benchmark experiment` does this itself when the default store is held."
        )


def _load_component_references(
    pipeline_configs: List[Dict[str, Any]], search_paths: List[str]
) -> None:
    """Import and register every ``module:function`` an arm names.

    One line in the sweep (``rerankers: ["my_ideas:keyword_overlap"]``) is the
    whole integration: no package, no entry point, no registration call.
    """
    from lasagna import components

    for pc in pipeline_configs:
        for key, value in (pc.get("overrides") or {}).items():
            if key in _COMPONENT_KEYS and components.is_reference(value):
                try:
                    components.load(key, value, search_paths)
                except Exception as exc:
                    raise ValueError(
                        f"{pc.get('name')}: cannot load {key}={value!r}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc


def _check_components_conform(pipeline_configs: List[Dict[str, Any]]) -> None:
    """Refuse an arm whose component would not be measured like-for-like.

    Two checks, before any corpus is ingested. The component must implement
    its stage's interface, or the comparison also measures an interface
    difference. And a component that is not a built-in must pass its stage's
    behavioural contract (return types, top_k, empty input, no mutation of what
    it was handed), or it fails mid-run with a number already half-recorded.
    """
    from lasagna.core.registry import _get_expected_abc, registry
    from lasagna.core.testing import ComponentTestHarness

    checked: set = set()
    problems: List[str] = []
    for pc in pipeline_configs:
        for key, value in (pc.get("overrides") or {}).items():
            if key not in _COMPONENT_KEYS or not isinstance(value, str):
                continue
            if (key, value) in checked:
                continue
            checked.add((key, value))
            cls = registry.get_class(key, value)
            abc = _get_expected_abc(key)
            if abc is not None and not (isinstance(cls, type) and issubclass(cls, abc)):
                problems.append(
                    f"{key}={value!r} does not implement {abc.__name__}; subclass it, or "
                    f"register a plain function with @lasagna.{key}"
                )
                continue
            if registry.is_builtin(key, value) or key == "agentic_pipeline":
                continue
            try:
                report = ComponentTestHarness().validate(registry.get(key, value))
                failures = [] if report.passed else list(report.failures)
            except Exception as exc:  # a crash is a failed contract, not a crash here
                failures = [f"raised {type(exc).__name__}: {exc}"]
            if failures:
                problems.append(f"{key}={value!r} fails its contract: {'; '.join(failures)}")
    if problems:
        raise ValueError("These components cannot be measured: " + " | ".join(problems))


def _check_no_rag_arms(pipeline_configs: List[Dict[str, Any]], tracks: List[str]) -> None:
    """A ``no_rag`` arm needs a generator that reads no passages and a
    generation track to be scored on; refused before anything is ingested."""
    for pc in pipeline_configs:
        overrides = pc["overrides"]
        if not overrides.get("no_rag"):
            continue
        if "generation" not in tracks:
            raise ValueError(
                f"Arm {pc['name']!r} sets no_rag: true, which is scored on generation "
                f"only, and this sweep runs tracks: {list(tracks)}. Add generation to "
                f"tracks:, or remove the arm."
            )
        if overrides.get("generator"):
            from lasagna.core.registry import registry

            _no_rag_generator(registry.get("generator", overrides["generator"]), overrides)


def _extra_parent_fields(
    extra_ids: List[str], extra_rounds: List[Dict[str, Any]], self_document_id: Any
) -> Dict[str, Any]:
    """The eleven-parent record's row fields.

    ``_retrieved_ids_extra`` is the first k+1 distinct parents in corpus ids.
    ``_self_document_id`` is the query's own document when the adapter names
    one (ArguAna), and ``_self_document_rank`` its 1-based place in the record,
    ``None`` when it is not there. A reader sets that document aside and takes
    the next parent, which is BEIR's scoring; the harness scores as before.
    """
    own = str(self_document_id) if self_document_id not in (None, "") else None
    return {
        "_retrieved_ids_extra": list(extra_ids),
        "_extra_rounds": extra_rounds,
        "_self_document_id": own,
        "_self_document_rank": (extra_ids.index(own) + 1) if own in extra_ids else None,
    }


def _fix_retrieval_depth(task_config: Dict[str, Any], depth: int) -> None:
    """Make retrieval evaluation return ``depth`` uncached, untruncated results, in rank order.

    Answer-time policies are right for answering and wrong for measuring
    retrieval at k: the search cache can serve a different arm's lists, the
    relative similarity threshold and adaptive-k cut lists well below k, and
    default_top_k can cap the candidates below the requested depth. Context
    reordering ("lost in the middle") is how the generator is shown its
    passages, not a ranking: scored, it moved the second-ranked document to
    the end of the list, below the cut to k.
    """
    task_config["enable_search_cache"] = False
    task_config["enable_context_reordering"] = False
    task_config["similarity_threshold"] = 0.0
    ccr = dict(task_config.get("chunk_cite_retrieval") or {})
    ccr["strategy"] = "fixed"
    task_config["chunk_cite_retrieval"] = ccr
    task_config["default_top_k"] = max(int(task_config.get("default_top_k") or 0), depth)


def _fix_scored_list(task_config: Dict[str, Any]) -> None:
    """Score the list after reranking and before compression or a gate.

    Compression rewrites the passages the generator reads and CRAG grades
    them (and forces the agentic tier); both act on the generator's context,
    which the generation track records with its gold recall. The retrieval
    track scores the ranked list they start from.
    """
    task_config["enable_context_compression"] = False
    task_config["enable_crag"] = False


def _fix_generation_context(gen_config: Dict[str, Any], harness: Dict[str, Any]) -> Optional[int]:
    """Hold the generation track's context fixed across arms; return the passage count, if fixed.

    ``generation_fixed_context: true`` sets similarity_threshold 0 and fixed
    chunk_cite retrieval, so every arm's generator reads the top passages of
    its ranked list, and five of them unless ``generation_context_k`` names
    another count. ``generation_context_k`` alone fixes only the count. Both
    are harness keys, recorded in the resolved configuration.
    """
    k = harness.get("generation_context_k")
    if harness.get("generation_fixed_context"):
        gen_config["similarity_threshold"] = 0.0
        ccr = dict(gen_config.get("chunk_cite_retrieval") or {})
        ccr["strategy"] = "fixed"
        gen_config["chunk_cite_retrieval"] = ccr
        k = k or 5
    if k is None:
        return None
    if isinstance(k, bool) or int(k) < 1:
        raise ValueError(f"generation_context_k must be a positive integer, not {k!r}")
    return int(k)


def _fix_retrieval_routing(task_config: Dict[str, Any]) -> None:
    """Send every retrieval-track query through the standard tier.

    The agentic loop runs multi-hop retrieval and an LLM synthesis; retrieval
    metrics need the chunk-level results of one search, with stable document
    ids, and the loop's are neither. The generation track puts the arm's own
    routing back.
    """
    task_config["use_agentic_rag"] = False
    task_config["agentic_pipeline"] = "legacy_react"
    task_config["routing_default_tier"] = "standard"


_FAST_TIER_DISABLED_FEATURES = (
    "enable_hyde",
    "enable_reranking",
    "enable_hybrid_search",
    "enable_mmr",
    "enable_context_reordering",
    "enable_hierarchical",
)


def _fix_generation_routing(
    gen_config: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None
) -> None:
    """Upgrade speed's fast tier to standard only when an arm enables a fast-disabled stage.

    The ``speed`` profile sets ``enable_query_routing=False`` and
    ``routing_default_tier="fast"``, which triggers ``_FAST_OVERRIDES`` in
    ``QueryRouter`` and silently disables HyDE, reranking, hybrid search, MMR,
    context reordering, and hierarchical retrieval. A plain ``speed`` arm
    keeps ``"fast"`` so its existing routing and metrics are preserved; an arm
    that explicitly enables one of those six features (without explicitly
    setting ``enable_query_routing`` or ``routing_default_tier``) is promoted
    to ``"standard"`` so the enabled stage executes.
    """
    arm_overrides = overrides or {}
    if "routing_default_tier" in arm_overrides or "enable_query_routing" in arm_overrides:
        return
    if (
        not gen_config.get("enable_query_routing", True)
        and str(gen_config.get("routing_default_tier", "standard")).lower() == "fast"
        and any(gen_config.get(key) for key in _FAST_TIER_DISABLED_FEATURES)
    ):
        gen_config["routing_default_tier"] = "standard"


def _context_order(gen_config: Any) -> Dict[str, str]:
    """The order each track reads its results in, for the stage manifest.

    ``ranked`` is the retriever's (or reranker's) order: the retrieval track
    always scores it. ``lost_in_the_middle`` is context reordering's, best
    passages at both ends of the generator's context, which the generation
    track uses when the arm turns reordering on. A function of the arm's
    setting alone, so an arm that skips a track or reads no passages digests
    like its control in this stage.
    """
    reordered = bool(getattr(gen_config, "enable_context_reordering", False))
    return {
        "retrieval": "ranked",
        "generation": "lost_in_the_middle" if reordered else "ranked",
    }


#: Retrievers that return only passages sharing a term with the query.
_LEXICAL_RETRIEVERS = frozenset({"bm25", "splade", "sparse"})


def _short_retrieval(config: Dict[str, Any], retriever: Optional[str] = None) -> str:
    """What ran out of candidates in a short list, named for the arm that ran.

    The warning blamed "BM25 and SPLADE" on a dense speed run, where neither
    ran: there the corpus held fewer chunks than were requested.
    """
    if retriever:
        if retriever.lower() in _LEXICAL_RETRIEVERS:
            return (
                f"the {retriever} retriever returns only passages that share a term with the query"
            )
        return f"the {retriever} retriever returned all it found"
    if config.get("enable_hybrid_search"):
        lexical = (
            "SPLADE" if str(config.get("sparse_method", "bm25")).lower() == "splade" else "BM25"
        )
        return (
            f"hybrid search returns the dense and {lexical} candidates it finds, and the "
            f"corpus held fewer than were requested"
        )
    return (
        "dense search returns at most the chunks the corpus holds, and it held fewer "
        "than were requested (or similarity_threshold dropped some)"
    )


def _short_list_warning(
    short: int,
    exhausted: int,
    n_queries: int,
    k: int,
    overfetch: int,
    ran_short: str = "",
) -> str:
    """Why ``short`` queries scored fewer than ``k`` documents, and what would help.

    The warning used to blame merged chunks and advise raising the over-fetch
    for every short list. A lexical retriever returns only passages that share
    a term with the query, so a one-word NFCorpus query can match three
    documents in the whole corpus; no over-fetch changes that, and the advice
    made a correct BEIR number look deflated. ``ran_short`` names the
    retrieval that ran out (:func:`_short_retrieval`).
    """
    parts = [
        f"{short} of {n_queries} queries had fewer than {k} distinct documents, "
        f"which lowers @{k} metrics."
    ]
    if exhausted:
        why = ran_short or "the retriever found no more candidates"
        parts.append(
            f"For {exhausted} of them the retriever returned fewer results than were "
            f"requested: it ran out of candidates ({why}), and over-fetching does "
            f"not change that."
        )
    if short - exhausted:
        parts.append(
            f"For {short - exhausted} of them the full request came back and merged "
            f"into fewer documents; raise retrieval_chunk_overfetch (now "
            f"{overfetch}) if the corpus has more documents than that."
        )
    return " ".join(parts)


#: Above this share of failed answer generations, a task is failed, not scored.
_MAX_FAILED_GENERATION_RATE = 0.1


def max_failed_generation_rate() -> float:
    """``RAG_EVAL_MAX_FAILED_GENERATION_SHARE``, else 0.1: above it a task fails.

    A caller that applies its own rule to the flagged rows (the paper's runner,
    which keeps failed answers scored as abstentions up to a share it sets)
    sets 1 so only its rule decides.
    """
    raw = (os.environ.get("RAG_EVAL_MAX_FAILED_GENERATION_SHARE") or "").strip()
    return float(raw) if raw else _MAX_FAILED_GENERATION_RATE


class _StaleCorpusCleanupError(RuntimeError):
    """A partial corpus could not be removed before re-ingesting it."""


def _agentic_fell_back(agentic_requested: bool, search_results: List[Any]) -> bool:
    """Whether an agentic request was served by standard retrieval instead.

    The agentic tier stamps "comprehensive" on the first result it returns. A
    failed agentic run falls back to standard search and stamps
    "standard_fallback", and a query the router sent to another tier carries no
    stamp at all; both still return results, so an empty list is not the only
    sign of a fallback.
    """
    if not agentic_requested:
        return False
    if not search_results:
        return True
    first_chunk = getattr(search_results[0], "chunk", None)
    tier_used = (getattr(first_chunk, "metadata", None) or {}).get("_routing_tier_used")
    return tier_used != "comprehensive"


_TOP_LEVEL_KEYS = frozenset(
    {
        "name",
        "description",
        "benchmarks",
        "pipeline",
        "mode",
        "n_runs",
        "variance_source",
        "n_samples",
        "seed",
        "max_concurrency",
        "checkpoint_dir",
        "output_dir",
        "output_formats",
        "judge_model",
        "ingestion_per_config",
        "max_corpus_docs",
        "ingest_failure_tolerance",
        "tracks",
        "llm_cache",
        "prices",
    }
)
_PIPELINE_KEYS = frozenset(
    {
        "base_profile",
        "rerankers",
        "embedders",
        "chunkers",
        "query_enhancers",
        "generators",
        "config_overrides",
        "factorial",
    }
)


_FACTORIAL_KEYS = frozenset({"factor_a", "factor_b", "held_fixed"})
_BENCHMARK_KEYS = frozenset({"name", "split", "n_samples", "filters", "path"})


def runs_were_identical(task_results: Iterable[Any]) -> bool:
    """Whether every arm's repeated runs produced the same per-query scores.

    Retrieval with fixed models is deterministic, and significance tests pair
    by query, so then ``n_runs > 1`` multiplied the wall time and added no
    information. It matters when a stage samples: an LLM or an agentic step.
    """
    groups: Dict[tuple, List[Any]] = {}
    for r in task_results:
        if getattr(r, "error", None):
            continue
        groups.setdefault((r.benchmark_name, r.config_name), []).append(r)
    repeated = [g for g in groups.values() if len(g) > 1]
    if not repeated:
        return False

    def scores(r):
        return [
            {k: v for k, v in s.items() if not k.startswith("_") and "latency" not in k}
            for s in (r.per_sample_scores or [])
        ]

    return all(all(scores(r) == scores(g[0]) for r in g[1:]) for g in repeated)


def nothing_samples(task_results: Iterable[Any], tracks: Iterable[str]) -> bool:
    """Whether repeating this run would give the same numbers, by construction.

    True when only the retrieval track ran and no task made an LLM call (no
    agentic step, LLM reranker or query rewriter): retrieval with fixed models
    is deterministic. When the run has repeats, they must also have come out
    identical (`runs_were_identical`, the end-of-run note). Recorded as the
    run's ``nothing_samples``, so a single run of such a pipeline is a complete
    result: the docs recommend ``n_runs: 1`` for it, and the bundle's
    ``SINGLE_RUN`` warning, which ``--strict`` and the hub refused, is for runs
    with an LLM stage in the loop.
    """
    done = [r for r in task_results if not getattr(r, "error", None)]
    if not done or set(tracks or ()) != {"retrieval"}:
        return False
    if any(getattr(r, "system_llm_calls", 0) or getattr(r, "eval_llm_calls", 0) for r in done):
        return False
    groups: Dict[tuple, int] = {}
    for r in done:
        key = (r.benchmark_name, r.config_name)
        groups[key] = groups.get(key, 0) + 1
    return runs_were_identical(done) if any(n > 1 for n in groups.values()) else True


def _results_root() -> str:
    """``<data dir>/research/results``: it ignored ``LASAGNA_DATA_DIR`` and
    stayed under the home directory."""
    from lasagna.core import paths

    return str(paths.results_dir())


def _slug(name: str) -> str:
    """A folder name a shell can take unquoted: the free-text experiment name
    ("does it help?") made the printed path fail in zsh as a glob."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._")
    return slug or "experiment"


# Moved to lasagna.core._text so the CLI can check names before importing this
# module; kept here under its old name for the callers below.
from lasagna.core._text import did_you_mean as _did_you_mean  # noqa: E402


def _refuse_unknown(keys: Iterable[str], known: Iterable[str], where: str) -> None:
    """Refuse keys a section does not read, naming the likely intended one.

    An unknown key used to be dropped, at most with a warning among hundreds of
    log lines: ``rerankrs: [...]`` gave a one-arm run of the stock pipeline with
    exit 0, which reads exactly like a score for the component and is not one.
    """
    known = set(known)
    unknown = sorted(set(keys) - known)
    if not unknown:
        return
    parts = []
    for key in unknown:
        if where == "the top level" and key in _PIPELINE_KEYS:
            parts.append(f"{key!r} (a pipeline setting: put it under `pipeline:`)")
        else:
            parts.append(f"{key!r}{_did_you_mean(key, known)}")
    raise ValueError(
        f"Unknown key(s) at {where}: {', '.join(parts)}. Known: {', '.join(sorted(known))}."
    )


#: Keys whose value has one type, with the least a number may be. Checked
#: while the file is read: ``n_runs: lots`` failed later with "'str' object
#: cannot be interpreted as an integer", naming neither the file nor the key.
_TYPED_KEYS: Dict[str, tuple] = {
    "name": (str, None),
    "description": (str, None),
    "mode": (str, None),
    "n_runs": (int, 1),
    "n_samples": (int, 1),
    "seed": (int, None),
    "max_concurrency": (int, 1),
    "max_corpus_docs": (int, 0),
    "output_dir": (str, None),
    "checkpoint_dir": (str, None),
    "judge_model": (str, None),
    "ingestion_per_config": (bool, None),
    "benchmarks": (list, None),
    "output_formats": (list, None),
    "split": (str, None),
}

_TYPE_WORDS = {int: "a whole number", str: "a string", bool: "true or false", list: "a list"}


def _check_types(data: Dict[str, Any], where: str) -> None:
    """Raise ``ValueError`` for a key in ``data`` whose value has the wrong type or size."""
    for key, (kind, least) in _TYPED_KEYS.items():
        value = data.get(key)
        if value is None:
            continue
        wrong = isinstance(value, bool) and kind is not bool or not isinstance(value, kind)
        if wrong:
            raise ValueError(
                f"`{key}:` {where} takes {_TYPE_WORDS[kind]}, got {value!r}"
                + (f" (at least {least})" if least is not None else "")
                + "."
            )
        if least is not None and value < least:
            raise ValueError(f"`{key}:` {where} must be at least {least}, got {value}.")


def _parse_config(data: Dict[str, Any]) -> ExperimentConfig:
    """Parse a raw config dict into :class:`ExperimentConfig`."""
    if not isinstance(data, dict):
        # An empty file failed with "'NoneType' object is not iterable".
        what = (
            "the file is empty"
            if data is None
            else f"its top level is a {type(data).__name__}, not a mapping of keys"
        )
        raise ValueError(
            f"{what}. A sweep names at least `benchmarks:` and `pipeline:`; "
            "https://github.com/anonymous/lasagna/blob/main/examples/lasagna-plugin-template/sweep.yaml "
            "is a complete one."
        )
    _refuse_unknown(data, _TOP_LEVEL_KEYS, "the top level")
    _check_types(data, "at the top level")
    pipeline_raw = data.get("pipeline") or {}
    if not isinstance(pipeline_raw, dict):
        raise ValueError(f"`pipeline:` must be a mapping, got {type(pipeline_raw).__name__}")
    _refuse_unknown(pipeline_raw, _PIPELINE_KEYS, "`pipeline:`")
    if isinstance(pipeline_raw.get("factorial"), dict):
        _refuse_unknown(pipeline_raw["factorial"], _FACTORIAL_KEYS, "`pipeline.factorial:`")
    benchmarks = []
    for b in data.get("benchmarks", []):
        if isinstance(b, str):
            benchmarks.append(BenchmarkSpec(name=b))
        elif isinstance(b, dict):
            _refuse_unknown(
                b, _BENCHMARK_KEYS, f"benchmark {b.get('name') or b.get('path') or '?'!r}"
            )
            if "name" not in b and "path" not in b:
                raise ValueError(
                    f"A benchmark entry needs a `name` (a registered benchmark) or a "
                    f"`path` (a JSONL or CSV file or a BEIR folder of your own); got {b!r}"
                )
            if "path" in b and not (isinstance(b["path"], str) and b["path"].strip()):
                raise ValueError(f"A benchmark `path` must be a file or folder; got {b!r}")
            _check_types(b, f"in benchmark {b.get('name') or b.get('path')!r}")
            benchmarks.append(
                BenchmarkSpec(
                    name=b.get("name", ""),
                    split=b.get("split", "test"),
                    n_samples=b.get("n_samples"),
                    filters=b.get("filters", {}),
                    path=b.get("path", ""),
                )
            )

    pipeline_data = data.get("pipeline", {})
    factorial_data = pipeline_data.get("factorial") or {}
    factorial = FactorialSpec(
        factor_a=factorial_data.get("factor_a", ""),
        factor_b=factorial_data.get("factor_b", ""),
        held_fixed=factorial_data.get("held_fixed", {}) or {},
    )
    # Validated while reading the file, so a bad design fails before the first
    # corpus is ingested rather than after the last one.
    if factorial:
        factorial.validate()
    elif factorial_data:
        raise ValueError(
            "`pipeline.factorial` needs both `factor_a` and `factor_b`; "
            f"got {sorted(factorial_data)}."
        )

    pipeline = PipelineSweepSpec(
        base_profile=pipeline_data.get("base_profile", "standard"),
        rerankers=pipeline_data.get("rerankers", []),
        embedders=pipeline_data.get("embedders", []),
        chunkers=pipeline_data.get("chunkers", []),
        query_enhancers=pipeline_data.get("query_enhancers", []),
        generators=pipeline_data.get("generators", []),
        config_overrides=pipeline_data.get("config_overrides", []),
        factorial=factorial,
    )

    return ExperimentConfig(
        name=data.get("name", "experiment"),
        description=data.get("description", ""),
        benchmarks=benchmarks,
        pipeline=pipeline,
        # `auto`, matching ExperimentConfig.mode, research/README.md and the
        # eval skill -- all three of which document `auto` as the default.
        #
        # This read `"offline"`, the deprecated alias for `generation_only`. A
        # YAML that omitted `mode` therefore never constructed the pipeline and
        # never measured retrieval, so a reranker or embedder sweep written from
        # the documented config reference returned four identical numbers with
        # no indication why.
        mode=data.get("mode", "auto"),
        n_runs=data.get("n_runs", 1),
        # What repeated runs vary. Declared on ExperimentConfig, documented in
        # the shipped plugin template with a comment explaining why it matters,
        # read in three places -- and never parsed, so setting it in YAML did
        # nothing and every run measured pipeline nondeterminism whatever the
        # file said.
        variance_source=data.get("variance_source", "run"),
        n_samples=data.get("n_samples"),
        seed=data.get("seed", 42),
        max_concurrency=data.get("max_concurrency", 4),
        checkpoint_dir=data.get("checkpoint_dir", ""),
        output_dir=data.get("output_dir", ""),
        output_formats=data.get("output_formats", ["markdown", "json"]),
        judge_model=data.get("judge_model", ""),
        ingestion_per_config=data.get("ingestion_per_config", False),
        max_corpus_docs=data.get("max_corpus_docs", 0),
        ingest_failure_tolerance=_parse_ingest_tolerance(data.get("ingest_failure_tolerance")),
        tracks=_parse_tracks(data.get("tracks")),
        llm_cache=LLMCacheSettings.parse(data.get("llm_cache")),
        prices=PriceTable.parse(data.get("prices")),
    )


# ---------------------------------------------------------------------------
# Pipeline config generation
# ---------------------------------------------------------------------------


_TRACKS = ("retrieval", "generation")


def _parse_tracks(value: Any) -> List[str]:
    """The ``tracks:`` list, checked: a typo must not silently run nothing."""
    if value is None:
        return list(_TRACKS)
    tracks = [value] if isinstance(value, str) else list(value)
    unknown = sorted(set(tracks) - set(_TRACKS), key=str)
    if unknown or not tracks:
        from lasagna.core._text import did_you_mean

        named = "; ".join(f"{t!r} is not a track{did_you_mean(str(t), _TRACKS)}" for t in unknown)
        raise ValueError(
            f"tracks must be a non-empty subset of {list(_TRACKS)}; got {value!r}"
            + (f" ({named})" if named else "")
        )
    return [t for t in _TRACKS if t in tracks]


def _parse_ingest_tolerance(value: Any) -> float:
    """``ingest_failure_tolerance:``, a share of the corpus from 0 to 0.1."""
    from ._fast_ingest import _MAX_CHUNK_FAILURE_RATE

    if value is None:
        return 0.0
    try:
        share = float(value)
    except (TypeError, ValueError):
        share = -1.0
    if isinstance(value, bool) or not 0.0 <= share <= _MAX_CHUNK_FAILURE_RATE:
        raise ValueError(
            f"ingest_failure_tolerance is the share of corpus documents that may fail to "
            f"ingest, from 0 to {_MAX_CHUNK_FAILURE_RATE} (ingestion stops above that); "
            f"got {value!r}"
        )
    return share


def _ingest_gap(
    corpus_ids: Iterable[str], valid_to_corpus: Dict[str, str], failed_valid_ids: Iterable[str]
) -> Optional[Dict[str, Any]]:
    """What a corpus is missing after ingestion, or None when nothing is.

    The counts and a digest of the ingested ids go into the comparability key
    (``corpus_ingest_gap``), so a partial corpus never shares a leaderboard
    group with the complete one; the first failures are for the reader.
    """
    failed = sorted({valid_to_corpus.get(v, v) for v in failed_valid_ids})
    if not failed:
        return None
    every = sorted(set(corpus_ids))
    ingested = sorted(set(every) - set(failed))
    return {
        "documents": len(every),
        "ingested": len(ingested),
        "failed": len(failed),
        "ingested_digest": hashlib.sha256("\n".join(ingested).encode()).hexdigest()[:16],
        "first_failed": failed[:5],
    }


def _partial_corpus_refusal(gap: Optional[Dict[str, Any]], tolerance: float) -> Optional[str]:
    """Why a task on a partial corpus must not run, or None.

    Under evaluation (strict stages) a corpus missing more documents than the
    experiment's ``ingest_failure_tolerance`` allows fails the task: up to 10%
    of documents could fail to chunk, and the run scored the rest under the
    benchmark's name, and later runs reused that partial corpus.
    """
    from lasagna.core.strict import strict_stages

    from ._fast_ingest import _MAX_CHUNK_FAILURE_RATE

    if not gap or not strict_stages() or gap["failed"] <= tolerance * gap["documents"]:
        return None
    needed = -(-gap["failed"] * 1000 // gap["documents"]) / 1000  # rounded up
    accept = (
        f", or accept the partial corpus with `ingest_failure_tolerance: {needed}` in the "
        f"experiment file; its results then get a comparability key of their own"
        if needed <= _MAX_CHUNK_FAILURE_RATE
        else ""
    )
    return (
        f"{gap['failed']} of {gap['documents']} corpus documents could not be ingested "
        f"(first: {', '.join(gap['first_failed'])}; the log has each reason), so this task "
        f"would score a partial corpus. Fix those documents or the chunker and run "
        f"again{accept}."
    )


def _generate_pipeline_configs(spec: PipelineSweepSpec) -> List[Dict[str, Any]]:
    """Generate Cartesian product of pipeline component variants.

    Returns a list of ``{name: str, overrides: dict, profile: str}`` dicts.
    The ``profile`` key tells downstream code which base profile to load.
    """
    profile = spec.base_profile or "standard"

    # A factorial is its own branch, ahead of both the override list and the
    # dimension lists. It emits override-style configs -- the only shape that
    # can express a boolean "off" -- but with chosen names, so the four cells
    # are identifiable in a leaderboard instead of arriving as `config_0..3`.
    if spec.factorial:
        return [
            {"name": cell["name"], "overrides": cell["overrides"], "profile": profile}
            for cell in spec.factorial.cells()
        ]

    if spec.config_overrides:
        # The component lists used to be dropped here without a word when
        # config_overrides was also given (the natural way to add
        # enable_reranking for a reranker sweep), so the sweep never ran.
        _lists = {
            name: getattr(spec, name)
            for name in ("rerankers", "embedders", "chunkers", "query_enhancers", "generators")
            if getattr(spec, name)
        }
        if _lists:
            raise ValueError(
                f"pipeline sets both config_overrides and {sorted(_lists)}; the lists would "
                f"be ignored. Put each component in its own config_overrides entry "
                f"(for example {{name: mine, reranker: my_reranker}})."
            )
        # Explicit overrides take precedence — copy to avoid mutating caller
        configs = []
        seen_names: Dict[str, int] = {}  # (name, profile) → first index
        for i, override in enumerate(spec.config_overrides):
            override = dict(override)  # shallow copy to avoid mutating original
            name = override.pop("name", f"config_{i}")
            # Allow per-override profile; fall back to spec-level
            cfg_profile = override.pop("profile", profile)

            # Auto-derive per-model collection name for embedding experiments.
            # Must happen BEFORE config_hash is computed so that corpus cache
            # keys and session IDs are unique per embedding model.
            if "embedding_model" in override or "embedding_dim" in override:
                override.setdefault(
                    "collection_name",
                    _embedder_collection_name(
                        override.get("embedding_model"), override.get("embedding_dim")
                    ),
                )

            # Validate name uniqueness — duplicate names cause checkpoint
            # collisions (config_hash in task_key guards correctness, but
            # human-readable names should still be distinct).
            identity = f"{name}|{cfg_profile}"
            if identity in seen_names:
                logger.warning(
                    f"Duplicate pipeline config name '{name}' (profile='{cfg_profile}') "
                    f"at index {i} (first seen at index {seen_names[identity]}). "
                    f"Checkpoint keys include a content hash so correctness is "
                    f"preserved, but distinct names improve readability."
                )
            else:
                seen_names[identity] = i

            configs.append({"name": name, "overrides": override, "profile": cfg_profile})
        return configs

    # Build sweep dimensions
    dimensions: Dict[str, List[str]] = {}
    if spec.rerankers:
        dimensions["reranker"] = spec.rerankers
    if spec.embedders:
        dimensions["embedder"] = spec.embedders
    if spec.chunkers:
        dimensions["chunker"] = spec.chunkers
    if spec.query_enhancers:
        dimensions["query_enhancer"] = spec.query_enhancers
    if spec.generators:
        dimensions["generator"] = spec.generators

    # `null` in a dimension list reads as "the feature off" and is not.
    #
    # It survives into the config name and into `config_overrides`, so the arm
    # looks like a treatment, but `_apply_overrides_to_pipeline` skips a None
    # component and the pipeline keeps the profile's default. When the profile
    # already has the feature off, the two arms are byte-identical -- and the
    # sweep reads as evidence that the technique does not help. The shipped
    # `beir_sweep.yaml` had exactly this in it.
    #
    # A feature is turned off by its flag, in a `factorial` or an explicit
    # `config_overrides` entry, and then the off level is recorded.
    for key, values in dimensions.items():
        if any(v is None for v in values):
            raise ValueError(
                f"`{key}` contains a null entry. A null does not disable the stage: "
                f"it leaves the profile's default in place, so that arm may be "
                f"identical to another one and nothing will say so. To compare "
                f"on against off, use a `factorial` over the boolean flag "
                f"(e.g. `enable_reranking`), which records both levels."
            )

    if not dimensions:
        return [{"name": profile, "overrides": {}, "profile": profile}]

    # Cartesian product
    keys = sorted(dimensions.keys())
    value_lists = [dimensions[k] for k in keys]
    configs = []
    for combo in product(*value_lists):
        overrides = dict(zip(keys, combo))
        name = "_".join(f"{k}={v}" for k, v in sorted(overrides.items()))
        configs.append({"name": name, "overrides": overrides, "profile": profile})

    return configs


# ---------------------------------------------------------------------------
# Experiment class
# ---------------------------------------------------------------------------


class Experiment:
    """Orchestrates a benchmark experiment from config to results.

    Generates the Cartesian product of (benchmarks x pipeline_configs x runs),
    executes them via :class:`BenchmarkRunner`, and returns
    :class:`BenchmarkResults`.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        eval_fn: Optional[Callable] = None,
    ) -> None:
        self.config = config
        self._eval_fn = eval_fn
        # What the judge was last validated under (see preflight_judge); None
        # when no validation is pending for run() to skip.
        self._judge_checked: Optional[tuple] = None

    def preflight_judge(self) -> None:
        """Validate the judge now, so the caller can fail before any work starts.

        The CLI calls this beside its generator check. ``run()`` then skips its
        own check once, rather than probing the judge a second time. The record
        is consumed by that run, and is ignored if the judge's model, endpoint
        or key changed since, so it cannot excuse a later run or another
        configuration. A no-op where no judge is needed (retrieval-only runs,
        a custom ``eval_fn``).

        Raises:
            RuntimeError: the judge cannot be built or reached; the message
                names the model and the variables to set.
        """
        if self._eval_fn is not None:
            return
        if "generation" not in _parse_tracks(self.config.tracks) and any(
            getattr(b, "path", "") for b in self.config.benchmarks
        ):
            # Local data files are only registered during generate_tasks();
            # register them here so resolve_mode() sees their corpus instead of
            # falling back to generation_only for an unknown benchmark name.
            from .benchmarks.adapters.local_files import prepare_local_benchmarks

            prepare_local_benchmarks(
                self.config.benchmarks, self.config.base_dir, self.config.tracks
            )
        if not _should_check_judge(self.config, self._eval_fn):
            return
        fingerprint = _judge_fingerprint(_resolve_judge_model(self.config))
        if self._judge_checked == fingerprint:
            return
        _check_judge_llm(fingerprint[0])
        self._judge_checked = fingerprint

    @classmethod
    def from_file(cls, path: str, eval_fn: Optional[Callable] = None) -> "Experiment":
        """Load experiment config from YAML or TOML (auto-detected by extension)."""
        p = Path(path)
        ext = p.suffix.lower()
        if ext in (".yaml", ".yml"):
            data = _load_yaml(str(p))
        elif ext == ".toml":
            data = _load_toml(str(p))
        else:
            raise ValueError(f"Unsupported config format: {ext} (use .yaml or .toml)")

        config = _parse_config(data)
        config.base_dir = str(p.resolve().parent)
        return cls(config=config, eval_fn=eval_fn)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], eval_fn: Optional[Callable] = None) -> "Experiment":
        """Create experiment from a raw config dict."""
        return cls(config=_parse_config(data), eval_fn=eval_fn)

    def generate_tasks(self) -> List[BenchmarkTask]:
        """Generate all benchmark tasks (Cartesian product)."""
        cfg = self.config
        # Entries given as a `path` are read, validated and registered under a
        # name carrying their content hash, before any model loads.
        from .benchmarks.adapters.local_files import prepare_local_benchmarks

        prepare_local_benchmarks(cfg.benchmarks, cfg.base_dir, cfg.tracks)
        _check_benchmarks_exist(cfg.benchmarks)
        pipeline_configs = _generate_pipeline_configs(cfg.pipeline)
        tasks: List[BenchmarkTask] = []

        # Ingestion always runs the built-in chunker and document processor,
        # so an arm naming another one shared the default corpus and reported
        # its number. This was a warning in live mode only, and the default
        # mode (auto) printed nothing.
        all_override_keys: set = set()
        for pc in pipeline_configs:
            all_override_keys.update(pc["overrides"].keys())
        unsweepable = sorted(all_override_keys & _UNSWEEPABLE_COMPONENTS)
        if unsweepable:
            raise ValueError(
                f"Experiments cannot swap {unsweepable}: benchmark corpora are loaded "
                f"as text, so a document processor never runs on them and every arm "
                f"would measure the same corpus. Check one on your own files with "
                f"`lasagna component validate`."
            )
        if "agentic_pipeline" in all_override_keys:
            logger.warning(
                "agentic_pipeline arms change generation metrics only: retrieval "
                "metrics are measured on the standard tier for every arm."
            )
        _check_profiles(pipeline_configs, cfg.pipeline.base_profile)
        _check_override_keys(pipeline_configs)
        _check_override_values(pipeline_configs)
        _load_component_references(pipeline_configs, [cfg.base_dir] if cfg.base_dir else [])
        _check_components_exist(pipeline_configs)
        _check_components_conform(pipeline_configs)
        _check_no_rag_arms(pipeline_configs, cfg.tracks)

        for bench_spec in cfg.benchmarks:
            for pipe_cfg in pipeline_configs:
                for run_idx in range(cfg.n_runs):
                    n_samples = bench_spec.n_samples or cfg.n_samples
                    task = BenchmarkTask(
                        benchmark_name=bench_spec.name,
                        config_name=pipe_cfg["name"],
                        config_overrides=dict(
                            pipe_cfg["overrides"]
                        ),  # copy to avoid cross-task mutation
                        run_index=run_idx,
                        split=bench_spec.split,
                        n_samples=n_samples,
                        seed=cfg.seed,
                        mode=cfg.mode,
                        profile=pipe_cfg.get("profile", "standard"),
                        filters=bench_spec.filters,
                        max_corpus_docs=cfg.max_corpus_docs,
                        ingest_failure_tolerance=cfg.ingest_failure_tolerance,
                        variance_source=cfg.variance_source,
                        tracks=(tuple(cfg.tracks) if list(cfg.tracks) != list(_TRACKS) else None),
                    )
                    tasks.append(task)

        _set_resume_fingerprints(cfg, tasks)
        return tasks

    async def run(
        self,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> BenchmarkResults:
        """Execute the experiment and return results.

        A run that stops before writing results leaves no empty folder behind
        (see :func:`_tidy_run_folder`).

        Args:
            progress_callback: Optional ``(completed, total, task_key) -> None``.

        Returns:
            :class:`BenchmarkResults` with all task outcomes.
        """
        global _active_judge_model
        try:
            return await self._run(progress_callback)
        finally:
            _active_judge_model = None
            self._judge_checked = None  # a preflight covers one run
            _tidy_run_folder(self.config)

    async def _run(
        self,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> BenchmarkResults:
        cfg = self.config
        _refuse_a_held_store()
        output_dir = cfg.effective_output_dir()
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Starting experiment '{cfg.name}' "
            f"({len(cfg.benchmarks)} benchmarks, "
            f"{cfg.n_runs} {'run' if cfg.n_runs == 1 else 'runs'}, mode={cfg.mode})"
        )

        # Checkpoint manager
        cp_dir = cfg.checkpoint_dir or output_dir
        checkpoint = CheckpointManager(cp_dir)

        # Generate tasks
        tasks = self.generate_tasks()
        logger.info(f"Generated {len(tasks)} tasks")

        # Set judge model for offline eval (module-level so _eval_offline can read it)
        # RAG_EVAL_JUDGE_MODEL env var takes precedence over YAML judge_model so
        # operators can override the model without editing YAML files (e.g. for OpenRouter).
        # After the tasks: a local benchmark file is named only then, and
        # whether the run writes answers depends on its mode.
        global _active_judge_model
        _active_judge_model = _resolve_judge_model(cfg)
        if _active_judge_model:
            logger.info(f"Judge model: {_active_judge_model}")
        # Said once, before any work: a model that takes no temperature makes
        # repeated runs differ, and n_runs is how a reader learns by how much.
        if _writes_answers(cfg):
            for note in _sampling_notes():
                logger.warning(note)

        # Offline, a benchmark whose data is not cached fails here, once, rather
        # than in every task with the same "dataset_info.json not found".
        problem = _offline_dataset_problem([t.benchmark_name for t in tasks])
        if problem is not None:
            raise problem

        # Validate the judge once per run before any corpus is ingested or any
        # answer is generated (#96).
        if _should_check_judge(cfg, self._eval_fn) and self._judge_checked != _judge_fingerprint(
            _active_judge_model
        ):
            await asyncio.to_thread(_check_judge_llm, _active_judge_model)

        # Pre-register corpus ref counts for live mode.
        # With max_concurrency=1 tasks run sequentially; without this,
        # task N releases (and deletes) the corpus before task N+1 runs.
        if cfg.mode == "live":
            await _pre_register_corpus_refs(tasks)

        # Select eval function
        eval_fn = self._eval_fn or _default_eval_fn
        cache_settings = LLMCacheSettings.parse(cfg.llm_cache).resolved()
        cache_totals = CacheStats()
        eval_fn = _with_llm_cache(eval_fn, cache_settings, cache_totals)
        prices = PriceTable.parse(cfg.prices)
        if prices is not None:
            from .cost import with_cost_estimate

            eval_fn = with_cost_estimate(eval_fn, prices)

        # Agentic search reads part of its settings from the corpus session,
        # which the arms of a sweep share, so an agentic arm running beside a
        # task with other settings could read them. Such a sweep runs one task
        # at a time; tasks that all carry the same settings (the runs of one
        # arm, one process per agentic arm) keep their concurrency. Pacing
        # against an endpoint's quota is the shared LLM limiter's job
        # (RAG_EVAL_LLM_RPM / RAG_EVAL_LLM_TPM), not this one's.
        concurrency = cfg.max_concurrency
        if concurrency > 1 and _agentic_settings_can_leak(tasks):
            logger.warning(
                f"Running agentic arms one at a time (max_concurrency {concurrency} -> 1): "
                f"they share the corpus session's settings with tasks configured otherwise. "
                f"Run one process per agentic arm to run its tasks concurrently."
            )
            concurrency = 1

        # Run
        runner = BenchmarkRunner(max_concurrency=concurrency)
        task_results = await runner.run_tasks(
            tasks=tasks,
            eval_fn=eval_fn,
            checkpoint=checkpoint,
            progress_callback=progress_callback,
        )

        # Build results
        results = BenchmarkResults(
            task_results=task_results,
            experiment_name=cfg.name,
            experiment_config=_run_metadata(cfg, concurrency=concurrency),
        )
        # The commit of each model the tasks ran, read from the local cache.
        from .run_provenance import component_provenance, model_revisions, models_used

        task_rows = [r.to_dict() for r in task_results]
        results.experiment_config["model_revisions"] = model_revisions(
            models_used(task_rows, results.experiment_config)
        )
        # The paper and claimed numbers of each component that declared them,
        # so a results table can show the claim beside what was measured.
        results.experiment_config["components"] = component_provenance(task_rows)
        # How much of this run was replayed, so a fast run can be read as one.
        results.experiment_config["llm_cache"] = cache_settings.record(cache_totals)
        # How the model calls were paced, and how often an endpoint pushed back.
        from lasagna.core.rate_limiter import get_llm_limiter

        _lim = get_llm_limiter()
        from lasagna.core.config import eval_recording_settings
        from lasagna.core.rate_limiter import llm_model_stats

        _rec_settings = eval_recording_settings()
        results.experiment_config["llm_limiter"] = {
            "requests_per_minute": _lim.requests_per_minute,
            "tokens_per_minute": _lim.tokens_per_minute,
            **_lim.stats,
            "timeout_s": _rec_settings.llm_timeout_s,
            "max_retries": _rec_settings.llm_max_retries,
            "share": _rec_settings.llm_share,
            # Per model: its in-flight cap, peak, attempts, timeouts and
            # retried failures, over the whole run.
            "by_model": llm_model_stats(),
        }
        # Whether one run is the whole answer (see nothing_samples).
        results.experiment_config["nothing_samples"] = nothing_samples(task_results, cfg.tracks)
        if prices is not None:
            # The table and the rates behind every cost_usd_estimate.
            from .cost import generator_model_name, judge_model_name

            # The judge's rates only for a run that wrote answers to judge.
            results.experiment_config["cost_estimate"] = prices.record(
                [generator_model_name()] + ([judge_model_name()] if _writes_answers(cfg) else [])
            )

        # Save outputs
        _save_outputs(results, output_dir, cfg.output_formats)

        if task_results and len(results.failed_tasks) == len(task_results):
            # Library logs are off by default, so from Python a run where every
            # task failed returned in seconds with nothing on screen.
            first = results.failed_tasks[0]
            warnings.warn(
                f"All {len(task_results)} task(s) of '{cfg.name}' failed. First: "
                f"{first.task_key}: {first.error}. See results.failed_tasks.",
                RuntimeWarning,
                stacklevel=3,  # past run(), as before it delegated to _run()
            )

        logger.info(
            f"Experiment '{cfg.name}' complete: "
            f"{results.total_tasks} tasks, "
            f"{len(results.failed_tasks)} failed"
        )

        return results


#: The report's primary column, chosen as `results per-query` chooses its first.
_pick_primary_metric = primary_metric


def base_profiles_line(tasks: Iterable["BenchmarkTask"]) -> str:
    """``Base profile: standard, for every arm ...``: the profile each arm starts from.

    `lasagna benchmark run` starts from speed and a sweep file without
    ``base_profile:`` from standard, and neither the dry run nor the run
    header said which an arm used.
    """
    profiles = {t.config_name: t.profile or "standard" for t in tasks}
    if len(set(profiles.values())) == 1:
        (profile,) = set(profiles.values())
        return (
            f"Base profile: {profile}, for every arm (pipeline.base_profile, standard when "
            f"unset; an arm's own profile: wins)"
        )
    return "Base profiles: " + ", ".join(f"{arm} from {p}" for arm, p in profiles.items())


def _tidy_run_folder(cfg: "ExperimentConfig") -> None:
    """After a run: drop what holds nothing, and say what a stopped run left.

    A run refused before any task (a dataset not cached offline, say) left
    ``results/<name>_<time>/.checkpoints``, empty, for each attempt. An empty
    checkpoint folder is removed; so is the run's own timestamped folder when
    it holds nothing else (a folder named by ``output_dir`` is kept). A run
    that stopped with finished tasks checkpointed and no results.json keeps
    them, and says so: ``--resume`` continues from them.
    """
    out = Path(cfg.effective_output_dir())
    checkpoints = Path(cfg.checkpoint_dir or out) / ".checkpoints"
    finished = len(list(checkpoints.glob("*.json"))) if checkpoints.is_dir() else 0
    try:
        if checkpoints.is_dir() and not finished:
            checkpoints.rmdir()
        if (out / "results.json").exists():
            return
        if finished:
            logger.warning(
                f"The run stopped before writing results. {out} holds {finished} finished "
                f"task(s) as checkpoints: run the same command with --resume to continue "
                f"from them."
            )
        elif not cfg.output_dir and out.is_dir() and not any(out.iterdir()):
            out.rmdir()
    except OSError as exc:  # tidying must never hide why the run stopped
        logger.debug(f"Could not tidy {out}: {exc}")


def _save_outputs(
    results: BenchmarkResults,
    output_dir: str,
    formats: List[str],
) -> None:
    """Write experiment outputs to the output directory."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if "json" in formats:
        results.save(str(out / "results.json"))

    if "markdown" in formats:
        # Write a report for each available metric
        metrics = results.get_metric_names()
        primary_metric = _pick_primary_metric(metrics)
        report = results.to_markdown(primary_metric)
        (out / "report.md").write_text(report)
        logger.info(f"Markdown report saved to {out / 'report.md'}")

    if "latex" in formats:
        metrics = results.get_metric_names()
        primary_metric = _pick_primary_metric(metrics)
        latex = results.to_latex(primary_metric)
        (out / "table.tex").write_text(latex)
        logger.info(f"LaTeX table saved to {out / 'table.tex'}")


#: ``generation_only`` is the honest name for what used to be called
#: ``offline``: it does not run the retrieval pipeline at all, it scores gold
#: context with an LLM judge. The old name implied "no network", which it never
#: meant -- it calls a judge model -- and implied the pipeline was involved,
#: which it never was. ``offline`` stays accepted as an alias.
#:
#: ``auto`` picks ``live`` when the benchmark can supply a corpus and
#: ``generation_only`` when it cannot, and says which it chose and why. It is
#: the default because the previous default silently produced numbers that did
#: not measure what the caller asked about.
def _run_metadata(cfg: "ExperimentConfig", concurrency: Optional[int] = None) -> Dict[str, Any]:
    """Everything needed to situate this run, beside the numbers.

    The previous version recorded four fields -- mode, n_runs, seed, and the
    benchmark names -- which is not enough to tell whether two results files
    are describing the same experiment. Missing were the library versions and
    hardware that move a metric, the resolved sweep (a one-way config hash
    cannot be read back), the judge model, and the split.
    """
    from datetime import datetime, timezone

    from lasagna.core.provenance import capture, redact

    from .bundle import METRICS_VERSION
    from .run_provenance import determinism_label, package_version, rag_overrides

    _generates = _writes_answers(cfg)
    meta: Dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_name": cfg.name,
        "description": cfg.description,
        # Requested mode; each result carries what it actually resolved to.
        "mode": cfg.mode,
        "n_runs": cfg.n_runs,
        "seed": cfg.seed,
        "variance_source": cfg.variance_source,
        # Never "reproducible" (see seeding.py). Tasks seed the process-wide
        # generators, so only one task at a time keeps each task's draws its own.
        "determinism": determinism_label(
            cfg.max_concurrency if concurrency is None else concurrency
        ),
        # What the numbers were computed under: the metric definitions, the
        # package, and the settings the environment overrode (redacted).
        "metrics_version": METRICS_VERSION,
        "package_version": package_version(),
        "rag_overrides": rag_overrides(),
        "max_concurrency": cfg.max_concurrency,
        "benchmarks": [
            {
                "name": b.name,
                "split": b.split,
                "n_samples": b.n_samples,
                "filters": b.filters,
                # Data of your own: where it was read from. The hash in the
                # name says what it was; this says which file to open again.
                **({"path": _recorded_data_path(b.path, cfg.base_dir)} if b.path else {}),
            }
            for b in cfg.benchmarks
        ],
        # The sweep as resolved, not as a hash. A config_hash is one-way, so a
        # reader of the results file could not recover what was varied.
        "pipeline": {
            "base_profile": cfg.pipeline.base_profile,
            "rerankers": list(cfg.pipeline.rerankers),
            "embedders": list(cfg.pipeline.embedders),
            "chunkers": list(cfg.pipeline.chunkers),
            "query_enhancers": list(cfg.pipeline.query_enhancers),
            "generators": list(cfg.pipeline.generators),
            "config_overrides": list(cfg.pipeline.config_overrides),
        },
        # The judge and the embedder behind answer_similarity only score
        # answers: a run that writes none names neither, so the environment's
        # judge neither flags it UNRESOLVED_JUDGE_ALIAS nor splits it from an
        # identical run on a leaderboard.
        "judge_model": (_active_judge_model or cfg.judge_model or None) if _generates else None,
        # Whether temperature reached the generator and the judge. A model that
        # takes none ("provider-default") samples between runs however the
        # pipeline is configured. None for a run that writes no answers.
        "sampling": _sampling_record() if _generates else None,
        # A different embedder gives different answer_similarity numbers, so
        # it belongs in the comparability key of a run that generates.
        "similarity_model": _similarity_model_for_record() if _generates else None,
        "max_corpus_docs": cfg.max_corpus_docs,
        "ingest_failure_tolerance": cfg.ingest_failure_tolerance,
        "tracks": list(cfg.tracks),
        # How rows are recorded and model calls paced (RAG_EVAL_*), and the
        # full commit that ran.
        "recording": _recording_record(),
        "environment": capture(),
        # The system under test. Five of the fourteen comparability-key fields
        # are sourced from here, and without it they are all None -- which means
        # two runs on *different embedding models* hash to the same key and get
        # ranked in the same leaderboard table. A key that cannot tell those
        # apart is worse than no key, because it looks like it can.
        #
        # These are the base-profile values, resolved from the profile this run
        # actually named -- not from the process-global config, which no run
        # uses and which made a speed-profile run report the operator's
        # settings file instead of its own embedder.
        #
        # When a sweep varies one of them the arms still share this block, which
        # is correct: the varied stage is deliberately excluded from the key and
        # recorded in varied_dimensions, so the arms belong in one group by
        # construction.
        "system": _system_under_test(cfg.pipeline.base_profile),
    }
    return redact(meta)


def _recording_record() -> Dict[str, Any]:
    """The recording settings and the full commit, for the run metadata."""
    from lasagna.core.config import eval_recording_settings
    from lasagna.core.provenance import full_git_commit

    return {**eval_recording_settings().record(), **full_git_commit()}


def _offline_dataset_problem(benchmark_names: List[str]):
    """The `DatasetNotCached` error for these benchmarks, or None (see `missing_offline_datasets`)."""
    from .datasets import hf_repos, missing_offline_datasets

    repos = {}
    for name in dict.fromkeys(benchmark_names):
        try:
            adapter = benchmark_registry.get(name)
        except Exception:  # noqa: BLE001 - local data has no registry entry to look up
            adapter = None
        repos[name] = hf_repos(name, adapter)
    return missing_offline_datasets(repos)


def _recorded_data_path(path: str, base_dir: str) -> str:
    """A local benchmark's ``path`` as the run metadata records it.

    Relative to the sweep file's folder (the working directory for `benchmark
    run`), however it was written. Never absolute: the run metadata goes into
    bundles, which are published, and the path redaction only knows the home
    and temp folders, so ``/data/acme/faq.jsonl`` would have been published as
    written. A file on another Windows drive is recorded by its name alone.
    """
    from .benchmarks.adapters.local_files import resolve_data_path

    full = resolve_data_path(path, base_dir)
    root = Path(base_dir).resolve() if base_dir else Path.cwd().resolve()
    try:
        return Path(os.path.relpath(full, root)).as_posix()
    except ValueError:  # no relative path between two drives
        return full.name


def _resolve_profile_config(base_profile: Optional[str]) -> Optional[Any]:
    """The named profile's configuration, or ``None`` if it cannot be resolved.

    ``_system_under_test`` used to read the process-global ``rag_config``, which
    is not what any run uses: every override path in this harness is
    session-scoped (``sp.set_config_overrides``), and ``from_profile`` stores
    the profile on the pipeline instance. The global is never mutated. So a
    ``speed``-profile run (all-MiniLM-L6-v2 @ 384) published
    ``held_fixed.embedder_model = BAAI/bge-m3, embedder_dim = 1024`` -- whatever
    happened to be in the operator's settings file.

    Five of the fourteen comparability-key fields come from that block, so two
    runs on *different embedding models* hashed to the same key, passed
    ``lasagna results validate``, and were ranked in one leaderboard table. The
    comment six lines above the call site says exactly why that is worse than
    having no key at all.
    """
    if not base_profile:
        return None
    try:
        from lasagna.core.session_config import get_knowledge_config_manager

        mgr = get_knowledge_config_manager()
        # `_default_profiles` and not `list_profiles()`: the latter returns
        # {name, description, builtin} metadata dicts with no config on them, so
        # reading `.config` off one silently yields None for every profile.
        # This is the same lookup `KnowledgePipeline.from_profile` performs.
        profile = next(
            (p for p in mgr._default_profiles if getattr(p, "name", None) == base_profile),
            None,
        )
    except Exception:  # pragma: no cover - provenance must never break a bundle
        return None
    if profile is None:
        return None
    return getattr(profile, "config", None)


def _system_under_test(base_profile: Optional[str] = None) -> Dict[str, Any]:
    """Resolved pipeline configuration, for the held-fixed block.

    Read defensively: a missing field must land as ``None`` rather than raise,
    because a bundle that fails to build is worse than one with a gap a reader
    can see. The same principle decides the fallback below: when the profile
    cannot be resolved these fields are ``None`` rather than the machine's
    global defaults, because a visible gap is honest and a confident wrong
    value is not.
    """
    from .stages import CHUNKER_DISPATCH_KEYS, effective_chunking_strategy

    profile_config = _resolve_profile_config(base_profile)

    try:
        from lasagna.core.config import rag_config
    except Exception:  # pragma: no cover - config import is exercised everywhere
        return {}

    def _from_profile(name: str) -> Any:
        """`RAGProfile.config` is a plain dict, not a config object.

        Reading it with `getattr` returns None for every field, which is how
        this looked fixed while still reporting the global: `speed` pins
        ``all-MiniLM-L6-v2`` at 384 and `standard` pins ``BAAI/bge-m3`` at 1024,
        and both published 1024.
        """
        if isinstance(profile_config, dict):
            return profile_config.get(name)
        return getattr(profile_config, name, None)

    def _get(name: str) -> Any:
        if profile_config is not None:
            value = _from_profile(name)
            if value is not None:
                return value
            # A profile that genuinely does not pin this field inherits it, so
            # the global is the right answer for that field specifically.
            return getattr(rag_config, name, None)
        if base_profile:
            # A profile was named and could not be resolved. Reporting the
            # global here is what produced the wrong key; say nothing instead.
            return None
        return getattr(rag_config, name, None)

    # Agentic prompt and per-node model overrides. Without these, two agentic
    # runs differing in the prompt that decides whether an answer is grounded
    # record nothing to tell them apart and compare as the same system.
    try:
        from lasagna.agentic.prompts import active_prompt_fingerprint

        prompt_fp = active_prompt_fingerprint(rag_config)
    except Exception:  # pragma: no cover - never break a bundle over provenance
        prompt_fp = {}

    try:
        from lasagna.retrieval.search.hybrid import STEMMER_AVAILABLE as bm25_stemming
    except Exception:  # pragma: no cover - hybrid search always importable here
        bm25_stemming = None

    return {
        "bm25_stemming": bm25_stemming,
        "agentic_prompts": prompt_fp,
        "agentic_models": dict(_get("agentic_models") or {}),
        "embedder_model": _get("embedding_model"),
        "embedder_dim": _get("embedding_dim"),
        # What runs, as a task records it: a structural setting decides it.
        "chunker": effective_chunking_strategy({k: _get(k) for k in CHUNKER_DISPATCH_KEYS}),
        "chunk_size": _get("chunk_size"),
        "chunk_overlap": _get("chunk_overlap"),
        "retriever_top_k": _get("rerank_top_k"),
        "vector_backend": _get("vector_backend"),
    }


_VALID_MODES = frozenset({"auto", "live", "generation_only", "offline"})

#: Deprecated spellings mapped to their replacement.
_MODE_ALIASES = {"offline": "generation_only"}


def resolve_mode(mode: str, benchmark_name: str) -> tuple[str, str]:
    """Resolve ``mode`` for one benchmark. Returns ``(mode, reason)``.

    The reason is recorded alongside the results, because "which mode did this
    number come from" is the first question anyone comparing two runs has to
    answer, and inferring it later from a metric name is guesswork.
    """
    canonical = _MODE_ALIASES.get(mode, mode)

    if canonical != "auto":
        if canonical == "offline":  # pragma: no cover - alias maps above
            canonical = "generation_only"
        return canonical, "requested explicitly"

    try:
        from .benchmarks import benchmark_registry

        adapter = benchmark_registry.get(benchmark_name)
        supports_live = adapter.load_corpus is not None and _adapter_has_corpus(adapter)
    except Exception as exc:  # unknown benchmark: let the task fail with a real error
        return "generation_only", f"could not inspect benchmark ({type(exc).__name__})"

    if supports_live:
        if getattr(adapter, "pools_gold_context", False) and (
            type(adapter).load_corpus is _BASE_LOAD_CORPUS
        ):
            return (
                "live",
                "corpus pooled from the samples' own gold context, so retrieval "
                "can be measured, but against gold passages only, which is an "
                "easier task than the published benchmark",
            )
        return "live", "benchmark provides a corpus, so retrieval can be measured"
    return (
        "generation_only",
        "benchmark provides no corpus, so retrieval cannot be measured; "
        "scoring generation against gold context instead",
    )


def _adapter_has_corpus(adapter: Any) -> bool:
    """Whether retrieval can be measured on this benchmark at all.

    Two ways to qualify: the adapter ships a real corpus (it overrides
    ``load_corpus``), or its samples carry inline gold context that pools into
    one (``pools_gold_context``). The second takes eight benchmarks from
    generation-only to something a retriever can be measured on -- at the cost
    of an easier task, which ``corpus_provenance`` records and the comparability
    key enforces.

    Checked by comparing against the base implementation rather than by calling
    it: calling downloads the corpus, and mode resolution has to be cheap enough
    to run while planning a sweep.
    """
    if type(adapter).load_corpus is not _BASE_LOAD_CORPUS:
        return True
    return bool(getattr(adapter, "pools_gold_context", False))


# Module-level judge model set by Experiment.run() for _eval_offline to read.
# Resolved order: env RAG_EVAL_JUDGE_MODEL → ExperimentConfig.judge_model → DEFAULT_JUDGE_MODEL.
_active_judge_model: Optional[str] = None

#: The judge when neither ``judge_model:`` nor ``RAG_EVAL_JUDGE_MODEL`` names
#: one. Without it RAGAS chose GPT-4o mini itself, on a client this harness
#: neither metered nor cached; OpenAI shuts that model down on 2027-01-14 and
#: names gpt-6-luna as the replacement.
#: https://developers.openai.com/api/docs/deprecations
DEFAULT_JUDGE_MODEL = "gpt-6-luna"

#: The temperature RAGAS asks its judge for (``InstructorModelArgs``). It
#: forces 1.0 on gpt-5 and later; the judge client restores this one where the
#: model takes it. See ``pin_openai_client``.
_JUDGE_TEMPERATURE = 0.01


def _set_resume_fingerprints(cfg: "ExperimentConfig", tasks: List[BenchmarkTask]) -> None:
    """Put what a checkpoint depends on beyond its task into every task key.

    Metric definitions, package version, judge and its endpoint, environment
    settings, the LLM provider and model, and the local commit of each model
    the arm loads, so --resume never restores a result computed under other
    ones. The LLM counts on the retrieval track too: query expansion, HyDE and
    the LLM rerankers call it there. A model not yet in the local cache has no
    commit to hash, so after a run that downloaded one, --resume reruns its
    tasks once.
    """
    from .cost import _arm_models, _platform, generator_model_name
    from .run_provenance import model_revisions, resume_fingerprint

    judge = _resolve_judge_model(cfg)
    llms: Dict[str, Any] = {"provider": _platform(), "model": generator_model_name()}
    if judge:
        llms["judge_base_url"] = (
            os.environ.get("RAG_EVAL_JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or None
        )
    scorers = [_similarity_model_for_record()] if _writes_answers(cfg) else []
    by_arm: Dict[str, str] = {}
    for task in tasks:
        if task.config_hash not in by_arm:
            loaded = [m for _, m, _ in _arm_models(task) if not m.startswith("component ")]
            by_arm[task.config_hash] = resume_fingerprint(
                judge,
                variance_source=cfg.variance_source,
                max_concurrency=cfg.max_concurrency,
                llms=llms,
                model_revisions=model_revisions(n for n in loaded + scorers if n),
            )
        task.resume_fingerprint = by_arm[task.config_hash]


def _writes_answers(cfg: "ExperimentConfig") -> bool:
    """Whether any task of the run writes answers, the only thing a judge scores.

    A generation track does, and so does a benchmark whose mode resolves to
    ``generation_only`` (``auto`` on a benchmark with no corpus, such as
    TriviaQA): it answers and is judged whatever ``tracks`` says.
    """
    if "generation" in _parse_tracks(cfg.tracks):
        return True
    # resolve_mode never raises: a benchmark it cannot inspect resolves to
    # generation_only, so it counts as judged.
    return any(resolve_mode(cfg.mode, spec.name)[0] == "generation_only" for spec in cfg.benchmarks)


def _resolve_judge_model(cfg: "ExperimentConfig") -> Optional[str]:
    """``RAG_EVAL_JUDGE_MODEL``, then ``judge_model:``, then the default.

    A run that writes no answers judges nothing: only a judge it was told to
    use, which the run record then leaves out.
    """
    named = os.environ.get("RAG_EVAL_JUDGE_MODEL") or cfg.judge_model or None
    if named or not _writes_answers(cfg):
        return named
    return DEFAULT_JUDGE_MODEL


def _judge_platform() -> str:
    """The judge is an OpenAI client; a base URL can point it at OpenRouter."""
    base_url = os.environ.get("RAG_EVAL_JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""
    return "openrouter" if "openrouter.ai" in base_url else "openai"


def _sampling_record() -> Dict[str, Any]:
    """Whether the generator and the judge could be pinned, for the run metadata."""
    from lasagna.providers.model_capabilities import sampling_label

    from .cost import _platform, generator_model_name, judge_model_name

    generator, platform = generator_model_name(), _platform()
    judge = judge_model_name() or DEFAULT_JUDGE_MODEL
    return {
        "generator": {
            "model": generator,
            "sampling": sampling_label(generator, platform) if generator else None,
            "max_tokens": _generator_limit_for_record(),
        },
        "judge": {
            "model": judge,
            "sampling": sampling_label(judge, _judge_platform()),
            "max_tokens": _judge_limit_for_record(),
        },
    }


def _generator_limit_for_record() -> Optional[int]:
    """The generator's output-token limit (``llm_max_tokens``), for the run metadata.

    None if the settings cannot be read; the run itself then stops on them.
    """
    from lasagna.providers.llm_provider import default_max_tokens

    try:
        return default_max_tokens()
    except ValueError:
        return None


def _judge_limit_for_record() -> Optional[int]:
    """The judge's output-token limit, for the run metadata; None if the setting is unreadable."""
    from .ragas_evaluator import RAGAS_JUDGE_MAX_TOKENS, judge_max_tokens

    try:
        return judge_max_tokens() or RAGAS_JUDGE_MAX_TOKENS
    except ValueError:
        return None


def _sampling_notes() -> List[str]:
    """One line each for a generator or judge that cannot be pinned."""
    from lasagna.providers.model_capabilities import unpinned_note

    from .cost import _platform, generator_model_name, judge_model_name

    judge = judge_model_name() or DEFAULT_JUDGE_MODEL
    notes = [
        unpinned_note(generator_model_name(), _platform(), "answers"),
        unpinned_note(judge, _judge_platform(), "judge scores"),
    ]
    return [n for n in notes if n]


# ---------------------------------------------------------------------------
# Judge and generator LLMs are resolved SEPARATELY.
#
# These are two different jobs. The judge scores answers (RAGAS, via an
# OpenAI-compatible endpoint); the generator writes them (whatever platform the
# package is configured for). They previously shared one model string, which
# could not work: a judge id valid for the scoring endpoint is generally not a
# valid model for the generator's platform, so the generator silently failed to
# build, produced an empty answer, and faithfulness scored 0.0 with no error.
#
# They also must not share *credentials*. Provider auto-detection in
# ``providers/__init__.py`` scans a priority-ordered table of ``*_API_KEY``
# variables, so pointing the judge at an OpenAI-compatible proxy by exporting
# ``OPENAI_API_KEY`` would also re-route the generator to that proxy. The judge
# therefore reads its own variables first and only falls back to ``OPENAI_*``.
# ---------------------------------------------------------------------------


def _resolve_generator_model() -> Optional[str]:
    """Model the *generator* (answer LLM) should use.

    Order: ``RAG_EVAL_GENERATOR_MODEL`` → ``MODEL_NAME`` → None, where None
    means "let the configured platform pick its default". Deliberately ignores
    the judge model.
    """
    return os.environ.get("RAG_EVAL_GENERATOR_MODEL") or os.environ.get("MODEL_NAME") or None


def _build_judge_llm(
    model_name: Optional[str] = None, *, _require: bool = False, second: bool = False
):
    """Build the RAGAS judge LLM against an OpenAI-compatible endpoint.

    Credentials resolve judge-first so they cannot disturb the generator's
    platform detection:

    ==========  ==========================================================
    api key     ``RAG_EVAL_JUDGE_API_KEY`` → ``OPENAI_API_KEY``
    base url    ``RAG_EVAL_JUDGE_BASE_URL`` → ``OPENAI_BASE_URL``
    model       argument → ``_active_judge_model`` → ``RAG_EVAL_JUDGE_MODEL``
                → ``DEFAULT_JUDGE_MODEL``
    ==========  ==========================================================

    Returns None when construction fails (unless ``_require=True``), or when
    nothing names a judge and there is no key for the default one.

    Each request is rebuilt for the model it names (``pin_openai_client``):
    RAGAS sends gpt-5 and later temperature 1.0 at their default reasoning
    effort, so gpt-6-luna gets ``reasoning_effort="none"`` and RAGAS's usual
    0.01 instead, and a model that takes no temperature gets none.
    """
    resolved_model = model_name or _active_judge_model or os.environ.get("RAG_EVAL_JUDGE_MODEL")
    client_kwargs = {}
    api_key = os.environ.get("RAG_EVAL_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("RAG_EVAL_JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    if second:
        # The second judge is often another provider: its own credentials
        # first (RAG_EVAL_SECOND_JUDGE_API_KEY / _BASE_URL), then the judge's.
        api_key = os.environ.get("RAG_EVAL_SECOND_JUDGE_API_KEY") or api_key
        base_url = os.environ.get("RAG_EVAL_SECOND_JUDGE_BASE_URL") or base_url
    if api_key:
        client_kwargs["api_key"] = api_key
    if base_url:
        client_kwargs["base_url"] = base_url
    if not resolved_model:
        resolved_model = DEFAULT_JUDGE_MODEL
    named = model_name or os.environ.get("RAG_EVAL_JUDGE_MODEL")
    if not _require and resolved_model == DEFAULT_JUDGE_MODEL and not named and not api_key:
        # The default judge needs a key, and nobody asked for it: no judge is
        # not an error here, as it was not before there was a default.
        return None

    try:
        from ragas.llms import llm_factory
        from openai import OpenAI

        # Counted under `eval`, separately from the system under test. RAGAS
        # builds its judge on a raw OpenAI client rather than through the
        # LangChain provider, so without this wrapper the entire cost of
        # *measuring* -- often larger than the cost of the pipeline -- was
        # invisible, and `eval_cost_usd` had no producer at all.
        #
        # The cache goes on first, so the meter sees a replayed response too
        # and counts it at its cold-run usage.
        #
        # The sampling rewrite goes on last, so the cache keys on, and the
        # meter counts, the request that is actually sent.
        from lasagna.providers.model_capabilities import pin_openai_client
        from lasagna.utils.llm_cache import cache_openai_client
        from lasagna.utils.token_usage import EVAL, instrument_openai_client

        from .ragas_evaluator import (
            CUT_OFF_ATTR,
            RAGAS_JUDGE_MAX_TOKENS,
            count_cut_off_replies,
            judge_extra_body,
            judge_max_tokens,
        )

        # Unset, RAGAS's own limit applies and the request is the one RAGAS
        # sends. A reasoning judge needs more, as its reasoning counts against
        # it, or its reasoning turned off through the extra body.
        max_tokens = judge_max_tokens()
        extra_body = judge_extra_body()
        settings: Dict[str, Any] = {}
        if max_tokens:
            settings["max_tokens"] = max_tokens
        if extra_body:
            settings["extra_body"] = extra_body
        # The API seed, sent with every judge request when one is set.
        from lasagna.core.config import eval_recording_settings

        api_seed = eval_recording_settings().api_seed
        if api_seed is not None:
            settings["seed"] = api_seed
        # The judge's requests share the process's per-model in-flight cap,
        # timeout and retries with every other model call.
        from lasagna.core.llm_transport import client_settings

        _paced = client_settings()
        client_kwargs.setdefault("timeout", _paced["timeout"])
        if "max_retries" in _paced:
            client_kwargs.setdefault("max_retries", _paced["max_retries"])
        client_kwargs.setdefault("http_client", _paced["http_client"])
        client = instrument_openai_client(cache_openai_client(OpenAI(**client_kwargs)), EVAL)
        cut_off = count_cut_off_replies(client, max_tokens or RAGAS_JUDGE_MAX_TOKENS)
        judge = llm_factory(
            resolved_model, client=pin_openai_client(client, _JUDGE_TEMPERATURE), **settings
        )
        # Counting must never break the judge: an object that takes no new
        # attribute is a judge whose cut-offs go uncounted.
        with contextlib.suppress(Exception):
            setattr(judge, CUT_OFF_ATTR, cut_off)
        logger.info(f"RAGAS judge using model: {resolved_model}")
        return judge
    except Exception as exc:
        if _require:
            raise
        logger.warning(
            f"Could not create judge LLM ({resolved_model}) [{type(exc).__name__}]: {exc}"
        )
        logger.exception("Judge LLM construction failed; judge metrics will fail")
        return None


def _redact_secret(text: str, secret: Optional[str]) -> str:
    """Strip a credential value if an upstream exception ever echoed it."""
    if secret and len(secret) >= 4 and secret in text:
        return text.replace(secret, "<redacted>")
    return text


def _judge_error_message(
    resolved_model: str,
    base_url: Optional[str],
    detail: str,
) -> str:
    endpoint = f" at {base_url}" if base_url else ""
    return (
        f"Judge LLM ({resolved_model}{endpoint}) could not be reached or configured: "
        f"{detail}. The RAGAS judge uses its own OpenAI-compatible client and does not "
        f"inherit OLLAMA_BASE_URL or the generator's LLM provider. Set "
        f"RAG_EVAL_JUDGE_BASE_URL and RAG_EVAL_JUDGE_API_KEY (falling back to "
        f"OPENAI_BASE_URL and OPENAI_API_KEY; set OPENAI_API_KEY for the default judge "
        f"{DEFAULT_JUDGE_MODEL}), and RAG_EVAL_JUDGE_MODEL to choose the judge model."
    )


def _should_check_judge(cfg: "ExperimentConfig", eval_fn: Optional[Callable]) -> bool:
    """Whether ``Experiment._run`` should validate the judge before tasks start."""
    if eval_fn is not None or not _writes_answers(cfg):
        return False
    if (
        "retrieval" in _parse_tracks(cfg.tracks)
        and not any(resolve_mode(cfg.mode, s.name)[0] == "generation_only" for s in cfg.benchmarks)
        and not os.environ.get("RAG_EVAL_JUDGE_MODEL")
        and not cfg.judge_model
    ):
        from .synthesize import llm_configured

        if not llm_configured():
            # Both tracks with no LLM configured at all: _eval_live skips
            # generation and keeps retrieval metrics (test_generation_without_a_key).
            return False
    return True


def _judge_fingerprint(model_name: Optional[str]) -> tuple:
    """The model, key and endpoint a judge check applies to (never logged)."""
    return (
        model_name or os.environ.get("RAG_EVAL_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL,
        os.environ.get("RAG_EVAL_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        os.environ.get("RAG_EVAL_JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
    )


def _check_judge_llm(model_name: Optional[str] = None) -> None:
    """Build the RAGAS judge and run one minimal structured-output request.

    Called once at the start of an experiment that writes answers, outside the
    LLM cache and per-task token meters, so a missing key, wrong base URL, or
    unreachable model stops the run before any corpus is ingested or any answer
    is generated.
    """
    resolved_model = (
        model_name
        or _active_judge_model
        or os.environ.get("RAG_EVAL_JUDGE_MODEL")
        or DEFAULT_JUDGE_MODEL
    )
    api_key = os.environ.get("RAG_EVAL_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("RAG_EVAL_JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")

    from pydantic import BaseModel

    class _JudgeProbe(BaseModel):
        ok: bool

    judge = None
    try:
        judge = _build_judge_llm(resolved_model, _require=True)
        if judge is None:
            raise RuntimeError(
                "Judge LLM construction returned None (no API key or client configured)"
            )
        judge.generate('Reply with {"ok": true}.', _JudgeProbe)
    except Exception as exc:
        from .ragas_evaluator import cut_off_note

        # It answered: a reasoning judge spent the limit thinking. Not a
        # credentials problem, so not the advice below.
        note = cut_off_note(judge)
        if note:
            raise RuntimeError(f"Judge LLM ({resolved_model}) answered, but {note}.") from None
        root = exc.__cause__ if exc.__cause__ is not None else exc
        if type(root).__name__ in ("ValidationError", "JSONDecodeError"):
            # It answered, with JSON that does not fit (Qwen3 reasoning on
            # vLLM sometimes sends `{}`): not a credentials problem either.
            detail = _redact_secret(str(root), api_key)
            raise RuntimeError(
                f"Judge LLM ({resolved_model}) answered, but not with the JSON it was asked "
                f"for: {detail}. A reasoning model can answer that way: turn its reasoning "
                f"off for the judge with RAG_EVAL_JUDGE_EXTRA_BODY (docs/configuration.md)."
            ) from None
        exc_names = (
            f"{type(exc).__name__}/{type(root).__name__}" if root is not exc else type(exc).__name__
        )
        msg = str(root) if root is not exc and str(root) else str(exc)
        detail = _redact_secret(f"[{exc_names}] {msg}", api_key)
        raise RuntimeError(_judge_error_message(resolved_model, base_url, detail)) from None


def _query_name(sample: Any) -> str:
    """A sample's query id (and sample id when it differs), for an error message."""
    qid = getattr(sample, "query_id", None)
    sid = getattr(sample, "sample_id", None)
    if qid and sid and str(qid) != str(sid):
        return f"{qid} (sample {sid})"
    return str(qid or sid or "?")


async def _default_eval_fn(
    task: BenchmarkTask,
    samples: List[BenchmarkSample],
) -> TaskResult:
    """Default evaluation function using the knowledge pipeline.

    For offline mode: uses existing evaluator with gold labels.
    For live mode: ingests corpus, searches, computes IR metrics.
    """
    if task.mode not in _VALID_MODES:
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error=(f"Unknown mode '{task.mode}'. Valid modes: {sorted(_VALID_MODES)}"),
        )

    resolved, reason = resolve_mode(task.mode, task.benchmark_name)
    # Announced before any work: a run whose mode was chosen for it must say so
    # while there is still time to disagree, not in a footnote afterwards.
    logger.info(f"[{task.benchmark_name}] mode={resolved} ({reason})")
    task.resolved_mode = resolved
    task.mode_resolution_reason = reason

    if resolved == "generation_only":
        return await _eval_offline(task, samples)
    # Under evaluation a stage that cannot run fails the task instead of
    # falling back: an arm whose query expansion or HyDE never ran scored
    # exactly the control, with Failed: 0.
    from lasagna.core.strict import strict

    with strict():
        return await _eval_live(task, samples)


def _with_llm_cache(eval_fn: Callable, settings: LLMCacheSettings, totals: CacheStats) -> Callable:
    """Run each task in a cache scope of its own, and record what it replayed.

    The scope's seed is the task's process seed (``seed + run_index``, what
    ``seed_everything`` sets), so each run of an arm keeps its own responses.
    The counts land beside ``generations_failed``, and only on a task that
    looked something up: a task that made no LLM call, or ran with the cache
    off, carries no cache field at all. They are task metrics only, never
    per-query scores, so no significance test or comparability key sees them.
    """

    async def run(task: BenchmarkTask, samples: List[BenchmarkSample]) -> TaskResult:
        with llm_cache_scope(settings, seed=task.seed + task.run_index) as scope:
            result = await eval_fn(task, samples)
        totals.add(scope)
        if scope.lookups:
            result.metrics["llm_cache_hits"] = float(scope.hits)
            result.metrics["llm_cache_misses"] = float(scope.misses)
        return result

    return run


# Component override keys that should use pipeline.replace() rather than
# being set as config dict entries.
_COMPONENT_KEYS = frozenset(
    {
        "reranker",
        "embedder",
        "chunker",
        "retriever",
        "document_processor",
        "query_enhancer",
        "agentic_pipeline",
        "generator",
    }
)

#: Component slots the harness cannot swap: ingestion always runs the built-in
#: chunker and document processor, so an arm naming one measured the default.
#: Ingestion-time stages. The corpus is ingested once per ingestion setting,
#: always with the built-ins, so an arm swapping one of these would measure
#: queries embedded (or nothing changed) against the profile's corpus.
_UNSWEEPABLE_COMPONENTS = frozenset({"document_processor"})

#: Ingestion-time slots an arm can fill with a component: the arm's corpus is
#: chunked or embedded with it, in its own corpus session (and, for an
#: embedder, its own collection), keyed by the component's identity.
_INGEST_COMPONENTS = ("chunker", "embedder")

# Defined in `runner`, beside `BenchmarkTask.config_hash`, which must exclude
# the same keys: a setting that steers reporting rather than the pipeline must
# not change the session id, the checkpoint key or the comparability of a run.
_HARNESS_KEYS = HARNESS_KEYS


def _agentic_settings_can_leak(tasks: Iterable[BenchmarkTask]) -> bool:
    """Whether an agentic task shares the process with a task configured differently.

    The agentic tier reads settings from the corpus session, which every task
    writes its own settings to. Tasks with one profile and one set of
    settings (harness keys aside) write the same values, so none can read
    another's.
    """
    tasks = list(tasks)
    agentic = any(
        (t.config_overrides or {}).get("use_agentic_rag")
        or (t.config_overrides or {}).get("agentic_pipeline")
        or _profile_uses_agentic(t.profile)
        for t in tasks
    )
    if not agentic:
        return False
    configs = {
        (
            t.profile,
            json.dumps(
                {k: v for k, v in (t.config_overrides or {}).items() if k not in HARNESS_KEYS},
                sort_keys=True,
                default=str,
            ),
        )
        for t in tasks
    }
    return len(configs) > 1


def _profile_uses_agentic(profile: Optional[str]) -> bool:
    try:
        from lasagna.core.session_config._profiles import resolve_ingestion_defaults

        return bool(resolve_ingestion_defaults(profile or "standard").get("use_agentic_rag"))
    except Exception:
        return False


def _complete_stage_settings(config: Dict[str, Any]) -> None:
    """Fill every stage setting the config lacks with its global value.

    Operational settings (stores, caches, credentials) are left out: they do
    not change what a run computes, and they must not be copied into a
    session store.
    """
    from lasagna.core.config import rag_config

    from .stages import stage_of

    for key in getattr(rag_config, "_config", {}) or {}:
        if key in config or stage_of(key) is None:
            continue
        if hasattr(type(rag_config), key):
            try:
                config[key] = getattr(rag_config, key)
                continue
            except Exception:
                pass
        config[key] = rag_config._config.get(key)


def _apply_overrides_to_pipeline(
    pipeline: Any,
    overrides: Dict[str, Any],
    session_id: str,
) -> None:
    """Apply config overrides to a KnowledgePipeline.

    - Component names (reranker, embedder, etc.) → ``pipeline.replace()``
    - ``ensemble_reranker_models`` → the ``ensemble`` reranker, which reads
      them (and ``ensemble_reranker_weights``) from the arm's config
    - Config keys (enable_hybrid_search, chunk_size, etc.) → dict update
      on ``pipeline._config``, then ``_apply_session_config(session_id)``
    """
    # Defensive copy — from_profile() passes profile.config by reference
    # into pipeline._config.  Without this copy, .update() below would
    # mutate the config-manager singleton's stored profile dict, leaking
    # overrides into every subsequent task that loads the same profile.
    pipeline._config = dict(pipeline._config)
    # Complete it: every setting that reaches a pipeline stage gets an explicit
    # value (the global one where the profile is silent). The arms of a sweep
    # share one corpus session, and a key the profile does not set used to
    # resolve from that session, which still held the previous arm's value:
    # one arm's rrf_k changed the next arm's number, and the manifest agreed.
    _complete_stage_settings(pipeline._config)

    # The ensemble reads its members from the arm's config on each call, so
    # naming them is enough to measure it. They used to build an ensemble here
    # that `reranker: ensemble` then replaced with one of the settings file's
    # model, and the YAML refused the keys as unknown anyway.
    if "ensemble_reranker_models" in overrides and not overrides.get("reranker"):
        overrides = {**overrides, "reranker": "ensemble"}

    config_overrides: Dict[str, Any] = {}

    for key, value in overrides.items():
        if key in _HARNESS_KEYS:
            continue  # steers the harness, never a pipeline setting
        if key in _COMPONENT_KEYS:
            if value is not None:
                try:
                    pipeline.replace(key, value)
                except (ValueError, KeyError) as exc:
                    # This used to log one warning and run the profile's own
                    # component, reporting its number under this arm's name.
                    raise ValueError(f"Cannot use {key}={value!r}: {exc}") from exc
                if key == "reranker" and "enable_reranking" not in overrides:
                    # Naming a reranker means measuring it: under a profile
                    # with reranking off (speed) it was never called.
                    config_overrides["enable_reranking"] = True
                if key == "agentic_pipeline" and "use_agentic_rag" not in overrides:
                    config_overrides["use_agentic_rag"] = True
        else:
            config_overrides[key] = value

    # Merge into pipeline's (now-copied) config dict
    if config_overrides:
        pipeline._config.update(config_overrides)

    # Never through the shared session store (see _ensure_corpus_ingested).
    from ..core.session_config import keep_in_process

    keep_in_process(session_id)
    # Push config to session-scoped overrides so SearchOrchestrator sees them.
    # NOTE: pipeline._apply_session_config writes to KnowledgeConfigManager
    # which is *disconnected* from InMemorySessionProvider — the store that
    # SearchOrchestrator actually reads via rag_config.with_session().
    # We must also write directly to InMemorySessionProvider.
    pipeline._apply_session_config(session_id)
    try:
        from ..providers import get_session_provider

        sp = get_session_provider()
        sp.set_config_overrides(session_id, dict(pipeline._config))
    except Exception as exc:
        # The agentic tier reads the session store: an arm whose settings
        # could not be written there would run its loop on the previous
        # arm's settings.
        raise ValueError(f"Could not apply this arm's settings: {exc}") from exc


def _no_rag(task: BenchmarkTask) -> bool:
    """Whether the arm answers with no retrieval at all (``no_rag: true``)."""
    return bool((task.config_overrides or {}).get("no_rag"))


def _no_rag_generator(generator: Any, overrides: Dict[str, Any]) -> Any:
    """The generator a ``no_rag`` arm answers with: ``closed_book`` unless it
    names one that reads no passages. One that reads them would be handed none,
    so that arm is refused rather than scored on empty context."""
    if generator is None:
        from lasagna.core.registry import registry

        return registry.get("generator", "closed_book")
    if getattr(generator, "needs_context", True):
        raise ValueError(
            f"no_rag: true gives the generator no passages, but generator "
            f"{overrides.get('generator')!r} writes its answer from them. Use "
            f"generator: closed_book, or remove no_rag from this arm."
        )
    return generator


async def _eval_offline(
    task: BenchmarkTask,
    samples: List[BenchmarkSample],
) -> TaskResult:
    """Offline evaluation — score against gold labels without vector DB.

    Uses gold context and ground_truth from the dataset directly with RAGAS.
    No retrieval from vector DB is needed — this measures answer quality
    independent of retrieval performance.

    For retrieval-only benchmarks with expected_docs: offline mode is N/A
    (need live mode for IR metrics from real retrieval). Returns a warning.
    """
    start = time.monotonic()

    # Warn when pipeline config overrides are non-trivial but will be ignored.
    # Offline mode bypasses the RAG pipeline entirely (no retrieval, no agentic
    # graph) — it only runs LLM answer generation from gold context + RAGAS scoring.
    # Retrieval-dependent overrides (use_agentic_rag, max_agent_iterations,
    # enable_hybrid_search, enable_reranking, etc.) have NO effect here.
    _RETRIEVAL_OVERRIDES = {
        "use_agentic_rag",
        "max_agent_iterations",
        "chunk_refinement_method",
        "enable_hybrid_search",
        "enable_reranking",
        "enable_mmr",
        "enable_hyde",
        "enable_rag_fusion",
        "enable_query_expansion",
        "enable_query_routing",
        "coverage_scorer_mode",
        "use_structured_graph",
        "enable_hallucination_check",
        "enable_answer_quality_check",
    }
    # Component swaps (`reranker=`, `chunker=`, …) are the whole reason someone
    # runs this harness, and this mode cannot measure them: it scores gold
    # context and never constructs the pipeline. Returning a number here is the
    # worst outcome available -- it is plausible, it is precise, and it has
    # nothing to do with the component under test. So it is an error, not a log
    # line that scrolls past.
    #
    # `_RETRIEVAL_OVERRIDES` alone was not enough: it lists 14 feature flags and
    # omitted every component key, which is exactly the set a researcher passes.
    # A generator writes the answer from the gold context, so it acts here too.
    inert_keys = ((_RETRIEVAL_OVERRIDES | _COMPONENT_KEYS) - {"generator"}) & set(
        task.config_overrides.keys()
    )
    if inert_keys and not task.config_overrides.get("allow_inert_overrides"):
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error=(
                f"Config overrides {sorted(inert_keys)} have no effect in "
                f"'{task.mode}' mode, which scores gold context and never runs the "
                f"retrieval pipeline: any metric produced here would be unrelated "
                f"to them. Use mode='live' (or mode='auto') to measure these. "
                f"Set allow_inert_overrides=True to score gold context anyway."
            ),
        )
    if inert_keys:
        logger.warning(
            f"[{task.mode}] Overrides {sorted(inert_keys)} are inert in this mode "
            f"and allow_inert_overrides=True was set. The resulting metrics do not "
            f"measure them. Task: {task.task_key}"
        )

    # Check if this is a retrieval-only benchmark (expected_docs but no ground_truth)
    has_expected_docs = any(s.expected_docs for s in samples)
    has_ground_truth = any(s.ground_truth for s in samples)

    if has_expected_docs and not has_ground_truth:
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error=(
                f"Benchmark '{task.benchmark_name}' has expected_docs but no "
                f"ground_truth answers. Use mode='live' for IR metric evaluation."
            ),
        )

    # A named generator writes the answers; with none, the prompt below does.
    _gen_name = (task.config_overrides or {}).get("generator")
    _offline_generator = None
    if _gen_name:
        from lasagna.core.registry import registry as _registry

        _offline_generator = _registry.get("generator", _gen_name)
    if _no_rag(task):
        _offline_generator = _no_rag_generator(_offline_generator, task.config_overrides)
    # A generator that reads no passages (closed_book, a no_rag arm) is handed
    # no gold context and scored without it, so it needs none to be scored.
    _needs_context = getattr(_offline_generator, "needs_context", True)

    # Filter to samples with both ground_truth and context (required for
    # RAGAS metrics like faithfulness, context_recall, context_precision).
    # Samples without gold context need live-mode retrieval.
    eval_samples = [
        s
        for s in samples
        if (s.ground_truth or _is_unanswerable(s)) and (s.context or not _needs_context)
    ]
    if not eval_samples:
        # Fall back to samples with just ground_truth + factual_correctness
        eval_samples = [s for s in samples if s.ground_truth]
    if not eval_samples:
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error=f"No samples with ground_truth in '{task.benchmark_name}' for offline eval",
        )

    skipped = len(samples) - len(eval_samples)
    if skipped:
        logger.info(
            f"Offline eval: using {len(eval_samples)}/{len(samples)} samples "
            f"(skipped {skipped} without a gold answer or gold context)"
        )

    # Build RAGAS judge LLM
    judge_llm = _build_judge_llm()

    # Build the answer LLM (generator). Resolved independently of the judge —
    # see the note beside _resolve_generator_model.
    answer_llm = None
    try:
        from ..providers import get_llm_provider

        llm_provider = get_llm_provider()
        if llm_provider:
            answer_llm = llm_provider.get_llm(model_name=_resolve_generator_model())
    except Exception as exc:
        logger.warning(f"Could not create answer LLM [{type(exc).__name__}]: {exc}")
        logger.exception("Answer LLM construction failed; answers will be empty")

    # Generate answers from gold context using the LLM, then score with RAGAS
    questions: List[str] = []
    answers: List[str] = []
    _offline_failed_generations = 0
    detailed = None
    contexts: List[List[str]] = []
    ground_truths: List[str] = []
    per_sample_latencies: List[float] = []
    per_sample_usage: List[TokenUsage] = []
    _has_unanswerable = any(_is_unanswerable(s) for s in eval_samples)
    _abstain = _ABSTAIN_INSTRUCTION if _has_unanswerable else ""
    # The judge needs a reference answer, so RAGAS scores the answerable ones.
    _ans_idx = [i for i, s in enumerate(eval_samples) if not _is_unanswerable(s)]

    for sample in eval_samples:
        questions.append(sample.question)
        ground_truths.append(sample.ground_truth)

        # Use gold context if available
        ctx = [sample.context] if sample.context and _needs_context else []
        contexts.append(ctx)

        # Generate answer from context using LLM
        sample_meter = UsageMeter()
        if (answer_llm or _offline_generator) and (ctx or not _needs_context):
            q_start = time.monotonic()
            try:
                if _offline_generator is not None:
                    with sample_meter, sample_meter.scope(SYSTEM):
                        answer = await asyncio.to_thread(
                            _offline_generator.generate,
                            sample.question,
                            list(ctx),
                            llm=answer_llm,
                            instructions=_abstain,
                        )
                else:
                    context_str = "\n\n".join(ctx)
                    prompt = (
                        f"Answer the following question based on the given context. "
                        f"{_abstain}\n\n"
                        f"Context:\n{context_str}\n\n"
                        f"Question: {sample.question}\n\n"
                        f"Answer:"
                    )
                    with sample_meter, sample_meter.scope(SYSTEM):
                        response = await asyncio.to_thread(
                            answer_llm.invoke,
                            prompt,
                        )
                    answer = response.content if hasattr(response, "content") else str(response)
                if not (answer or "").strip():
                    # Nothing came back (a reasoning model can spend its whole
                    # limit reasoning): a failed answer, as on the live path.
                    _offline_failed_generations += 1
                per_sample_latencies.append((time.monotonic() - q_start) * 1000)
            except Exception as exc:
                # The gold context used to stand in as the answer here, which a
                # judge then scored as perfectly faithful. No answer is a failure.
                logger.warning(f"Answer generation failed: {exc}")
                answer = ""
                _offline_failed_generations += 1
                per_sample_latencies.append(0.0)
        else:
            # No generator configured, or no context: nothing was generated.
            answer = ""
            _offline_failed_generations += 1
            per_sample_latencies.append(0.0)

        answers.append(answer)
        per_sample_usage.append(sample_meter.usage(SYSTEM))

    logger.info(
        f"Offline eval: {len(eval_samples)} samples, "
        f"{sum(1 for c in contexts if c)} with context, "
        f"{'LLM' if answer_llm else 'passthrough'} answers"
    )

    # Score with RAGAS
    metrics: Dict[str, float] = {}
    per_sample_scores: List[Dict[str, float]] = []
    eval_meter = UsageMeter()
    _citation_failure: Optional[str] = None

    try:
        from .ragas_evaluator import RAGASEvaluator, harness_metrics

        evaluator = RAGASEvaluator(llm=judge_llm)

        # RAG_EVAL_JUDGE_METRICS or the harness set; with no context, only
        # the metrics that do not judge one.
        eval_metrics = harness_metrics(has_context=any(c for c in contexts))

        # The judge's own spend, kept separate from the system's. It is often
        # the larger of the two, and reporting one total lets an expensive
        # judge masquerade as an expensive pipeline.
        #
        # In a thread, as on the live path: RAGAS's evaluate is synchronous,
        # and on this loop it would apply nest_asyncio and run its jobs here,
        # which can pop from an empty ready queue and stop the whole run
        # (#117). The meter is entered in the thread, where the calls happen.
        def _judge_in_thread():
            with eval_meter, eval_meter.scope(EVAL):
                return evaluator.evaluate_detailed(
                    questions=[questions[i] for i in _ans_idx],
                    answers=[answers[i] for i in _ans_idx],
                    contexts=[contexts[i] for i in _ans_idx],
                    ground_truths=[ground_truths[i] for i in _ans_idx],
                    metrics=eval_metrics,
                )

        if _ans_idx:
            detailed = await asyncio.to_thread(_judge_in_thread)
            metrics = dict(detailed.aggregate)
        # One row per sample, in sample order; the judge's rows go to the
        # answerable samples they scored.
        per_sample_scores = [{} for _ in eval_samples]
        for j, i in enumerate(_ans_idx):
            if detailed is not None and j < len(detailed.per_sample):
                per_sample_scores[i] = dict(detailed.per_sample[j])

        # Add latency, tokens, EM/F1, and trajectory to per-sample scores
        for i, latency in enumerate(per_sample_latencies):
            if i >= len(per_sample_scores):
                per_sample_scores.append({})
            per_sample_scores[i]["latency_ms"] = latency
            if i < len(per_sample_usage):
                per_sample_scores[i].update(per_sample_usage[i].to_dict())

        # EM/F1 + trajectory for offline path (mirrors live path)
        for i, sample in enumerate(eval_samples):
            if i >= len(per_sample_scores):
                per_sample_scores.append({})
            ps = per_sample_scores[i]

            # Sample metadata
            ps["_sample_id"] = getattr(sample, "query_id", "")
            _meta = getattr(sample, "metadata", {}) or {}
            ps["_source_benchmark"] = _meta.get("source_benchmark", "")

            _gt = ground_truths[i] if i < len(ground_truths) else ""
            _ans = answers[i] if i < len(answers) else ""
            ps.update(_reference_scores(_ans, sample))
            if _has_unanswerable:
                ps["_answerable"] = 0.0 if _is_unanswerable(sample) else 1.0

            # Trajectory, in full whatever save_trajectories says: answers and
            # passages were cut at 500 and 2,000 characters.
            ps["_generated_answer"] = _ans
            ps["_retrieved_contexts"] = list(contexts[i] if i < len(contexts) else [])
            ps["_ground_truth"] = _gt
            ps["_question"] = questions[i] if i < len(questions) else ""

        # Semantic similarity (local embedder) and, for answers that cite,
        # citation quality (the judge, counted as eval spend).
        from .answer_metrics import strip_citations

        await asyncio.to_thread(
            _add_answer_similarity,
            per_sample_scores,
            [strip_citations(a) for a in answers],
            eval_samples,
        )

        def _citations_in_thread():
            with eval_meter, eval_meter.scope(EVAL):
                return _add_citation_scores(per_sample_scores, answers, contexts)

        _citation_failure = await asyncio.to_thread(_citations_in_thread)

        # Aggregate EM/F1
        _em_scores = [s.get("exact_match") for s in per_sample_scores if "exact_match" in s]
        if _em_scores:
            metrics["exact_match"] = sum(_em_scores) / len(_em_scores)
            _f1_scores = [s.get("token_f1", 0.0) for s in per_sample_scores if "token_f1" in s]
            metrics["token_f1"] = sum(_f1_scores) / len(_f1_scores)
            metrics.update(_answerability_split(per_sample_scores))
        metrics.update(_mean_present(per_sample_scores, _ANSWER_METRICS))
        metrics.update(_per_query_costs(per_sample_scores))

    except ImportError:
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error="RAGAS not installed (pip install lasagna-rag[eval])",
        )
    except Exception as exc:
        # Include the exception type: several RAGAS failures stringify to an
        # empty message, which produced the uninformative "RAGAS evaluation
        # failed: " with nothing after the colon.
        logger.error(f"RAGAS evaluation failed [{type(exc).__name__}]: {exc}")
        logger.exception("RAGAS evaluation failed")
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error=f"RAGAS evaluation failed: {exc}",
        )

    result = TaskResult(
        task_key=task.task_key,
        benchmark_name=task.benchmark_name,
        config_name=task.config_name,
        run_index=task.run_index,
        metrics=metrics,
        per_sample_scores=per_sample_scores,
        duration_seconds=time.monotonic() - start,
        n_samples=len(eval_samples),
    )
    if not _needs_context:
        # Read by the reports, which say why this arm has no faithfulness.
        result.system = {"generator_context": "none"}
    _offline_failures: List[str] = []
    if getattr(detailed, "failed_metrics", None):
        _offline_failures.append(
            _no_usable_scores(detailed.failed_metrics, getattr(detailed, "cut_off_note", ""))
        )
    if _citation_failure:
        _offline_failures.append(_citation_failure)
    if eval_samples:
        result.metrics["generations_failed"] = float(_offline_failed_generations)
        if _offline_failed_generations / len(eval_samples) > _MAX_FAILED_GENERATION_RATE:
            _offline_failures.append(
                _generation_failure(
                    _offline_failed_generations,
                    len(eval_samples),
                    sum(u.cut_off for u in per_sample_usage),
                    "failed, or no generator configured",
                )
            )
    result.error = "; ".join(_offline_failures) or None
    result.compute_latency_stats()
    _record_eval_usage(result, eval_meter)
    return result


# ---------------------------------------------------------------------------
# Shared corpus cache for live-mode evaluation.
# Ingest once per benchmark, reuse for all config × run sweep tasks.
# ---------------------------------------------------------------------------
_corpus_cache_lock = asyncio.Lock()
# {benchmark_name: {"session_id": str, "corpus_to_valid": dict, "valid_to_corpus": dict,
#                    "ref_count": int, "ready": asyncio.Event}}
_corpus_sessions: Dict[str, Dict[str, Any]] = {}


def _similarity_model_for_record() -> Optional[str]:
    try:
        from .answer_metrics import similarity_model_name

        name = similarity_model_name()
    except Exception:
        return None
    return None if str(name).lower() == "none" else name


def _corpus_doc_id(corpus_id: str, session_key: str = "") -> str:
    """The stored document id for a benchmark document in one corpus session.

    The shared corpus (no ``session_key``) keeps the original form, so corpora
    ingested before per-session ids existed are still found.
    """
    import hashlib

    raw = f"{session_key}|{corpus_id}" if session_key else corpus_id
    return f"doc_{hashlib.md5(raw.encode()).hexdigest()[:16]}"


def _ingest_component_fingerprint(slot: str, name: str) -> str:
    """What a chunker or embedder component is, for corpus keys and collections.

    The registered name and class, and for a function its code and simple
    captured values (an edited function must not reuse the old corpus).
    """
    from lasagna.core.registry import registry

    try:
        cls = registry.get_class(slot, name)
    except Exception:
        return name  # unknown names are refused before any task runs
    fn = getattr(cls, "_fn", None)
    if fn is not None:
        from lasagna.components import _code_digest, _identity

        return f"{name}|{_identity(fn)}#{_code_digest(fn)}"
    return f"{name}|{cls.__module__}.{cls.__qualname__}"


def _ingest_components_for(task: "BenchmarkTask", settings: Dict[str, Any]) -> Dict[str, Any]:
    """The arm's chunker and embedder components, instantiated, by slot.

    A component that takes a config gets the arm's (profile defaults plus the
    arm's own settings): built without one, the sentence-transformers embedder
    read the global embedding_model and ignored the arm's.
    """
    import inspect

    from lasagna.core.config import rag_config
    from lasagna.core.registry import registry

    out: Dict[str, Any] = {}
    for slot in _INGEST_COMPONENTS:
        name = (task.config_overrides or {}).get(slot)
        if not (isinstance(name, str) and name):
            continue
        cls = registry.get_class(slot, name)
        try:
            params = inspect.signature(cls.__init__).parameters
        except (TypeError, ValueError):
            params = {}
        takes_config = "config" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if takes_config:
            out[slot] = registry.get(slot, name, config=rag_config.with_query_overrides(settings))
        else:
            out[slot] = registry.get(slot, name)
    return out


def _corpus_cache_key(task: "BenchmarkTask") -> Optional[str]:
    """Compute the corpus cache key for a task.

    Returns None when the task uses the default shared corpus (no per-config
    ingestion and no corpus cap).  Returns an explicit key otherwise.

    Uses an **ingestion signature** that hashes only ingestion-time params
    (embedding model, chunking, hierarchical, etc.) + corpus identity.
    Query-time params (hybrid alpha, reranking, agentic, etc.) are excluded
    so configs differing only at query time correctly share the same corpus.

    This is the single source of truth for cache-key construction — used by
    _pre_register_corpus_refs, _eval_live, and _release_corpus.
    """
    # Build ingestion signature from corpus_id + ingestion-time params only.
    # This includes both profile defaults AND explicit overrides.
    corpus_id = _CORPUS_ID_MAP.get(task.benchmark_name, task.benchmark_name)

    # Resolve profile ingestion defaults (embedding model, chunking, etc.)
    _profile_ingestion: Dict[str, Any] = {}
    if task.profile:
        try:
            from ..core.session_config._profiles import resolve_ingestion_defaults

            _all_profile = resolve_ingestion_defaults(task.profile)
            _profile_ingestion = {
                k: v for k, v in _all_profile.items() if k in _ingestion_time_keys()
            }
        except Exception:
            pass  # fall back to empty

    # Explicit ingestion overrides take precedence over profile defaults
    _explicit_ingestion = {
        k: v for k, v in (task.config_overrides or {}).items() if k in _ingestion_time_keys()
    }
    merged = {**_profile_ingestion, **_explicit_ingestion}
    from lasagna.core.config import rag_config as _graph_cfg

    # On for this arm, or for every arm (RAG_ENABLE_GRAPH_RETRIEVAL, as in the
    # Compose stack) unless the arm turns it off.
    _graph_on = merged.get("enable_graph_retrieval", _graph_cfg.enable_graph_retrieval)
    if _graph_on and not merged.get("graph_extraction_model"):
        # The graph is part of a graph arm's corpus: keyed by the model that
        # extracts it, the default model when the arm names none, so two runs
        # with different MODEL_NAMEs never share, or swap, one graph (#55).
        merged["graph_extraction_model"] = _graph_cfg.graph_extraction_model
    # LLM enrichment is part of the corpus too: keyed by the model that writes
    # the contexts or summaries, the default generator when the arm names none,
    # so two runs with different generators never share enriched chunks.
    for _flag, _model_key in (
        ("enable_contextual_retrieval", "contextual_model"),
        ("enable_raptor", "raptor_model"),
    ):
        if merged.get(_flag, getattr(_graph_cfg, _flag, False)) and not merged.get(_model_key):
            from .cost import generator_model_name

            merged[_model_key] = getattr(_graph_cfg, _model_key, None) or generator_model_name()
    # A chunker or embedder component makes its own corpus: keyed by what the
    # component is, so a changed function is never served an old corpus.
    for _slot in _INGEST_COMPONENTS:
        _name = (task.config_overrides or {}).get(_slot)
        if isinstance(_name, str) and _name:
            merged[f"component:{_slot}"] = _ingest_component_fingerprint(_slot, _name)

    # A pooled-gold corpus IS the sample set -- it is built from those samples'
    # own context -- so two tasks drawing different samples are looking at
    # different corpora and must never share a session. Everywhere else the
    # corpus is a fixed artefact the sampling cannot affect, which is why this
    # is conditional rather than always on: adding the sampling hash
    # unconditionally would re-ingest BEIR once per (split, n_samples, seed).
    _pooled = False
    try:
        _adapter = benchmark_registry.get(task.benchmark_name)
        _pooled = bool(getattr(_adapter, "pools_gold_context", False)) and (
            type(_adapter).load_corpus is _BASE_LOAD_CORPUS
        )
    except Exception:  # noqa: BLE001 - an unknown benchmark fails later, properly
        pass

    # If no ingestion-time params differ from default AND no corpus cap,
    # use the shared corpus key.
    if not merged and task.max_corpus_docs <= 0 and not _pooled:
        return None  # uses default shared corpus

    import hashlib as _hashlib

    parts = [
        corpus_id,
        getattr(task, "corpus_fingerprint", "") or "",
        str(task.max_corpus_docs) if task.max_corpus_docs > 0 else "",
        json.dumps(merged, sort_keys=True),
    ]
    if _pooled:
        # Appended only for a pooled corpus, so a native key is byte-identical
        # to what it was before this existed.
        #
        # An earlier version appended `"" if not pooled`, which still adds a
        # separator to the joined string -- every native key changed, and the
        # persistent vector-DB session id derives from it, so every previously
        # ingested corpus was orphaned and silently re-ingested.
        #
        # `sampling_hash` covers split, n_samples, seed and filters. With
        # `variance_source="sample"` the seed is offset per run *after* this is
        # computed, so two runs of one task still share a key -- which is
        # correct for a native corpus and wrong for a pooled one. The run index
        # closes that, and is inert when the sample set is fixed across runs.
        parts.append(task.sampling_hash)
        if task.variance_source == "sample":
            parts.append(f"run{task.run_index}")
    sig = _hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
    return f"{corpus_id}|{sig}"


async def _pre_register_corpus_refs(tasks: List["BenchmarkTask"]) -> None:
    """Pre-register corpus session slots with the total consumer count.

    With max_concurrency=1, tasks run sequentially: without pre-registration
    the first task releases the corpus (ref 1→0 → deletes session data) before
    the second task can use it, causing re-ingestion to fail on missing temp files.

    By setting ref_count = number of tasks that share a corpus upfront,
    _release_corpus will only clean up after ALL tasks have finished.
    """
    from collections import Counter

    counts: Counter = Counter()
    for task in tasks:
        explicit = _corpus_cache_key(task)
        ck = (
            explicit
            if explicit is not None
            else _SHARED_CORPUS_KEY.get(task.benchmark_name, task.benchmark_name)
        )
        counts[ck] += 1

    async with _corpus_cache_lock:
        for ck, count in counts.items():
            if ck not in _corpus_sessions:
                _corpus_sessions[ck] = {
                    "session_id": None,
                    "corpus_to_valid": {},
                    "valid_to_corpus": {},
                    "ref_count": count,
                    "ready": asyncio.Event(),
                    "_pre_registered": True,
                    "_ingester_claimed": False,
                }
                logger.debug(f"Pre-registered corpus '{ck}' for {count} task(s)")
            else:
                # Key already exists (another experiment pre-registered it).
                # ADD our task count so the corpus stays alive until all
                # experiments' tasks complete (not just the first registrant's).
                _corpus_sessions[ck]["ref_count"] += count
                logger.debug(
                    f"Added {count} ref(s) to existing corpus '{ck}' "
                    f"(total now {_corpus_sessions[ck]['ref_count']})"
                )


def _mint_pooled_qrels(adapter: Any, samples: List[BenchmarkSample], provenance: str) -> None:
    """Give pooled-corpus samples the labels a pooled corpus cannot ship.

    Called by *every* task on a pooled corpus, not only the one that ingests it.
    It lived inside the ingester branch, so the first task got labels and every
    other task on the same shared session got samples with empty
    ``expected_docs`` -- and an empty qrel set scores 0.0 on every IR metric
    without erroring, so a sweep reported one arm working and the rest at zero.

    Idempotent: a sample that already has labels keeps them.
    """
    if provenance != "pooled_gold":
        return
    try:
        pooled = adapter.pooled_gold_expected_docs(samples)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Could not mint pooled-gold qrels: {exc}")
        return
    for sample in samples:
        if not sample.expected_docs and sample.query_id in pooled:
            sample.expected_docs = pooled[sample.query_id]


async def _abandon_corpus(cache_key: str, message: str) -> Dict[str, Any]:
    """Fail every task waiting on this corpus with ``message``.

    The waiters block on the slot's event; leaving it unset hung a whole sweep.
    """
    async with _corpus_cache_lock:
        slot = _corpus_sessions.pop(cache_key, None)
    if slot is not None:
        slot["error"] = message
        slot["ready"].set()
    return {"error": message}


async def _ensure_corpus_ingested(
    benchmark_name: str,
    samples: List[BenchmarkSample],
    corpus_key: Optional[str] = None,
    ingestion_overrides: Optional[Dict[str, Any]] = None,
    max_corpus_docs: int = 0,
    components: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Ingest corpus once and return shared session info.

    First caller ingests; subsequent callers wait on an asyncio.Event.
    Returns dict with session_id, corpus_to_valid, valid_to_corpus,
    or None if corpus unavailable.

    Args:
        benchmark_name: Benchmark name for loading the adapter and corpus.
        samples: Samples for this task (used to pre-check qrels coverage).
        corpus_key: Cache key override. When provided, multiple benchmark names
            can share one indexed session (e.g. private_eval/retrieval and
            private_eval/generation share the same corpus.jsonl). When None, uses
            the _SHARED_CORPUS_KEY map, then falls back to benchmark_name.
        ingestion_overrides: Config overrides applied to the session before
            document upload (for per-config ingestion of docling/chunking sweeps).
        components: The arm's chunker and embedder components, by slot, when it
            named them; ``corpus_key`` must already be keyed on them.
    """
    import hashlib as _hashlib

    # Resolve cache key — shared corpus map takes priority, then explicit override
    if corpus_key is not None:
        cache_key = corpus_key
    else:
        cache_key = _SHARED_CORPUS_KEY.get(benchmark_name, benchmark_name)

    async with _corpus_cache_lock:
        if cache_key in _corpus_sessions:
            entry = _corpus_sessions[cache_key]
            # Pre-registered slots already hold the correct total ref count
            # for all tasks; do NOT double-count. Non-pre-registered slots
            # must increment for each new caller so _release_corpus knows
            # when all tasks are done.
            if not entry.get("_pre_registered"):
                entry["ref_count"] += 1
            ready_event = entry["ready"]
            if ready_event.is_set():
                logger.info(
                    f"Reusing pre-ingested corpus for '{benchmark_name}' "
                    f"(cache_key='{cache_key}', session={entry['session_id']}, "
                    f"ref_count={entry['ref_count']})"
                )
                return entry
            elif not entry.get("_ingester_claimed", True):
                # Pre-registered slot — no ingester claimed yet.
                # This task becomes the ingester.
                entry["_ingester_claimed"] = True
                logger.info(
                    f"Claiming ingester for pre-registered corpus '{cache_key}' "
                    f"(ref_count={entry['ref_count']})"
                )
                entry = None  # signal: we are the ingester
            else:
                # Another task is ingesting — wait outside the lock.
                logger.info(
                    f"Waiting for corpus ingestion by another task "
                    f"(benchmark={benchmark_name}, cache_key='{cache_key}', "
                    f"ref_count={entry['ref_count']})"
                )
        else:
            # First caller — claim the slot (no pre-registration path).
            _corpus_sessions[cache_key] = {
                "session_id": None,
                "corpus_to_valid": {},
                "valid_to_corpus": {},
                "ref_count": 1,
                "ready": asyncio.Event(),
                "_ingester_claimed": True,
            }
            entry = None  # signal: we are the ingester

    # If we are a waiter, block until the ingester finishes.
    if entry is not None:
        await entry["ready"].wait()
        # Read the slot we already hold, not the dict.
        #
        # A failed ingest removes its slot, so `_corpus_sessions[cache_key]`
        # would raise KeyError here -- turning one benchmark's failure into an
        # unrelated crash in every sibling task. `entry` is the same object the
        # ingester sets `ready` and `error` on.
        if entry.get("error"):
            return {"error": entry["error"]}
        return entry

    # --- We are the ingester ---
    corpus_lock = _CorpusLock()
    try:
        adapter = benchmark_registry.get(benchmark_name)
        # Always pass it. Omitting the kwarg when 0 let the adapter's own
        # signature default (100_000) apply, so `max_corpus_docs: 0` --
        # documented as "no limit" in two places -- silently capped at
        # 100,000 and truncated 9 of the 13 BEIR corpora. The adapters treat
        # 0 as unlimited (`if max_docs and ...`).
        load_kwargs = {"max_docs": max(0, int(max_corpus_docs or 0))}
        if load_kwargs["max_docs"] > 0:
            logger.info(f"Corpus size capped at {load_kwargs['max_docs']} docs")
        else:
            logger.info(
                "No corpus cap (max_corpus_docs=0). Large benchmarks ingest in "
                "full: beir/msmarco is 8.8M documents, which is hours of "
                "embedding and tens of GB of index. Set max_corpus_docs to cap it."
            )
        corpus = adapter.load_corpus(**load_kwargs)
        corpus_provenance = "native"
        if corpus is None and getattr(adapter, "pools_gold_context", False):
            # No corpus shipped, but the samples carry their own gold context.
            # Pooled across *all* the samples in this task, so each query has to
            # find its passages among every other query's -- pooling per query
            # would score 1.0 by construction.
            corpus = adapter.build_pooled_gold_corpus(samples)
            corpus_provenance = "pooled_gold"
            from .benchmarks.adapters.local_files import LocalFileAdapter

            # Your own data has no published benchmark to be easier than: its
            # contexts are the corpus you asked about.
            if corpus and not isinstance(adapter, LocalFileAdapter):
                logger.warning(
                    f"'{benchmark_name}' ships no corpus; retrieval will be measured "
                    f"against {len(corpus)} passages pooled from the samples' own gold "
                    f"context. This is an easier task than the published benchmark (the "
                    f"pool holds no hard negatives), and these numbers are not comparable "
                    f"with a native-corpus run."
                )
        if corpus is None:
            # Wake the waiters before the slot disappears.
            #
            # Every task after the first parks on `slot["ready"]`, an Event
            # object it captured by reference. Deleting the slot and returning
            # without setting it leaves them awaiting an Event nobody will ever
            # set -- a permanent hang, not a failure. The success and exception
            # paths below both call `set()` for exactly this reason.
            async with _corpus_cache_lock:
                _slot = _corpus_sessions.pop(cache_key, None)
            if _slot is not None:
                _slot["error"] = f"No corpus available for '{benchmark_name}'"
                _slot["ready"].set()
            return None

        # Compute corpus fingerprint (stable hash of sorted doc IDs + sizes)
        _fp_parts = sorted(f"{k}:{len(v)}" for k, v in corpus.items())
        _corpus_fp = _hashlib.sha256("|".join(_fp_parts).encode()).hexdigest()[:16]

        # Build doc ID mappings
        corpus_to_valid: Dict[str, str] = {}
        valid_to_corpus: Dict[str, str] = {}
        # A per-arm corpus session gets ids of its own. Derived from the corpus
        # id alone, two sessions in one collection shared document and chunk
        # ids: the documents table keeps one session per id and the vector
        # store one row per chunk id, so the arm that ingested last took the
        # other's documents and that arm's searches came back empty (0.0).
        # The shared corpus keeps the plain ids, so nothing already ingested
        # is orphaned.
        _id_ns = cache_key if corpus_key is not None else ""
        for corpus_id in corpus:
            valid_id = _corpus_doc_id(corpus_id, _id_ns)
            corpus_to_valid[corpus_id] = valid_id
            valid_to_corpus[valid_id] = corpus_id

        _mint_pooled_qrels(adapter, samples, corpus_provenance)

        # Pre-check missing qrels docs
        total_qrel_docs = set()
        for sample in samples:
            total_qrel_docs.update(sample.expected_docs.keys())
        missing_qrel_docs = total_qrel_docs - set(corpus.keys())
        if missing_qrel_docs:
            pct = len(missing_qrel_docs) / len(total_qrel_docs) * 100 if total_qrel_docs else 0
            logger.warning(
                f"Benchmark '{benchmark_name}': {len(missing_qrel_docs)} of "
                f"{len(total_qrel_docs)} qrels docs ({pct:.1f}%) are missing from "
                f"the loaded corpus (likely truncated by max_docs). "
                f"IR metrics will be deflated."
            )
            if pct > 50:
                _msg = (
                    f"Aborting: {pct:.0f}% of qrels docs missing from loaded "
                    f"corpus: results would be unreliable. Raise "
                    f"`max_corpus_docs` (0 = no limit) so the judged documents "
                    f"are actually ingested."
                )
                # Wake the waiters. Without this every sibling task on this
                # corpus hangs forever on an Event nobody sets -- so one
                # benchmark aborting took down a whole sweep with no output.
                async with _corpus_cache_lock:
                    _slot = _corpus_sessions.pop(cache_key, None)
                if _slot is not None:
                    _slot["error"] = _msg
                    _slot["ready"].set()
                return {"error": _msg}

        # Session ID derived from cache key (not benchmark_name) so shared-corpus
        # variants always resolve to the same vector DB session.
        corpus_hash = _hashlib.md5(cache_key.encode()).hexdigest()[:12]
        shared_session_id = f"bench_corpus_{corpus_hash}"
        # Its settings stay in this process: every run on this corpus uses this
        # session id, and two experiment processes sharing its row in the
        # session store read each other's arm settings.
        from ..core.session_config import keep_in_process

        keep_in_process(shared_session_id)

        # Apply ingestion-time overrides (docling, chunking, embedding) BEFORE
        # uploading so the document pipeline uses the correct settings.
        if ingestion_overrides:
            try:
                from ..providers import get_session_provider

                get_session_provider().set_config_overrides(shared_session_id, ingestion_overrides)
                logger.info(
                    f"Applied ingestion overrides for session {shared_session_id}: "
                    f"{list(ingestion_overrides.keys())}"
                )
            except Exception as exc:
                # Ingesting anyway built the corpus with the global settings
                # (its embedder, its chunking) under this arm's name.
                return await _abandon_corpus(
                    cache_key, f"Could not apply the arm's ingestion settings: {exc}"
                )

            # Ensure per-model Milvus collection exists before ingestion.
            # The default collection (rag_documents_v2) is created at backend
            # startup, but per-embedding-model collections are not.
            if "collection_name" in ingestion_overrides:
                try:
                    from ..api.rag_backend import get_rag_backend as _get_backend
                    from ..core.config import rag_config

                    _backend = _get_backend()
                    _session_cfg = rag_config.with_session(shared_session_id)
                    _backend._collection_manager.ensure_collection_for_config(_session_cfg)
                    logger.info(
                        f"Ensured collection '{_session_cfg.collection_name}' exists "
                        f"(dim={_session_cfg.embedding_dim})"
                    )
                except Exception as exc:
                    return await _abandon_corpus(
                        cache_key, f"Could not create the arm's collection: {exc}"
                    )

        # Ingest — sequential upload (MilvusLite embedded DB doesn't support
        # concurrent writes; concurrent uploads cause deadlocks and data loss).

        logger.info(
            f"Ingesting corpus for '{benchmark_name}' (cache_key='{cache_key}'): "
            f"{len(corpus)} docs into session {shared_session_id}"
        )
        # Fast-path ingestion: bypass client.upload() and use direct
        # chunk → embed → insert pipeline for eval corpus.
        from ..api.rag_backend import get_rag_backend as _get_ingest_backend
        from ..core.config import rag_config as _rag_cfg
        from ._fast_ingest import fast_ingest_corpus as _fast_ingest

        _ingest_backend = _get_ingest_backend()
        _resolved = _ingest_backend._collection_manager.resolve_backend(shared_session_id)
        _coll_name = (
            _rag_cfg.collection_name
            if not ingestion_overrides
            else (ingestion_overrides.get("collection_name", _rag_cfg.collection_name))
        )

        # From the check of what is stored until the corpus is published, held
        # against every process sharing the metadata store (_CorpusLock).
        await corpus_lock.take(shared_session_id, _coll_name)
        # Pre-flight: check if corpus already fully indexed via vector store
        expected_valid_ids = {corpus_to_valid[cid] for cid in corpus}
        ready_ids: set = set()
        _skip_ingest = False
        ingest_stats: Dict[str, Any] = {}
        # Documents that could not be ingested, in this run or (allowlisted)
        # in the run that built the corpus being reused.
        failed_valid_ids: set = set()
        try:
            # limit must exceed corpus size to avoid false "partial" detection.
            # It was min(max(n + 1000, 50_000), 16_000), which is 16,000 for
            # every n, so any corpus above 16K documents looked partial and was
            # deleted and re-ingested on every run. list_document_ids pages
            # with a cursor, so asking for the true size is safe.
            existing_doc_ids = _present_document_ids(
                _resolved, _coll_name, shared_session_id, expected_valid_ids
            )
            missing_ids = expected_valid_ids - existing_doc_ids

            if not missing_ids:
                logger.info(
                    f"Corpus already fully indexed ({len(existing_doc_ids)} docs), "
                    f"reusing session {shared_session_id}"
                )
                ready_ids = existing_doc_ids
                _skip_ingest = True
            elif existing_doc_ids:
                # Load allowlist for known errors from previous runs
                _allowlist_path = Path(_results_root()) / "_ingest_allowlist.json"
                _known_errors: set = set()
                if _allowlist_path.exists():
                    try:
                        _al = json.loads(_allowlist_path.read_text())
                        _known_errors = set(_al.get(shared_session_id, []))
                    except Exception:
                        pass

                missing_non_error = missing_ids - _known_errors
                if not missing_non_error:
                    logger.info(
                        f"Corpus indexed with {len(_known_errors)} known errors, "
                        f"reusing session {shared_session_id}"
                    )
                    ready_ids = existing_doc_ids
                    _skip_ingest = True  # all missing are allowlisted errors
                    failed_valid_ids = set(missing_ids)
                else:
                    # Stale/partial — clean up and re-ingest
                    logger.warning(
                        f"Stale partial corpus ({len(existing_doc_ids)}/{len(expected_valid_ids)} docs, "
                        f"{len(missing_non_error)} missing). Cleaning up and re-ingesting."
                    )
                    try:
                        _filt = _resolved.session_filter(_coll_name, shared_session_id)
                        _resolved.delete(collection_name=_coll_name, filter_expr=_filt)
                    except Exception as _del_exc:
                        # Re-ingesting on top of vectors that could not be
                        # deleted duplicates chunks and changes rankings.
                        raise _StaleCorpusCleanupError(
                            f"Could not delete stale vectors for session "
                            f"{shared_session_id}: {_del_exc}. Delete that session "
                            f"or collection and rerun."
                        ) from _del_exc
                    _ingest_backend.hybrid_searcher.clear_session(shared_session_id)
                    _drop_corpus_graph(shared_session_id, _coll_name)
                    ready_ids = set()
        except _StaleCorpusCleanupError:
            raise
        except Exception as exc:
            # Ingested fresh on top of a corpus that was there, every chunk was
            # stored twice (Milvus `insert` keeps both rows of an id) and the
            # dense ranked lists held each one twice. What is there goes first.
            logger.warning(
                f"Could not check existing vectors ({exc}); removing session "
                f"{shared_session_id}'s vectors, if any, and ingesting fresh."
            )
            try:
                if _resolved.has_collection(_coll_name):
                    _filt = _resolved.session_filter(_coll_name, shared_session_id)
                    _resolved.delete(collection_name=_coll_name, filter_expr=_filt)
            except Exception as _del_exc:
                raise _StaleCorpusCleanupError(
                    f"Could not check or delete the vectors of session {shared_session_id} "
                    f"({_del_exc}), so the corpus was not ingested on top of them. Delete "
                    f"that session or collection and rerun."
                ) from _del_exc
            _ingest_backend.hybrid_searcher.clear_session(shared_session_id)
            _drop_corpus_graph(shared_session_id, _coll_name)
            ready_ids = set()

        if not _skip_ingest:
            _session_cfg = _rag_cfg.with_session(shared_session_id)
            # The ingest's own counts (chunks per document, enrichment calls
            # and cache hits), where this version of the ingest reports them.
            import inspect as _inspect

            _stats_kw = (
                {"stats": ingest_stats}
                if "stats" in _inspect.signature(_fast_ingest).parameters
                else {}
            )
            total_chunks, ingested_ids, error_ids = await _fast_ingest(
                corpus=corpus,
                corpus_to_valid=corpus_to_valid,
                ready_ids=ready_ids,
                session_id=shared_session_id,
                config=_session_cfg,
                backend=_ingest_backend,
                chunker=(components or {}).get("chunker"),
                embedder=(components or {}).get("embedder"),
                **_stats_kw,
            )
            logger.info(
                f"Fast ingestion complete: {total_chunks} chunks from "
                f"{len(ingested_ids)} docs, {len(error_ids)} errors"
            )
            failed_valid_ids = set(error_ids)

            # Persist error allowlist for future resume
            if error_ids:
                _allowlist_path = Path(_results_root()) / "_ingest_allowlist.json"
                _allowlist_path.parent.mkdir(parents=True, exist_ok=True)
                _al: dict = {}
                if _allowlist_path.exists():
                    try:
                        _al = json.loads(_allowlist_path.read_text())
                    except Exception:
                        pass
                _al[shared_session_id] = sorted(error_ids)
                _allowlist_path.write_text(json.dumps(_al, indent=2))

        # What is published, counted under the lock: each task compares it at its end.
        census = None
        try:
            census = _corpus_census(
                _resolved,
                _coll_name,
                shared_session_id,
                {corpus_to_valid[cid] for cid in corpus} - failed_valid_ids,
            )
        except NotImplementedError:
            pass  # a store without filtered queries: nothing to compare
        except Exception as exc:  # noqa: BLE001 - the census only guards the result
            logger.warning(f"Could not count the published corpus: {exc}")
        graph_info = None
        if getattr(_rag_cfg.with_session(shared_session_id), "enable_graph_retrieval", False):
            # Under the corpus lock: a task waiting for this corpus waits for
            # its graph too (#55).
            try:
                from ..retrieval.graph.graph_store import ensure_corpus_graph

                _graph_cfg = _rag_cfg.with_session(shared_session_id)
                graph_info = await asyncio.to_thread(
                    ensure_corpus_graph,
                    shared_session_id,
                    _coll_name,
                    _resolved,
                    {corpus_to_valid[cid] for cid in corpus} - failed_valid_ids,
                    set(ingested_ids) if not _skip_ingest else set(),
                    _graph_cfg,
                    _ingest_backend._collection_manager.embedder_for(_graph_cfg).encode_document,
                )
            except Exception as exc:  # noqa: BLE001 - the record says what is known
                from lasagna.core.provenance import redact

                logger.warning(f"Could not check the corpus graph: {exc}")
                graph_info = {"state": "unknown", "error": str(redact(str(exc)))[:200]}
        corpus_lock.release()
        logger.info(f"Corpus ingestion complete for '{benchmark_name}' (cache_key='{cache_key}')")
        ingest_gap = _ingest_gap(corpus, valid_to_corpus, failed_valid_ids)
        if ingest_gap:
            # Once per corpus, not per task: every task on it reads the slot.
            logger.warning(
                f"{ingest_gap['failed']} of {ingest_gap['documents']} documents of "
                f"'{benchmark_name}' could not be ingested (first: "
                f"{', '.join(ingest_gap['first_failed'])}). Results on this corpus record "
                f"corpus_ingest_gap and do not share a comparability key with the complete "
                f"corpus; under evaluation a task fails unless ingest_failure_tolerance "
                f"allows it."
            )

        # Publish result and wake waiters.
        async with _corpus_cache_lock:
            slot = _corpus_sessions[cache_key]
            slot["session_id"] = shared_session_id
            # What the ingest counted; for a corpus reused as it was stored,
            # only that it was reused.
            slot["ingest_stats"] = (
                {"reused_corpus": True} if _skip_ingest else (dict(ingest_stats) or None)
            )
            slot["corpus_to_valid"] = corpus_to_valid
            slot["valid_to_corpus"] = valid_to_corpus
            slot["corpus_fingerprint"] = _corpus_fp
            slot["corpus_provenance"] = corpus_provenance
            # Whether the adapter actually left documents behind. The adapter
            # set this on itself and nothing carried it to the task, so
            # `TRUNCATED_CORPUS` -- one of only two blocking integrity codes --
            # could never fire and truncated bundles validated clean.
            slot["corpus_truncated"] = bool(getattr(adapter, "corpus_truncated", False))
            slot["corpus_ingest_gap"] = ingest_gap
            slot["graph"] = graph_info
            slot["corpus_census"] = census
            slot["_census_store"] = (
                lambda: _get_ingest_backend()._collection_manager.resolve_backend(shared_session_id)
            )
            slot["ready"].set()

        return _corpus_sessions[cache_key]

    except Exception as exc:
        # On failure, clean up the slot and let waiters fail gracefully.
        async with _corpus_cache_lock:
            slot = _corpus_sessions.pop(cache_key, None)
            if slot:
                # The reason, not just the wake-up. Waking a waiter with an
                # empty slot sends it on to search a session that was never
                # ingested, which reads as a retrieval failure rather than as
                # an ingestion one.
                slot["error"] = f"Corpus ingestion failed: {type(exc).__name__}: {exc}"
                slot["ready"].set()  # unblock waiters
        raise
    finally:
        corpus_lock.release()


async def _release_corpus(benchmark_name: str, corpus_key: Optional[str] = None) -> None:
    """Decrement ref count; clean up when last task is done."""
    cache_key = (
        corpus_key
        if corpus_key is not None
        else _SHARED_CORPUS_KEY.get(benchmark_name, benchmark_name)
    )
    async with _corpus_cache_lock:
        info = _corpus_sessions.get(cache_key)
        if info is None:
            return
        info["ref_count"] -= 1
        if info["ref_count"] > 0:
            return
        # Last user — remove in-memory state only.
        # The Milvus corpus data is intentionally kept on disk so the next
        # experiment (or re-run) can find it via `len(ready_ids) >= len(corpus)`
        # and skip re-ingestion.  This is safe because the session_id is a
        # deterministic hash of the corpus content, so stale data from a
        # different corpus would never be matched.
        session_id = info["session_id"]  # noqa: F841 (kept for log)
        del _corpus_sessions[cache_key]
        logger.debug(
            f"Released in-memory corpus entry '{cache_key}' (Milvus data retained for reuse)"
        )


async def _eval_live(
    task: BenchmarkTask,
    samples: List[BenchmarkSample],
) -> TaskResult:
    """Live evaluation — ingest corpus once, search, compute IR metrics.

    Uses a shared corpus cache: the first task for a benchmark ingests the
    corpus; subsequent tasks (different configs/runs) reuse the same indexed
    data.  This eliminates redundant ingestion (~10 min per task) and enables
    safe parallelism for the search phase (read-only).

    Uses KnowledgeClient for ingestion (document_id support) and
    KnowledgePipeline for search (component override support).
    """
    start = time.monotonic()

    try:
        from ..sdk.client import KnowledgeClient  # noqa: F401
        from ..core.pipeline import KnowledgePipeline
        from .ir_metrics import corpus_metrics
    except ImportError as exc:
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error=f"Live mode requires KnowledgeClient + KnowledgePipeline: {exc}",
        )

    # Per-config ingestion: tasks that vary ingestion-time parameters (docling,
    # chunking, embedding) each need their own indexed corpus session so that
    # different chunking strategies don't bleed into each other's results.
    # _corpus_cache_key() is the single source of truth for key construction
    # (shared with _pre_register_corpus_refs to keep keys consistent).
    _corpus_key: Optional[str] = _corpus_cache_key(task)
    _ingestion_overrides: Optional[Dict[str, Any]] = None

    # Build ingestion overrides from two sources:
    # 1. _INGESTION_TIME_KEYS: affect corpus identity (chunking, embedding, etc.)
    # 2. _INGESTION_RUNTIME_KEYS: affect ingestion behavior but NOT corpus identity
    #    (e.g., enable_hybrid_search controls whether BM25 tokenization happens)
    _combined_ingestion_keys = _ingestion_time_keys() | _INGESTION_RUNTIME_KEYS
    _task_overrides = task.config_overrides or {}

    # Pull the profile's ingestion keys -- corpus-identity keys (embedder,
    # chunking) as well as runtime ones -- so the profile's corpus is the one
    # actually built. Only runtime keys used to be applied, while the corpus
    # cache key hashed all of them: `speed` declared all-MiniLM-L6-v2 / 384,
    # was cached under that, and ingested and queried with the global bge-m3.
    _from_profile: Dict[str, Any] = {}
    if task.profile:
        from ..core.session_config._profiles import resolve_ingestion_defaults as _resolve

        _all_profile = _resolve(task.profile)
        _from_profile = {k: v for k, v in _all_profile.items() if k in _combined_ingestion_keys}
    _merged_keys = {**_from_profile, **_task_overrides}
    _has_signature_keys = any(k in _ingestion_time_keys() for k in _merged_keys)
    _has_runtime_keys = any(k in _INGESTION_RUNTIME_KEYS for k in _merged_keys)

    if _has_signature_keys or _has_runtime_keys:
        _ingestion_overrides = {}
        # 1. Profile defaults for ingestion keys (base)
        _ingestion_overrides.update(_from_profile)
        # 2. Explicit task overrides for all ingestion keys (override)
        _ingestion_overrides.update(
            {k: v for k, v in _task_overrides.items() if k in _combined_ingestion_keys}
        )
        # One collection per embedder: vectors of different dimensions cannot
        # share one, and evaluation corpora stay out of the user's documents.
        if (
            "embedding_model" in _ingestion_overrides or "embedding_dim" in _ingestion_overrides
        ) and "collection_name" not in _ingestion_overrides:
            _ingestion_overrides["collection_name"] = _embedder_collection_name(
                _ingestion_overrides.get("embedding_model"),
                _ingestion_overrides.get("embedding_dim"),
            )

    # Chunker and embedder components chunk and embed this arm's own corpus.
    # The embedder gets a collection of its own at its own dimension; the
    # query side already encodes with it through the pipeline's override.
    _ingest_components = _ingest_components_for(
        task,
        {
            k: v
            for k, v in {**_from_profile, **_task_overrides}.items()
            if k not in _COMPONENT_KEYS and k not in HARNESS_KEYS
        },
    )
    if "embedder" in _ingest_components:
        _ingestion_overrides = dict(_ingestion_overrides or {})
        _emb_dim = int(_ingest_components["embedder"].dimension)
        _ingestion_overrides["embedding_dim"] = _emb_dim
        _ingestion_overrides["collection_name"] = _embedder_collection_name(
            "component:"
            + _ingest_component_fingerprint("embedder", task.config_overrides["embedder"]),
            _emb_dim,
        )

    if _has_signature_keys and _ingestion_overrides:
        logger.info(
            f"Per-config corpus session for '{task.config_name}': "
            f"cache_key='{_corpus_key}', "
            f"ingestion_overrides={list(_ingestion_overrides.keys())}"
        )
    elif _ingestion_overrides:
        logger.debug(
            f"Runtime ingestion overrides for '{task.config_name}': "
            f"{list(_ingestion_overrides.keys())}"
        )

    # Generation needs an LLM. Checked before the corpus is ingested: without
    # one every answer failed after the whole run, with a traceback, and the
    # task's retrieval numbers were discarded with the generation ones.
    _generation_skipped: Optional[str] = None
    if (not task.tracks or "generation" in task.tracks) and any(
        s.ground_truth or _is_unanswerable(s) for s in samples
    ):
        from .synthesize import llm_configured, missing_llm_message

        if not llm_configured():
            _generation_skipped = missing_llm_message(
                "The generation track",
                "To measure retrieval only, run with --tracks retrieval (tracks: [retrieval]).",
            )
            if task.tracks and "retrieval" not in task.tracks:
                return TaskResult(
                    task_key=task.task_key,
                    benchmark_name=task.benchmark_name,
                    config_name=task.config_name,
                    run_index=task.run_index,
                    error=_generation_skipped,
                )

    # Ensure corpus is ingested (first caller ingests, rest reuse)
    corpus_info = await _ensure_corpus_ingested(
        task.benchmark_name,
        samples,
        corpus_key=_corpus_key,
        ingestion_overrides=_ingestion_overrides,
        max_corpus_docs=task.max_corpus_docs,
        components=_ingest_components,
    )

    if corpus_info is None:
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error=f"Benchmark '{task.benchmark_name}' does not provide a corpus for live mode",
        )
    if "error" in corpus_info:
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error=corpus_info["error"],
        )

    shared_session_id = corpus_info["session_id"]
    corpus_to_valid = corpus_info["corpus_to_valid"]
    # Results name documents by the benchmark's own ids: the internal ids are
    # per corpus session, and arms compared query by query need the same ids.
    valid_to_corpus = corpus_info.get("valid_to_corpus") or {
        v: c for c, v in corpus_to_valid.items()
    }

    # Populate corpus_fingerprint on the task (used by ingestion signature)
    if hasattr(task, "corpus_fingerprint"):
        task.corpus_fingerprint = corpus_info.get("corpus_fingerprint", "")
    # Where the corpus came from. Hashed into the comparability key, so a
    # pooled-gold number can never share a leaderboard row with a real one.
    task.corpus_provenance = corpus_info.get("corpus_provenance", "native")
    task.corpus_truncated = bool(corpus_info.get("corpus_truncated", False))
    task.corpus_ingest_gap = corpus_info.get("corpus_ingest_gap")
    refusal = _partial_corpus_refusal(task.corpus_ingest_gap, task.ingest_failure_tolerance)
    if refusal:
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error=refusal,
        )

    # Every task on a pooled corpus needs the labels, not just the one that
    # ingested it. A waiter otherwise gets samples with empty expected_docs and
    # scores 0.0 on every IR metric without erroring -- so a sweep reports the
    # first arm working and the rest at zero, which reads as a catastrophic
    # regression rather than as missing labels.
    _mint_pooled_qrels(benchmark_registry.get(task.benchmark_name), samples, task.corpus_provenance)

    # What this run records and how it paces its model calls (RAG_EVAL_*).
    from lasagna.core.config import eval_recording_settings
    from lasagna.core.provenance import full_git_commit
    from lasagna.core.rate_limiter import get_llm_limiter

    _rec = eval_recording_settings()
    _git = full_git_commit()
    _limiter = get_llm_limiter()

    # A query whose gold documents are not in the corpus scores a document no
    # configuration could retrieve. It used to cost a warning after the
    # queries ran; it now stops the run before any, unless allowed.
    _missing_gold = _recording.missing_gold(samples, corpus_to_valid)
    if _missing_gold:
        _gold_message = _recording.missing_gold_message(_missing_gold, task.benchmark_name)
        if not _rec.allow_missing_gold:
            await _release_corpus(task.benchmark_name, corpus_key=_corpus_key)
            raise MissingGoldError(_gold_message)
        logger.warning(f"{_gold_message} (allowed: scoring them anyway)")

    # Split samples by evaluation type.
    # IR samples have qrels (expected_docs) — evaluate retrieval metrics.
    # Gen samples have ground_truth — evaluate generation quality (RAGAS + EM/F1).
    # E2E samples (both expected_docs AND ground_truth) appear in BOTH lists.
    # They are queried twice: once with IR-forced config, once with gen config.
    ir_samples = [s for s in samples if s.expected_docs]
    gen_samples = [s for s in samples if s.ground_truth or _is_unanswerable(s)]
    if task.tracks:
        # Skipped by request, not by failure: nothing is scored for the
        # track that did not run.
        if "retrieval" not in task.tracks:
            ir_samples = []
        if "generation" not in task.tracks:
            gen_samples = []
    if _generation_skipped and gen_samples:
        gen_samples = []
        if not ir_samples:
            await _release_corpus(task.benchmark_name, corpus_key=_corpus_key)
            return TaskResult(
                task_key=task.task_key,
                benchmark_name=task.benchmark_name,
                config_name=task.config_name,
                run_index=task.run_index,
                error=_generation_skipped,
            )

    # Build pipeline from profile and apply task-level overrides.
    pipeline = KnowledgePipeline.from_profile(task.profile)
    _apply_overrides_to_pipeline(pipeline, task.config_overrides, shared_session_id)
    # The pipeline queries with these same instances: a second one built by the
    # pipeline had no arm settings, so a sentence-transformers embedder arm
    # embedded its corpus with its model and its queries with the global one.
    for _slot, _instance in _ingest_components.items():
        pipeline._instances[_slot] = _instance

    # Live-mode fix 1: Force embedding model/dim to match the ingested corpus.
    # For embedding experiments, use the task's own ingestion overrides (the global
    # EmbeddingManager singleton may hold a previously-loaded model). The existing
    # config-driven reload path (maybe_reload_embedding_manager) handles the actual
    # model switch at query time — we just need correct values in pipeline._config.
    from ..api.rag_backend import get_rag_backend as _get_backend

    _backend = _get_backend()
    if _ingestion_overrides and "embedding_model" in _ingestion_overrides:
        _corpus_model = _ingestion_overrides["embedding_model"]
        _corpus_dim = _ingestion_overrides.get("embedding_dim", 1024)
    else:
        _corpus_model = _backend.embedding_manager.model_name
        _corpus_dim = _backend.embedding_manager.dimension
    pipeline._config = dict(pipeline._config) if pipeline._config else {}
    pipeline._config["embedding_model"] = _corpus_model
    pipeline._config["embedding_dim"] = _corpus_dim
    # Propagate collection_name for per-embedding-model collections
    if _ingestion_overrides and "collection_name" in _ingestion_overrides:
        pipeline._config["collection_name"] = _ingestion_overrides["collection_name"]

    # Live-mode fix 3: Ensure BM25 fallback index is built for hybrid search.
    # The in-memory rank_bm25 index is not persisted across process restarts
    # and is not populated when reusing a previously ingested corpus (the
    # skip-ingestion path never calls DocumentPipeline, so
    # HybridSearcher.index_chunks() is never invoked).  Without this fix,
    # _fallback_hybrid_search returns dense-only results regardless of alpha.
    #
    # Three-tier guard:
    #   1. Skip if native hybrid available (no fallback BM25 needed).
    #   2. Skip if rank_bm25 not installed.
    #   3. Fast-path: if in-memory docs exist from ingestion, just build.
    #   4. Slow-path: corpus-reuse / skip-ingestion — fetch from Milvus.
    from ..core.config import rag_config as _rag_cfg
    from ..retrieval.search.hybrid import BM25_FALLBACK_AVAILABLE as _BM25_AVAIL

    # Check pipeline config first (has profile applied), then overrides, then global default
    _enable_hybrid = pipeline._config.get(
        "enable_hybrid_search",
        (task.config_overrides or {}).get("enable_hybrid_search", _rag_cfg.enable_hybrid_search),
    )
    if _enable_hybrid:
        _hybrid = _backend.hybrid_searcher
        # The collection this task searches: each embedder has its own. Asked
        # about before the first search registers it with the searcher, which
        # otherwise answered for the default collection.
        _coll = pipeline._config.get("collection_name", _rag_cfg.collection_name)
        # Guard 1: Skip entirely if native hybrid is available (no fallback needed)
        if _hybrid._legacy_native_serves(
            shared_session_id, _coll
        ) or _hybrid._backend_supports_native_hybrid(shared_session_id, _coll):
            logger.debug("Native hybrid available: skipping BM25 fallback prebuild")
        elif not _BM25_AVAIL:
            # Guard 2: rank_bm25 not installed
            logger.debug("BM25 fallback not available: skipping prebuild")
        else:
            _bm25_idx = _hybrid.get_session_index(shared_session_id)
            if _bm25_idx.is_current():
                logger.debug(f"BM25 index already built for session {shared_session_id}")
            elif _bm25_idx.tokenized_corpus:
                # Fast path: docs accumulated in-memory during ingestion — just build.
                # Skips the expensive Milvus paginated fetch entirely.
                logger.info(
                    f"Building BM25 index from {len(_bm25_idx.documents)} "
                    f"in-memory chunks (session {shared_session_id})"
                )
                _hybrid.build_session_index(shared_session_id)
            else:
                # Slow path: corpus-reuse / skip-ingestion — fetch from Milvus.
                logger.info(
                    f"Building BM25 fallback index for session {shared_session_id} "
                    f"(fetching from vector store)"
                )
                _vec = _backend._vector_backend
                # Fetch every chunk for this session. This must be exhaustive:
                # a BM25 index built from part of the corpus still returns
                # results, so a truncated scan produces a plausible retrieval
                # number from a corpus that was never fully indexed. `iter_all`
                # uses a native cursor rather than limit+offset paging, which
                # previously failed outright past 16384 rows.
                _filt = _vec.session_filter(_coll, shared_session_id)
                _all_chunks: list = list(
                    _vec.iter_all(
                        collection_name=_coll,
                        filter_expr=_filt,
                        output_fields=["chunk_id", "content", "document_id", "metadata"],
                    )
                )

                # Convert to BM25 chunk format and build index.
                _bm25_docs = build_bm25_docs(_all_chunks)
                if _bm25_docs:
                    _hybrid.index_chunks(_bm25_docs, shared_session_id, collection_name=_coll)
                    logger.info(
                        f"BM25 fallback index built: {len(_bm25_docs)} chunks "
                        f"for session {shared_session_id}"
                    )
                else:
                    logger.warning(
                        f"No chunks found in vector store for session "
                        f"{shared_session_id}: BM25 hybrid search will use "
                        f"dense-only fallback"
                    )

    # Save config for generation path — includes task overrides + embedding fixes,
    # but NOT the IR-specific overrides that disable agentic routing.
    # Keep `gen_config` as the arm's configured values for `system["stages"]`
    # and derive `gen_exec_config` for runtime search so promoting an arm that
    # enables a fast-disabled stage to `standard` does not alter stage digests.
    gen_config = dict(pipeline._config)
    gen_exec_config = dict(gen_config)
    _fix_generation_routing(gen_exec_config, task.config_overrides)

    # Live-mode fix 2 (IR only): Disable agentic/comprehensive routing.
    # The agentic pipeline runs multi-hop retrieval + LLM synthesis. For IR
    # metric computation we need direct chunk-level SearchResult objects with
    # stable document_ids — forcing standard tier gives the cleanest signal.
    # (Note: agentic DOES return SearchResult objects via _convert_agentic_results,
    # but their document_ids may differ and latency is high — not suitable for IR eval.)
    if ir_samples:
        _fix_retrieval_routing(pipeline._config)
        # Clear component name so pipeline.query() doesn't force comprehensive
        # tier; the generation path below puts it back.
        _agentic_name = pipeline._component_names.pop("agentic_pipeline", None)
    else:
        _agentic_name = None

    # IR config — has all forced overrides applied. Passed as per-query ephemeral
    # overrides via pipeline.query(config_overrides=…) → RAGConfig.with_query_overrides(…).
    # This bypasses the session store entirely — concurrent tasks never clobber each other.
    task_config = dict(pipeline._config)

    # Query via KnowledgePipeline (supports component overrides).
    from .ir_metrics import (
        ndcg_at_k,
        precision_at_k,
        recall_at_k,
        mrr as mrr_score,
        map_score,
        f1_at_k,
        hit_rate_at_k,
        r_precision,
        complete_recall_at_k,
    )

    relevances: List[Dict[str, int]] = []
    retrieved_lists: List[List[str]] = []
    _short_lists = 0  # queries left with fewer than k distinct documents
    _exhausted_lists = 0  # ...of which the retriever returned fewer than requested
    per_sample_scores: List[Dict[str, float]] = []
    #: Reasons this task's numbers cannot be trusted. Any entry fails the task
    #: (TaskResult.error) instead of letting a failure stand in as a score.
    _eval_failures: List[str] = []
    _n_generations = 0
    _failed_generations = 0
    _failed_regen = 0  # the harness's answer alone, for an agentic arm's _regen keys
    _failed_pipeline = 0  # the arm's own answer
    _failed_common = 0  # the common prompt's answer
    total_dropped = 0
    #: The judge's spend, accumulated across every RAGAS pass in this task.
    eval_meter = UsageMeter()
    #: Set when the generator read no passages, for the reports' footnote.
    _context_free = False
    # What fell back while each track's queries ran (#50).
    _ir_degraded = _DegradedTally()
    _gen_degraded = _DegradedTally()
    # Effective runtime routing tiers executed per track (#98).
    _ir_routing_tiers: Dict[str, int] = {}
    _gen_routing_tiers: Dict[str, int] = {}

    # The cutoff the IR metrics are reported at. Was hard-coded to 10 in six
    # places, so NDCG@100 and Recall@1000 -- the cutoffs much of the retrieval
    # literature reports -- could not be produced at all.
    #
    # Read from the task's overrides, not from `task_config`: both of these are
    # HARNESS_KEYS, so `_apply_overrides_to_pipeline` deliberately keeps them
    # out of `pipeline._config` (they steer measurement, not retrieval), and
    # `task_config` is a copy of that config.
    _harness = task.config_overrides or {}
    _metric_k = int(_harness.get("metric_k", 10) or 10)

    # How many *chunks* to ask the pipeline for.
    #
    # The metrics are computed over parent documents: search results are
    # de-duplicated by `document_id` below, because several chunks of one
    # document would otherwise let NDCG exceed 1.0. But the request was for
    # `k` chunks, so with `chunk_size: 800` a top-10 chunk list collapsed to
    # 4-7 distinct documents and NDCG@10 was computed over a list shorter than
    # 10 -- a systematic downward bias on every dataset, present whether or not
    # the corpus was truncated, and invisible because the number looked
    # plausible.
    #
    # Over-fetch by a factor and then cut to `k` documents. The factor is
    # configurable because the right value depends on chunk size relative to
    # document length; the default of 4 covers a document splitting into four
    # chunks, which `chunk_size: 800` makes common on BEIR.
    _chunk_overfetch = max(1, int(_harness.get("retrieval_chunk_overfetch", 4) or 4))
    _record_extra_parent = bool(_harness.get("record_extra_parent", False))
    _retrieval_depth = _metric_k * _chunk_overfetch
    logger.info(
        f"IR metrics at k={_metric_k}; requesting {_retrieval_depth} chunks per query "
        f"to yield {_metric_k} distinct documents after de-duplication"
    )

    # Retrieval metrics measure the pipeline at a fixed depth, so the
    # answer-time policies that shorten or reuse result lists are neutralized
    # here. Each one changed what a sweep measured, without an error:
    # - the search cache keyed on a dozen fields (not the reranker model), so
    #   one arm was served another arm's lists, and repeated runs replayed run 0;
    # - similarity_threshold is applied to per-query min-max-normalized scores,
    #   a relative cut that left about 4 documents per query on SciFact;
    # - adaptive-k cut reranked lists by score gap, to about 7 documents;
    # - default_top_k capped the dense candidates below the requested depth;
    # - context reordering (on in standard, balanced and max_quality) put even
    #   ranks first and odd ranks reversed at the end, so the metrics scored
    #   the order the generator reads, with rank 2 last.
    _fix_retrieval_depth(task_config, _retrieval_depth)
    _fix_scored_list(task_config)
    # Generation keeps its answer-time policies (they are the system under
    # test), but every run must execute rather than replay the cache. Set on
    # the config the generation queries are made with too: it was set on
    # `gen_config` only, after `gen_exec_config` had been copied from it.
    gen_config["enable_search_cache"] = False
    gen_exec_config["enable_search_cache"] = False
    # The generation track's context held fixed for every arm, when asked.
    _gen_context_k = _fix_generation_context(gen_exec_config, _harness)
    # Extra judgements for an answer whose judged score came back missing.
    _judge_retries = _harness.get("judge_retries")
    if _judge_retries is None:
        _judge_retries = os.environ.get("RAG_EVAL_JUDGE_RETRIES") or 0
    try:
        _judge_retries = int(_judge_retries)
    except (TypeError, ValueError):
        raise ValueError(f"judge_retries must be a whole number, got {_judge_retries!r}") from None
    if _judge_retries < 0:
        raise ValueError(f"judge_retries must not be negative, got {_judge_retries}")
    _judge_metrics_used: Optional[List[str]] = None
    _answer_retry_layer: Optional[str] = None

    # Each track's resolved configuration and its digest, recorded on the
    # task and (the digest) on every row.
    _models_asked = {
        "generator": _resolve_generator_model(),
        "judge": _active_judge_model or os.environ.get("RAG_EVAL_JUDGE_MODEL"),
        "second_judge": _rec.second_judge_model,
    }
    _harness_record = {
        **{k: v for k, v in _harness.items() if k in HARNESS_KEYS},
        "metric_k": _metric_k,
        "retrieval_chunk_overfetch": _chunk_overfetch,
        "scored_list_max_depth": _rec.scored_list_max_depth,
        "generation_context_k": _gen_context_k,
        "judge_retries": _judge_retries,
        "api_seed": _rec.api_seed,
    }
    _resolved = {
        "retrieval": _recording.resolved_config(
            task_config,
            {k: v for k, v in pipeline._component_names.items() if k != "agentic_pipeline"},
            _harness_record,
            task.profile,
            _models_asked,
        ),
        "generation": _recording.resolved_config(
            gen_exec_config,
            {
                **pipeline._component_names,
                **({"agentic_pipeline": _agentic_name} if _agentic_name else {}),
            },
            _harness_record,
            task.profile,
            _models_asked,
        ),
    }

    def _row_identity(track: str, sample: Any) -> Dict[str, Any]:
        """The provenance every row carries: config digest, commit, seeds."""
        return {
            "_config_sha256": _resolved[track]["sha256"],
            "_git_commit": _git.get("git_commit_full"),
            "_git_dirty": _git.get("git_dirty"),
            "_api_seed": _rec.api_seed,
            **_recording.seeds(task, sample),
        }

    # Dropped only here, after the retrieval settings above, so the arm's
    # recorded configuration matches its control's in every stage but the
    # retriever, which is the one it names.
    if _no_rag(task) and ir_samples:
        logger.info(
            f"[{task.benchmark_name}] arm '{task.config_name}' sets no_rag: retrieval "
            f"track skipped, since the arm retrieves nothing"
        )
        ir_samples = []

    try:
        # ── IR path ─────────────────────────────────────────────────────────
        for sample in ir_samples:
            # Pass task_config as per-query ephemeral overrides — no session
            # store write needed, no lock required.  Concurrent tasks are fully
            # independent because each call gets its own RAGConfig snapshot via
            # with_query_overrides().
            #
            # The scored list is exactly k parent documents. The over-fetch
            # usually yields them; when de-duplication leaves fewer, the query
            # is asked again at twice the depth, until k documents come back,
            # the retriever runs out of candidates, or the depth reaches
            # RAG_EVAL_SCORED_LIST_MAX_DEPTH. Each round is recorded.
            #
            # Each round counts what it spends on a meter of its own. The meter
            # is a contextvar, which `asyncio.to_thread` copies into the worker
            # thread, so LLM calls made deep inside the pipeline -- HyDE, query
            # expansion -- are attributed to this sample. The row reports the
            # round that produced the list; earlier rounds are listed apart.
            depth = _retrieval_depth
            rounds: List[Dict[str, Any]] = []
            with (
                observe_reranking() as moved,
                observe_routing() as _ir_tiers,
                _ir_degraded.query(),
            ):
                while True:
                    sample_meter = UsageMeter()
                    query_start = time.monotonic()
                    with sample_meter, sample_meter.scope(SYSTEM), llm_stage("search"):
                        try:
                            search_results = await asyncio.to_thread(
                                pipeline.query,
                                sample.question,
                                depth,
                                shared_session_id,
                                task_config,
                            )
                        except Exception as exc:
                            # Name the query, so a failed run says where it failed.
                            exc.add_note(f"while searching for query {_query_name(sample)}")
                            raise
                    query_latency_ms = (time.monotonic() - query_start) * 1000
                    parents = _recording.parent_documents(search_results)
                    exhausted = len(search_results) < depth
                    rounds.append(
                        {
                            "depth": depth,
                            "chunks": len(search_results),
                            "documents": len(parents),
                            "latency_ms": query_latency_ms,
                            **sample_meter.usage(SYSTEM).to_dict(),
                        }
                    )
                    if (
                        len(parents) >= _metric_k
                        or exhausted
                        or depth >= _rec.scored_list_max_depth
                    ):
                        break
                    depth = min(depth * 2, _rec.scored_list_max_depth)
            for _tier in _ir_tiers:
                _ir_routing_tiers[_tier] = _ir_routing_tiers.get(_tier, 0) + 1

            # The eleven-parent record (opt-in, `record_extra_parent`): the
            # first k+1 distinct parents, kept beside the scored list so a
            # reader can set aside a query's own document and still have k
            # parents (BEIR's rule for ArguAna). It never changes what is
            # scored: the scored list, depth, rounds and candidates above are
            # fixed before this block. When the scored round yielded fewer than
            # k+1 parents, the query is asked again at twice the depth for the
            # record only, and those rounds are listed apart.
            extra_ids: Optional[List[str]] = None
            extra_rounds: List[Dict[str, Any]] = []
            if _record_extra_parent:
                extra_parents = parents
                extra_depth = depth
                extra_exhausted = exhausted
                with observe_reranking(), observe_routing(), _ir_degraded.query():
                    while (
                        len(extra_parents) < _metric_k + 1
                        and not extra_exhausted
                        and extra_depth < _rec.scored_list_max_depth
                    ):
                        extra_depth = min(extra_depth * 2, _rec.scored_list_max_depth)
                        extra_meter = UsageMeter()
                        extra_start = time.monotonic()
                        with extra_meter, extra_meter.scope(SYSTEM), llm_stage("search"):
                            try:
                                extra_results = await asyncio.to_thread(
                                    pipeline.query,
                                    sample.question,
                                    extra_depth,
                                    shared_session_id,
                                    task_config,
                                )
                            except Exception as exc:
                                exc.add_note(
                                    f"while searching again for the eleven-parent record of "
                                    f"query {_query_name(sample)}"
                                )
                                raise
                        extra_parents = _recording.parent_documents(extra_results)
                        extra_exhausted = len(extra_results) < extra_depth
                        extra_rounds.append(
                            {
                                "depth": extra_depth,
                                "chunks": len(extra_results),
                                "documents": len(extra_parents),
                                "latency_ms": (time.monotonic() - extra_start) * 1000,
                                **extra_meter.usage(SYSTEM).to_dict(),
                            }
                        )
                extra_ids = [
                    valid_to_corpus.get(d["doc_id"], d["doc_id"])
                    for d in extra_parents[: _metric_k + 1]
                ]

            # Extract doc IDs from search results.
            # De-duplicate by parent document ID to avoid ndcg > 1.0 when
            # multiple chunks of the same document appear in top-k results.
            #: (doc_id, score, rank, chunk_rank) for what was actually returned.
            #:
            #: The list of ids alone cannot answer the first question anyone
            #: asks about a lost query -- "was the right document retrieved and
            #: ranked badly, or never retrieved at all?" -- because it carries
            #: no scores, and because de-duplicating by parent document means
            #: position in the list is not the rank the retriever assigned.
            #: `rank` is the position in the de-duplicated document list (the
            #: rank the IR metrics use); `chunk_rank` the pre-dedup position.
            retrieved_detail: List[Dict[str, Any]] = parents
            retrieved_ids: List[str] = [d["doc_id"] for d in parents]

            # Map expected_docs corpus IDs to validated IDs for comparison.
            mapped_expected: Dict[str, int] = {}
            for corpus_id, score in sample.expected_docs.items():
                valid_id = corpus_to_valid.get(corpus_id)
                if valid_id:
                    mapped_expected[valid_id] = score
                else:
                    total_dropped += 1

            # Cut to k *documents*, which is what the metrics are reported at.
            # Over-fetching chunks above is what makes this list long enough to
            # reach k in the first place; without the cut, a run that
            # over-fetched would score a longer list than the cutoff names.
            retrieved_ids = retrieved_ids[:_metric_k]
            retrieved_detail = retrieved_detail[:_metric_k]
            if len(retrieved_ids) < _metric_k:
                _short_lists += 1
                if exhausted:
                    _exhausted_lists += 1

            relevances.append(mapped_expected)
            retrieved_lists.append(retrieved_ids)

            # Per-sample IR scores for significance testing + latency tracking.
            # _sample_id and _source_benchmark (underscore prefix) are metadata
            # read by BenchmarkResults.domain_stratified_significance_test,
            # which needs to know which source benchmark each query came from
            # to test per domain rather than pooling them.
            _sid = (
                getattr(sample, "sample_id", None) or sample.metadata.get("sample_id", "")
                if hasattr(sample, "metadata")
                else ""
            ) or sample.query_id
            _src = (
                sample.metadata.get("source_benchmark", "") if hasattr(sample, "metadata") else ""
            )
            _first_meta = _recording.first_metadata(search_results)
            sample_metrics: Dict[str, float] = {
                "_sample_id": _sid,
                "_source_benchmark": _src,
                # Keyed by the cutoff actually used. Hard-coding `@10` in the
                # name while the cutoff was configurable would relabel a
                # NDCG@100 as NDCG@10 -- a wrong number under a right-looking
                # key, which is worse than not offering the option.
                f"ndcg@{_metric_k}": ndcg_at_k(mapped_expected, retrieved_ids, k=_metric_k),
                f"precision@{_metric_k}": precision_at_k(
                    mapped_expected, retrieved_ids, k=_metric_k
                ),
                f"recall@{_metric_k}": recall_at_k(mapped_expected, retrieved_ids, k=_metric_k),
                f"f1@{_metric_k}": f1_at_k(mapped_expected, retrieved_ids, k=_metric_k),
                f"mrr@{_metric_k}": mrr_score(mapped_expected, retrieved_ids, k=_metric_k),
                f"map@{_metric_k}": map_score(mapped_expected, retrieved_ids, k=_metric_k),
                f"hit_rate@{_metric_k}": hit_rate_at_k(mapped_expected, retrieved_ids, k=_metric_k),
                # Over the list already cut to k, so the key names the cutoff.
                f"r_precision@{_metric_k}": r_precision(mapped_expected, retrieved_ids),
                f"complete_recall@{_metric_k}": complete_recall_at_k(
                    mapped_expected, retrieved_ids, k=_metric_k
                ),
                "latency_ms": query_latency_ms,
                # The scored list: how long it is, how deep the search had to
                # go for it, and how far down the chunk list its last document
                # first appeared (the candidates it needed).
                "scored_list_len": float(len(retrieved_ids)),
                "scored_list_depth": float(depth),
                "scored_list_rounds": float(len(rounds)),
                "scored_list_exhausted": 1.0 if exhausted else 0.0,
                "candidates_needed": float(
                    retrieved_detail[-1]["chunk_rank"]
                    if len(retrieved_detail) >= _metric_k
                    else len(search_results)
                ),
                # The full list, not the first 20. The cap predated any reader:
                # nothing consumed these, so nobody noticed that a run with
                # top_k above 20 recorded a truncated view of its own results.
                "_retrieved_ids": [valid_to_corpus.get(d, d) for d in retrieved_ids],
                "_retrieved": [
                    {**r, "doc_id": valid_to_corpus.get(r["doc_id"], r["doc_id"])}
                    for r in retrieved_detail
                ],
                # What the query was *supposed* to find, so a per-query row can
                # be read without the dataset alongside it.
                "_expected_docs": sorted(valid_to_corpus.get(d, d) for d in mapped_expected),
                "_question": sample.question,
                **(
                    _extra_parent_fields(
                        extra_ids,
                        extra_rounds,
                        sample.metadata.get("self_document_id")
                        if isinstance(getattr(sample, "metadata", None), dict)
                        else None,
                    )
                    if extra_ids is not None
                    else {}
                ),
                "_scored_list_rounds": rounds[:-1],
                "_stage_ms": {"search": query_latency_ms},
                "_stage_usage": sample_meter.stages(),
                # Per model: HTTP attempts, timeouts and retried failures.
                "_llm_by_model": sample_meter.transport(),
                "_sampling_sent": sample_meter.sampling(),
                "_pipeline_stage_ms": _recording.stage_timings(_first_meta),
                "_pipeline_meta": _recording.pipeline_metadata(_first_meta),
                "_generator_models": sample_meter.models(SYSTEM),
                **_row_identity("retrieval", sample),
            }
            # The manipulation check's counters, over the chunks the scored
            # list was taken from.
            sample_metrics["_trace"] = _recording.trace_counters(
                _first_meta,
                search_results[: int(sample_metrics["candidates_needed"])],
                sample_metrics["_stage_usage"],
                # No gate runs while the list is scored (_fix_scored_list).
                {
                    "distinct_parent_docs": len(retrieved_ids),
                    "embedding.dim": _corpus_dim,
                    "llm_calls.gate": 0,
                    **_recording.transport_counters(sample_metrics["_llm_by_model"]),
                },
            )

            if moved:
                # Whether the reranker component changed its candidates' order:
                # the isolation check flags an arm whose reranker never did.
                sample_metrics["_reranker_moved"] = any(moved)

            # What this query actually spent, measured at the provider rather
            # than read off chunk metadata. The old code summed
            # `chunk.metadata["input_tokens"]`, a key nothing in the package
            # ever wrote, so every token count and every derived dollar figure
            # was zero -- which made a technique that quietly calls an LLM per
            # query look exactly as cheap as one that calls none.
            sample_metrics.update(sample_meter.usage(SYSTEM).to_dict())

            per_sample_scores.append(sample_metrics)

        if total_dropped > 0:
            logger.warning(
                f"Dropped {total_dropped} qrels entries whose corpus docs "
                f"were not loaded (truncated corpus). Metrics may be deflated."
            )

        # Compute corpus-level IR metrics.
        if relevances:
            metrics = corpus_metrics(relevances, retrieved_lists, k=_metric_k)
        else:
            metrics = {}
        if _short_lists:
            # A list shorter than k is scored as if the missing ranks held
            # nothing relevant, so the metric drops with no other sign. Long
            # documents split into more chunks than the over-fetch covers.
            metrics["short_lists"] = float(_short_lists)
            logger.warning(
                _short_list_warning(
                    _short_lists,
                    _exhausted_lists,
                    len(retrieved_lists),
                    _metric_k,
                    _chunk_overfetch,
                    _short_retrieval(
                        {**task_config, "enable_hybrid_search": _enable_hybrid},
                        pipeline._component_names.get("retriever"),
                    ),
                )
            )

        # What retrieval scored, kept if generation fails below.
        _retrieval_metric_keys = set(metrics) if ir_samples else None
        _retrieval_rows = len(per_sample_scores)

        # ── Generation path ──────────────────────────────────────────────────
        # Uses gen_config (task overrides + embedding fixes, NOT IR-forced
        # overrides) so use_agentic_rag / routing_default_tier respect the
        # task's config_overrides and the agentic path is exercised properly.
        if gen_samples:
            if _agentic_name:
                # A named agentic pipeline is what this arm measures; the
                # retrieval pass above had to drop it.
                pipeline._component_names["agentic_pipeline"] = _agentic_name
            gen_questions: List[str] = []
            gen_answers: List[str] = []  # the harness's answer (legacy keys)
            gen_contexts: List[List[str]] = []  # the final context, in ranked order
            gen_ground_truths: List[str] = []
            gen_answerable: List[bool] = []
            gen_agentic_answers: List[str] = []  # agentic pipeline's own answers
            #: The two answers every arm gets (see recording.py): its own, and
            #: the common prompt's from its final context.
            gen_pipeline_answers: List[str] = []
            gen_common_answers: List[str] = []
            #: True where the common answer is the pipeline's by construction:
            #: an arm with no answer stage of its own already wrote it with the
            #: common prompt, from the same passages.
            gen_common_reused: List[bool] = []
            #: Per answer set, per question: refused by the content filter.
            gen_refused: Dict[str, List[bool]] = {_recording.PIPELINE: [], _recording.COMMON: []}
            #: Answers not asked for because the final context was empty.
            gen_skipped: Dict[str, List[bool]] = {_recording.PIPELINE: [], _recording.COMMON: []}
            #: Answers that came back empty twice on a non-empty context.
            gen_failed: Dict[str, List[bool]] = {_recording.PIPELINE: [], _recording.COMMON: []}
            _has_unanswerable = any(_is_unanswerable(s) for s in gen_samples)
            _abstain = _ABSTAIN_INSTRUCTION if _has_unanswerable else ""
            # A named generator writes the answers; with none, the prompt
            # below does, unchanged, so earlier results stay reproducible.
            _generator = (
                pipeline.get_component("generator")
                if pipeline._component_names.get("generator")
                else None
            )
            if _no_rag(task):
                _generator = _no_rag_generator(_generator, task.config_overrides)
            # A generator that reads no passages skips retrieval here: nothing
            # it would return reaches the answer, and an agentic profile would
            # bill this arm for a search it never used. One that reads more
            # (long_context) gets that many, and the judge sees the same ones;
            # with none named, the default stays the first five. A fixed
            # generation context (generation_context_k) overrides both.
            _needs_context = getattr(_generator, "needs_context", True)
            _context_k = _gen_context_k or getattr(_generator, "context_k", None) or 5
            _context_free = not _needs_context
            # The whole generation phase's spend; each sample counts its own on
            # a meter of its own, merged in here.
            gen_meter = UsageMeter()

            agentic_requested = bool(gen_config.get("use_agentic_rag", False))
            # Arms that ask for an agentic level by name (a loop or Self-RAG as
            # the agentic_pipeline component, CRAG with enable_crag, or
            # use_agentic_rag set by the arm itself): its answer is the arm's
            # own, and a question it does not answer has none. A profile's
            # default use_agentic_rag asks for nothing: there the loop's
            # answer counts where the router ran it, and the generator's
            # answer everywhere else.
            _loop_arm = (
                bool(pipeline._component_names.get("agentic_pipeline"))
                or bool(gen_exec_config.get("enable_crag", False))
                or bool((task.config_overrides or {}).get("use_agentic_rag"))
            )
            #: Per question: whether its own answer came from an agentic level.
            gen_loop_sample: List[bool] = []
            # Speculative RAG: parallel drafts and verification. Its verified
            # draft is the arm's own answer; it reads ten passages unless the
            # generation context is fixed.
            _speculative = bool(gen_config.get("enable_speculative_rag", False))
            _arm_k = (_gen_context_k or 10) if _speculative else _context_k
            # Whether any gate level runs; with none, llm_calls.gate is 0.
            _gate_arm = (
                _loop_arm or _speculative or bool(pipeline._component_names.get("agentic_pipeline"))
            )
            # Passages the search is asked for. A loop arm (CRAG, Self-RAG)
            # answers from what its own search returns and its final context
            # is not cut afterwards, so with the context held fixed it is
            # asked for that many: it grades and reads the same top passages
            # every other arm's generator reads, not twice as many.
            _search_k = _gen_context_k if (_loop_arm and _gen_context_k) else 10

            # Answer LLM for generating responses from retrieved context.
            # Resolved independently of the judge — see _resolve_generator_model.
            answer_llm = None
            try:
                from ..providers import get_llm_provider

                answer_llm = get_llm_provider().get_llm(model_name=_resolve_generator_model())
            except Exception as exc:
                logger.warning(
                    f"Could not get answer LLM for generation eval [{type(exc).__name__}]: {exc}"
                )
                logger.exception("Answer LLM construction failed; generated answers will be empty")
            # The API seed, sent where the client takes one.
            answer_llm = _recording.with_api_seed(answer_llm, _rec.api_seed)
            if _rec.api_seed is not None and answer_llm is not None:
                if not _recording.takes_seed(answer_llm):
                    logger.warning(
                        f"{type(answer_llm).__name__} takes no seed: RAG_EVAL_API_SEED "
                        f"is not sent with the generator's calls"
                    )

            _answer_timeout = sample_timeout_s()
            # One retry layer: the client's own when it has one, else the limiter's.
            _client_owns_retries = client_retries(answer_llm)
            _answer_retry_layer = "client" if _client_owns_retries else "limiter"

            #: Stages whose answer came back empty and was asked again, per sample.
            _empty_retried: List[str] = []

            async def _ask(
                make_call: Callable[[], Any], meter: UsageMeter, stage: str, whole_run: bool = False
            ):
                """One answer; an empty one (no error) is asked once more, with a fresh call.

                The request carries RAG_EVAL_LLM_EXTRA_BODY (a LiteLLM proxy's
                no-cache body), so the second call is not the first one's reply.
                A whole run (speculative) is not repeated.
                """
                text, ms, err = await _ask_once(make_call, meter, stage, whole_run)
                if not text.strip() and err is None and not whole_run:
                    logger.info(f"Empty answer ({stage}); asking once more")
                    _empty_retried.append(stage)
                    text, ms, err = await _ask_once(make_call, meter, stage, whole_run)
                return text, ms, err

            async def _ask_once(
                make_call: Callable[[], Any], meter: UsageMeter, stage: str, whole_run: bool = False
            ):
                """One answer, paced and retried by the shared limiter.

                Returns ``(text, milliseconds of the successful call, error)``.
                The model's own client books each call with the limiter, so
                this only retries: jittered exponential backoff, at least the
                Retry-After the endpoint sent, never a fixed wait. A content
                filter, a bad request or a missing model is not retried.
                """
                took: Dict[str, float] = {}

                async def attempt():
                    t0 = time.monotonic()
                    with meter, meter.scope(SYSTEM), llm_stage(stage):
                        # Guards against a gateway that accepts the connection
                        # and never answers (each request also has the client's
                        # own timeout, RAG_EVAL_LLM_TIMEOUT_S).
                        raw = await asyncio.wait_for(make_call(), timeout=_answer_timeout)
                    took["ms"] = (time.monotonic() - t0) * 1000
                    return raw

                try:
                    if whole_run or _client_owns_retries:
                        raw = await attempt()
                    else:
                        raw = await _limiter.acall(attempt, acquire=False)
                    from lasagna.core.rate_limiter import raise_if_filtered

                    raise_if_filtered(raw)
                except Exception as exc:
                    from lasagna.core.rate_limiter import is_content_filter_refusal

                    if is_content_filter_refusal(exc):
                        # Refused by the provider's content filter: an outcome
                        # recorded as data (answer_refused<suffix>), not a failure.
                        logger.info(f"Answer refused by the content filter ({stage}): {exc}")
                        return "", 0.0, f"{_REFUSED_ERROR}: {exc}"
                    logger.warning(f"Answer generation failed ({stage}): {exc}")
                    return "", 0.0, f"{type(exc).__name__}: {exc}"
                if isinstance(raw, tuple):  # SpeculativeRAG returns (answer, drafts)
                    raw = raw[0]
                text = raw.content if hasattr(raw, "content") else str(raw)
                return text or "", took.get("ms", 0.0), None

            def _prompt_call(prompt: str) -> Callable[[], Any]:
                if hasattr(answer_llm, "ainvoke"):
                    return lambda: answer_llm.ainvoke(prompt)
                return lambda: asyncio.to_thread(answer_llm.invoke, prompt)

            for gen_sample in gen_samples:
                s_meter = UsageMeter()
                _empty_retried.clear()
                # Every agentic level's trace for this question, including
                # one that returned no passage (see lasagna.agentic.trace).
                _observing = contextlib.ExitStack()
                _loop_traces = _observing.enter_context(_observe_agentic_traces())
                _stage_ms: Dict[str, float] = {}
                _errors: Dict[str, str] = {}
                query_start = time.monotonic()
                search_results = []
                # The search returns its list in ranked order and says whether
                # it would have reordered it; the passages kept are reordered
                # below. Reordered by the search, the first five of its ten
                # were ranks 1, 3, 5, 7 and 9.
                _presented = ContextPresentation()
                if _needs_context:
                    try:
                        # 5-min per-sample timeout: guards against silent LLM gateway
                        # hangs where the TCP connection is established but the server
                        # never sends a response (no exception, just indefinite block).
                        with (
                            s_meter,
                            s_meter.scope(SYSTEM),
                            llm_stage("search"),
                            present_context_order() as _presented,
                            observe_routing() as _gen_tiers,
                            _gen_degraded.query(),
                        ):
                            search_results = await asyncio.wait_for(
                                asyncio.to_thread(
                                    pipeline.query,
                                    gen_sample.question,
                                    _search_k,
                                    shared_session_id,
                                    gen_exec_config,
                                ),
                                timeout=sample_timeout_s(),  # RAG_EVAL_SAMPLE_TIMEOUT_S
                            )
                        for _tier in _gen_tiers:
                            _gen_routing_tiers[_tier] = _gen_routing_tiers.get(_tier, 0) + 1
                    except asyncio.TimeoutError:
                        logger.warning(
                            f"Query timed out after {sample_timeout_s():.0f} s for sample "
                            f"{gen_sample.query_id}: skipping it."
                        )
                        search_results = []
                    except Exception as exc:
                        # Name the query, so a failed run says where it failed.
                        exc.add_note(f"while searching for query {_query_name(gen_sample)}")
                        raise
                query_latency_ms = (time.monotonic() - query_start) * 1000
                _stage_ms["search"] = query_latency_ms

                # The retrieved passages with their parent documents, ranked.
                passages = [
                    (r.chunk.content, _recording.doc_id_of(r))
                    for r in search_results
                    if hasattr(r, "chunk") and hasattr(r.chunk, "content") and r.chunk.content
                ]
                contexts = [p[0] for p in passages]
                _first_meta = _recording.first_metadata(search_results)

                # Track agentic fallback. The orchestrator stamps the tier that
                # actually ran on the first result; a failed agentic run falls
                # back to standard retrieval and returns results, so an empty
                # list is not the only sign of it.
                fallback = _agentic_fell_back(agentic_requested, search_results)

                # The agentic level's own answer, stashed on the first chunk's
                # metadata, read whether or not use_agentic_rag is set (CRAG
                # is selected with it off).
                _agentic_answer = str(_first_meta.get("_agentic_answer", "") or "")
                if not _agentic_answer.strip():
                    _agentic_answer = ""  # blank: the loop did not answer

                # The arm's final context: what its own answer was written
                # from. The pipeline says, when it carries it; otherwise the
                # first passages of the list, in ranked order for the judge
                # (context precision weighs each passage by its rank) and in
                # the order the generator reads them for the generator.
                # The structured graph's document-awareness lines follow its
                # passages: the judge and the common answer read them, and
                # final_context_n counts the passages only.
                _parts = _recording.final_context_parts(_first_meta, search_results)
                _snippet_lines: List[str] = []
                if _parts is not None:
                    _snippet_lines = _parts[1]
                    final_ranked = final_shown = _parts[0] + [(t, None) for t in _snippet_lines]
                else:
                    final_ranked = passages[:_arm_k]
                    final_shown = (
                        lost_in_the_middle(final_ranked) if _presented.reorder else final_ranked
                    )
                shown_texts = [t for t, _ in final_shown]
                _prompt = _recording.common_prompt(gen_sample.question, shown_texts, _abstain)
                _can_answer = bool(shown_texts) or not _needs_context

                # ── The arm's own answer (_pipeline) ──
                _own_trace: Dict[str, Any] = {"embedding.dim": _corpus_dim}
                if not _gate_arm:
                    _own_trace["llm_calls.gate"] = 0
                answer_pipeline = ""
                answer_common = ""
                _reused = False
                _pipeline_ms = 0.0
                _loop_sample = _loop_arm or bool(_agentic_answer)
                if _loop_sample:
                    answer_pipeline = _agentic_answer
                elif _speculative:
                    if answer_llm is not None and shown_texts:
                        # No fallback: a failed speculative arm has no answer
                        # of its own, and is counted as a failed generation.
                        _spec = await _run_speculative(
                            gen_exec_config,
                            answer_llm,
                            gen_sample.question,
                            shown_texts,
                            _ask,
                            s_meter,
                        )
                        answer_pipeline, _pipeline_ms = _spec["answer"], _spec["ms"]
                        if _spec["error"]:
                            _errors["pipeline"] = _spec["error"]
                        _own_trace.update(_spec["counters"])
                        if _spec["final_contexts"]:
                            # Its final context is the verified draft's passages.
                            _ids = {t: d for t, d in passages}
                            final_ranked = final_shown = [
                                (t, _ids.get(t)) for t in _spec["final_contexts"]
                            ]
                            _snippet_lines = []
                            shown_texts = [t for t, _ in final_shown]
                            _prompt = _recording.common_prompt(
                                gen_sample.question, shown_texts, _abstain
                            )
                elif (answer_llm or _generator) and _can_answer:
                    if _generator is not None:
                        answer_pipeline, _pipeline_ms, _err = await _ask(
                            lambda: asyncio.to_thread(
                                _generator.generate,
                                gen_sample.question,
                                shown_texts,
                                llm=answer_llm,
                                instructions=_abstain,
                            ),
                            s_meter,
                            "generation_pipeline",
                        )
                    else:
                        answer_pipeline, _pipeline_ms, _err = await _ask(
                            _prompt_call(_prompt), s_meter, "generation_pipeline"
                        )
                        _reused = _rec.common_answer_reuse
                    if _err:
                        _errors["pipeline"] = _err
                _stage_ms["generation_pipeline"] = _pipeline_ms
                _observing.close()

                # ── The common prompt's answer (_common) ──
                _common_ms = 0.0
                if _reused:
                    answer_common = answer_pipeline
                elif answer_llm is not None and _can_answer:
                    answer_common, _common_ms, _err = await _ask(
                        _prompt_call(_prompt), s_meter, "generation_common"
                    )
                    if _err:
                        _errors["common"] = _err
                _stage_ms["generation_common"] = _common_ms

                # Answers the provider's content filter refused: kept as data.
                _refused_pipeline = not answer_pipeline.strip() and (
                    str(_errors.get("pipeline", "")).startswith(_REFUSED_ERROR)
                    or _loop_refused(_loop_traces, _first_meta, _own_trace)
                )
                _refused_common = not answer_common.strip() and (
                    str(_errors.get("common", "")).startswith(_REFUSED_ERROR)
                    or (_reused and _refused_pipeline)  # the pipeline's answer, reused
                )
                gen_refused[_recording.PIPELINE].append(_refused_pipeline)
                gen_refused[_recording.COMMON].append(_refused_common)
                # The final context is empty (a gate kept no passage): no answer
                # is asked for, and an empty one is an abstention, not a failure
                # (recording.apply_empty_context).
                _empty_context = _needs_context and not shown_texts
                _skipped_pipeline = (
                    _empty_context and not answer_pipeline.strip() and not _refused_pipeline
                )
                _skipped_common = (
                    _empty_context and not answer_common.strip() and not _refused_common
                )
                gen_skipped[_recording.PIPELINE].append(_skipped_pipeline)
                gen_skipped[_recording.COMMON].append(_skipped_common)

                # The harness's answer, which the legacy keys score: the common
                # one for an agentic arm (its _regen keys), the arm's own
                # otherwise.
                answer = answer_common if _loop_sample else answer_pipeline
                _generation_ms = _common_ms if _loop_sample else _pipeline_ms
                gen_loop_sample.append(_loop_sample)

                _n_generations += 1
                # A refused answer, or none asked for on an empty context, is an
                # outcome, not a failed generation.
                if not answer_pipeline.strip() and not (_refused_pipeline or _skipped_pipeline):
                    _failed_pipeline += 1
                if not answer_common.strip() and not (_refused_common or _skipped_common):
                    _failed_common += 1
                _refused_harness = (
                    (_refused_common or _skipped_common)
                    if _loop_sample
                    else (_refused_pipeline or _skipped_pipeline)
                )
                if not (answer or "").strip() and not _refused_harness:
                    _failed_regen += 1
                    if not _agentic_answer:
                        # No answer: no context, no generator, or every attempt
                        # failed. Scored, it would read as an unfaithful answer.
                        # A loop's own answer is the one its row is scored on.
                        _failed_generations += 1
                gen_questions.append(gen_sample.question)
                gen_answers.append(answer)
                # The judge reads the final context in ranked order, the same
                # passages the answers were written from.
                gen_contexts.append([t for t, _ in final_ranked])
                gen_ground_truths.append(gen_sample.ground_truth)
                gen_answerable.append(not _is_unanswerable(gen_sample))
                gen_agentic_answers.append(_agentic_answer)
                gen_pipeline_answers.append(answer_pipeline)
                gen_common_answers.append(answer_common)
                gen_common_reused.append(_reused)

                _src = (
                    gen_sample.metadata.get("source_benchmark", "")
                    if hasattr(gen_sample, "metadata")
                    else ""
                )
                # ── EM / Token-F1 and the other free answer metrics ──
                _gt = gen_sample.ground_truth or ""
                _gold = [
                    corpus_to_valid[d]
                    for d, grade in (gen_sample.expected_docs or {}).items()
                    if grade and d in corpus_to_valid
                ]
                _gold_recall = _recording.gold_recall(_gold, [d for _, d in final_shown])
                _gen_sample_metrics: Dict[str, Any] = {
                    "_sample_id": gen_sample.query_id,
                    "_source_benchmark": _src,
                    # End to end for an answer row: it used to stop before the
                    # answer was written, so p50/p95 left out generation.
                    "latency_ms": query_latency_ms + _generation_ms,
                    "retrieval_ms": query_latency_ms,
                    "generation_ms": _generation_ms,
                    # The arm's own answer, end to end (an agentic loop answers
                    # inside its search).
                    "latency_pipeline_ms": query_latency_ms + _pipeline_ms,
                    "n_contexts": float(len(contexts)),
                    "final_context_n": float(len(final_shown) - len(_snippet_lines)),
                    "agentic_fallback": 1.0 if fallback else 0.0,
                    **_reference_scores(answer, gen_sample),
                    **_recording.answer_metrics(answer_pipeline, gen_sample, _recording.PIPELINE),
                    **_recording.answer_metrics(answer_common, gen_sample, _recording.COMMON),
                    # Full text, whatever save_trajectories says: answers and
                    # passages were cut at 500 and 2,000 characters.
                    "_question": gen_sample.question,
                    "_ground_truth": _gt,
                    "_generated_answer": answer,
                    "_answer_pipeline": answer_pipeline,
                    "_answer_common": answer_common,
                    "_answer_common_reused": _reused,
                    "_retrieved_contexts": shown_texts,
                    "_final_context": [
                        {"doc_id": valid_to_corpus.get(d, d) if d else None, "text": t}
                        for t, d in final_shown
                    ],
                    "_stage_ms": _stage_ms,
                    "_stage_usage": s_meter.stages(),
                    "_llm_by_model": s_meter.transport(),
                    # The sampling settings the generator's (and the gates')
                    # requests sent, per model, as sent.
                    "_sampling_sent": s_meter.sampling(),
                    "_pipeline_stage_ms": _recording.stage_timings(_first_meta),
                    "_pipeline_meta": _recording.pipeline_metadata(_first_meta),
                    "_generator_models": s_meter.models(SYSTEM),
                    **_row_identity("generation", gen_sample),
                }
                _own_trace.update(
                    _recording.transport_counters(_gen_sample_metrics["_llm_by_model"])
                )
                _gen_sample_metrics["_trace"] = _recording.trace_counters(
                    _first_meta,
                    search_results[:_arm_k],
                    _gen_sample_metrics["_stage_usage"],
                    _own_trace,
                    _loop_traces,
                )
                if _loop_traces:
                    _gen_sample_metrics["_agentic_traces"] = json.loads(
                        _recording.canonical_json(_loop_traces)
                    )
                if _gold_recall is not None:
                    _gen_sample_metrics["gold_recall_final_context"] = _gold_recall
                if _snippet_lines:
                    # Document-awareness lines after the passages (only when any).
                    _gen_sample_metrics["final_context_snippets_n"] = float(len(_snippet_lines))
                if _errors:
                    _gen_sample_metrics["_generation_errors"] = _errors
                gen_failed[_recording.PIPELINE].append(
                    not answer_pipeline.strip() and not (_refused_pipeline or _skipped_pipeline)
                )
                gen_failed[_recording.COMMON].append(
                    not answer_common.strip() and not (_refused_common or _skipped_common)
                )
                for _sfx, _stage in (
                    (_recording.PIPELINE, "generation_pipeline"),
                    (_recording.COMMON, "generation_common"),
                ):
                    _gen_sample_metrics[f"answer_empty_retried{_sfx}"] = (
                        1.0 if _stage in _empty_retried else 0.0
                    )
                if _agentic_answer:
                    _gen_sample_metrics.update(
                        {
                            f"{k}_agentic": v
                            for k, v in _reference_scores(_agentic_answer, gen_sample).items()
                        }
                    )
                    _gen_sample_metrics["_agentic_answer"] = _agentic_answer
                if _has_unanswerable:
                    _gen_sample_metrics["_answerable"] = (
                        0.0 if _is_unanswerable(gen_sample) else 1.0
                    )

                # What this sample spent.
                _gen_sample_metrics.update(s_meter.usage(SYSTEM).to_dict())
                gen_meter.merge(s_meter)

                per_sample_scores.append(_gen_sample_metrics)

            # Semantic similarity on a local embedder, no judge. The generation
            # rows follow the retrieval rows, one per generation sample.
            _gen_rows = per_sample_scores[len(ir_samples) :]
            from .answer_metrics import strip_citations

            await asyncio.to_thread(
                _add_answer_similarity,
                _gen_rows,
                [strip_citations(a) for a in gen_answers],
                gen_samples,
            )

            # An agentic arm is scored on its loop's answer, as the judged
            # metrics below are: the harness's answer keeps the _regen keys,
            # and a question the loop did not answer keeps the harness's.
            _looped = filter_nonempty_agentic_indices(gen_agentic_answers)
            if _looped:
                await asyncio.to_thread(
                    _add_answer_similarity,
                    [_gen_rows[i] for i in _looped],
                    [strip_citations(gen_agentic_answers[i]) for i in _looped],
                    [gen_samples[i] for i in _looped],
                    "answer_similarity_agentic",
                )
                for row in _gen_rows:
                    for k in _SCORED_ON_EITHER_ANSWER:
                        if k in row:
                            row[f"{k}_regen"] = row[k]
                        if f"{k}_agentic" in row:
                            row[k] = row[f"{k}_agentic"]

            # ── Judged metrics, on both answers ─────────────────────────────
            # Each answer set is judged in its own RAGAS pass: for an agentic
            # arm the common answers first (its legacy _regen pass) and then
            # the loop's; for any other arm its own answers, then the common
            # ones it did not reuse. A common answer that is the pipeline's by
            # construction shares its judgement. Answers that are empty
            # (failed generations) and unanswerable questions (no reference)
            # are not judged.
            _P, _C = _recording.PIPELINE, _recording.COMMON
            _answer_sets = {_P: gen_pipeline_answers, _C: gen_common_answers}
            _pass_order = [_C, _P] if any(gen_loop_sample) else [_P, _C]
            has_agentic_answers = any(a for a in gen_agentic_answers)
            # The answer set the legacy (unsuffixed, _regen) keys score, per
            # question: the harness's answer (gen_answers).
            _legacy_src = [_C if loop else _P for loop in gen_loop_sample]
            _legacy_set = _C if any(gen_loop_sample) else _P
            _judged_names: List[str] = []
            if any(gen_answerable):
                try:
                    from .ragas_evaluator import harness_metrics

                    # RAG_EVAL_JUDGE_METRICS or the harness set; without
                    # passages, only the metrics that do not judge them.
                    _judged_names = harness_metrics(
                        has_context=_needs_context, names=_harness.get("judge_metrics")
                    )
                    _judge_metrics_used = list(_judged_names)

                    _judge_report: Dict[str, Dict[str, Any]] = {}
                    # Each judge pass under a stage name of its own, so the
                    # meter splits the judges' calls and tokens by stage.
                    with llm_stage("judge"):
                        _scores, _aggregates, _failed = await _judge_answer_sets(
                            _answer_sets,
                            _pass_order,
                            gen_common_reused,
                            [i for i, ok in enumerate(gen_answerable) if ok],
                            gen_questions,
                            gen_contexts,
                            gen_ground_truths,
                            _judged_names,
                            _build_judge_llm,
                            eval_meter,
                            _judge_report,
                            retries=_judge_retries,
                        )
                    _note_lost_judgements(_gen_rows, _judge_report, metrics)
                    for _note in _failed:
                        _eval_failures.append(_note)
                    for i, row in enumerate(_gen_rows):
                        for _sfx in (_P, _C):
                            for m, v in _scores[_sfx].get(i, {}).items():
                                row[f"{m}{_sfx}"] = v
                        if has_agentic_answers:
                            for m, v in _scores[_legacy_src[i]].get(i, {}).items():
                                row[f"{m}_regen"] = v
                            if gen_agentic_answers[i]:
                                for m, v in _scores[_P].get(i, {}).items():
                                    row[f"{m}_agentic"] = v
                        else:
                            for m, v in _scores[_legacy_src[i]].get(i, {}).items():
                                row[m] = v

                    # Emit canonical unsuffixed metrics so downstream
                    # consumers (ablation.py, BenchmarkResults.significance_test
                    # and pairwise_significance) can compare agentic vs
                    # non-agentic configs using the same metric key: the
                    # loop's answer's score where it answered, else the
                    # common answer's.
                    if has_agentic_answers:
                        apply_canonical_metric_mapping(_gen_rows, metrics, base_keys=_judged_names)

                    # The abstention rule (recording.py): an abstention on an
                    # answerable question keeps no plain faithfulness, and its
                    # faithfulness_abst0 is 0. On the legacy keys too, each
                    # for the answer it scores.
                    for i, row in enumerate(_gen_rows):
                        _ok = gen_answerable[i]
                        for _sfx in (_P, _C):
                            _recording.apply_abstention_rule(row, _sfx, _ok)
                        _canonical = (
                            (gen_agentic_answers[i] or gen_answers[i])
                            if has_agentic_answers
                            else gen_answers[i]
                        )
                        for _key, _ans in (
                            ("faithfulness", _canonical),
                            ("faithfulness_agentic", gen_agentic_answers[i]),
                            ("faithfulness_regen", gen_answers[i] if has_agentic_answers else ""),
                        ):
                            if _ok and _recording.is_abstention_answer(_ans):
                                row.pop(_key, None)

                    # Aggregates are the mean over the rows that carry a score.
                    _legacy_keys = [
                        f"{m}{s}"
                        for m in _judged_names
                        for s in (("", "_regen", "_agentic") if has_agentic_answers else ("",))
                    ]
                    metrics.update(_mean_present(_gen_rows, _legacy_keys))
                    # A RAGAS result with no per-sample scores still has its
                    # aggregate, as before.
                    for m, v in _aggregates.get(_legacy_set, {}).items():
                        metrics.setdefault(f"{m}_regen" if has_agentic_answers else m, v)
                    logger.info(
                        f"Judged scores for {task.task_key}: "
                        f"{ {k: metrics[k] for k in _legacy_keys if k in metrics} }"
                    )

                    agentic_fallbacks = sum(
                        1 for s in per_sample_scores if s.get("agentic_fallback", 0.0) > 0
                    )
                    if agentic_fallbacks:
                        metrics["agentic_fallback_count"] = float(agentic_fallbacks)
                    if gen_config.get("use_agentic_rag", False) and per_sample_scores:
                        # Always reported for agentic configs, so a 0 is a
                        # measurement rather than a missing key.
                        metrics["agentic_fallback_rate"] = agentic_fallbacks / len(
                            per_sample_scores
                        )

                except Exception as exc:
                    logger.error(
                        f"RAGAS evaluation failed for {task.task_key} [{type(exc).__name__}]: {exc}"
                    )
                    logger.exception(f"RAGAS evaluation failed for {task.task_key}")
                    _eval_failures.append(f"RAGAS evaluation failed: {type(exc).__name__}: {exc}")

            # Binary judged correctness of both answers. The abstention rule
            # decides it without a judge where it can (recording.rule_correctness).
            if _rec.correctness_judge:

                def _correctness_in_thread():
                    return _score_correctness(
                        _gen_rows,
                        gen_samples,
                        _answer_sets,
                        gen_common_reused,
                        _build_judge_llm,
                        eval_meter,
                    )

                with llm_stage("judge_correctness"):
                    _correct_failure = await asyncio.to_thread(_correctness_in_thread)
                if _correct_failure:
                    _eval_failures.append(_correct_failure)

            # A second judge, on a fixed subset of queries, under _judge2: the
            # primary judge's scores are left as they are.
            if _rec.second_judge_model and _rec.second_judge_query_ids:
                _subset = _recording.subset_indices(gen_samples, _rec.second_judge_query_ids)
                if _subset:
                    _second_meter = UsageMeter()

                    def _build_second():
                        return _build_judge_llm(_rec.second_judge_model, second=True)

                    _j2 = _recording.JUDGE2
                    if _judged_names:
                        _judge2_report: Dict[str, Dict[str, Any]] = {}
                        with llm_stage("judge2"):
                            _scores2, _, _failed2 = await _judge_answer_sets(
                                _answer_sets,
                                _pass_order,
                                gen_common_reused,
                                [i for i in _subset if gen_answerable[i]],
                                gen_questions,
                                gen_contexts,
                                gen_ground_truths,
                                _judged_names,
                                _build_second,
                                _second_meter,
                                _judge2_report,
                                retries=_judge_retries,
                            )
                        _note_lost_judgements(_gen_rows, _judge2_report, metrics, _j2)
                        for _note in _failed2:
                            _eval_failures.append(f"second judge: {_note}")
                        for _sfx in (_P, _C):
                            for i, scored in _scores2[_sfx].items():
                                for m, v in scored.items():
                                    _gen_rows[i][f"{m}{_sfx}{_j2}"] = v
                        for i in _subset:
                            for _sfx in (_P, _C):
                                _recording.apply_abstention_rule(
                                    _gen_rows[i], _sfx, gen_answerable[i], _j2
                                )
                    if _rec.correctness_judge:

                        def _second_correctness():
                            return _score_correctness(
                                _gen_rows,
                                gen_samples,
                                _answer_sets,
                                gen_common_reused,
                                _build_second,
                                _second_meter,
                                extra=_j2,
                                indices=_subset,
                            )

                        with llm_stage("judge2_correctness"):
                            _f2 = await asyncio.to_thread(_second_correctness)
                        if _f2:
                            _eval_failures.append(f"second judge: {_f2}")
                    for i in _subset:
                        _gen_rows[i]["_judge2_models"] = _second_meter.models(EVAL)
                    eval_meter.merge(_second_meter)
                else:
                    logger.warning(
                        f"Second judge: none of the {len(_rec.second_judge_query_ids)} chosen "
                        f"query ids is among this task's {len(gen_samples)} questions"
                    )

            # Refused answers, scored as the design scores an abstention on an
            # answerable question (recording.apply_refusal), after the judges.
            for _sfx, _flags in gen_refused.items():
                for i, _flag in enumerate(_flags):
                    if _flag:
                        _recording.apply_refusal(_gen_rows[i], _sfx, gen_answerable[i])
                    else:
                        _gen_rows[i][f"answer_refused{_sfx}"] = 0.0
                metrics[f"answers_refused{_sfx}"] = float(sum(_flags))

            # No answer asked for on an empty final context, and answers that came
            # back empty twice: both scored as an abstention (recording.apply_empty_context).
            for _sfx in (_recording.PIPELINE, _recording.COMMON):
                for i, (_skip, _fail) in enumerate(zip(gen_skipped[_sfx], gen_failed[_sfx])):
                    _gen_rows[i][f"answer_skipped_empty_context{_sfx}"] = 1.0 if _skip else 0.0
                    if _skip or _fail:
                        _recording.apply_empty_answer(
                            _gen_rows[i], _sfx, gen_answerable[i], failed=_fail
                        )
                metrics[f"answers_skipped_empty_context{_sfx}"] = float(sum(gen_skipped[_sfx]))
                metrics[f"answers_failed{_sfx}"] = float(sum(gen_failed[_sfx]))

            # What the judge endpoint said it was, on every answer row; the
            # sampling settings each judge's requests sent (after any rewrite
            # for the model, e.g. no temperature for a model that takes none);
            # and per judge model the task's HTTP attempts, retries (RAGAS's
            # format retries among them) and timeouts.
            _judge_models = eval_meter.models(EVAL)
            _judge_sampling = eval_meter.sampling()
            _judge_transport = eval_meter.transport()
            for row in _gen_rows:
                row["_judge_models"] = _judge_models
                row["_judge_sampling"] = _judge_sampling
                row["_judge_llm_by_model"] = _judge_transport

            # The new keys' aggregates: each answer's metrics, the second
            # judge's, and the final context's gold recall.
            metrics.update(
                _mean_present(
                    _gen_rows,
                    _recording.numeric_keys(_gen_rows, (_P, _C, _recording.JUDGE2))
                    + [
                        "gold_recall_final_context",
                        "final_context_n",
                        "final_context_snippets_n",
                        "latency_pipeline_ms",
                    ],
                )
            )

            # ALCE citation quality, for answers that cite (a citing
            # generator); absent otherwise. Judge calls count as eval spend.
            def _citations_in_thread():
                with eval_meter, eval_meter.scope(EVAL):
                    return _add_citation_scores(_gen_rows, gen_answers, gen_contexts)

            _citation_failure = await asyncio.to_thread(_citations_in_thread)
            if _citation_failure:
                _eval_failures.append(_citation_failure)

            # ── Aggregate EM / Token-F1 (outside RAGAS try block) ─────────
            # Computed per-sample above; now aggregate across gen samples.
            _gen_ps = [s for s in per_sample_scores if "exact_match" in s]
            if _gen_ps:
                metrics["exact_match"] = sum(s["exact_match"] for s in _gen_ps) / len(_gen_ps)
                metrics["token_f1"] = sum(s["token_f1"] for s in _gen_ps) / len(_gen_ps)
                metrics.update(_answerability_split(_gen_ps))
                metrics.update(_mean_present(_gen_ps, _ANSWER_METRICS))
                metrics.update(
                    _mean_present(
                        _gen_ps,
                        [
                            f"{k}{s}"
                            for s in ("_regen", "_agentic")
                            for k in _SCORED_ON_EITHER_ANSWER
                        ],
                    )
                )

        # Tokens and LLM calls per query, over both tracks' rows.
        metrics.update(_per_query_costs(per_sample_scores))

    finally:
        # Release corpus ref — always called even if evaluation raises, so the
        # shared corpus is not leaked when a task errors or is cancelled.
        await _release_corpus(task.benchmark_name, corpus_key=_corpus_key)

    changed = await asyncio.to_thread(_corpus_changed, corpus_info)
    if changed:
        logger.error(changed)
        return TaskResult(
            task_key=task.task_key,
            benchmark_name=task.benchmark_name,
            config_name=task.config_name,
            run_index=task.run_index,
            error=changed,
        )

    if _n_generations:
        metrics["generations_failed"] = float(_failed_generations)
        # Each answer's own count: the arm's (an agentic loop that did not
        # answer, a speculative arm that failed) and the common prompt's.
        metrics["generations_failed_pipeline"] = float(_failed_pipeline)
        metrics["generations_failed_common"] = float(_failed_common)
        if any(gen_agentic_answers):
            # The _regen keys average these empty answers in as misses.
            metrics["generations_failed_regen"] = float(_failed_regen)
        # A few failures (a content filter, one timeout) are reported; more than
        # a tenth means the generation metrics describe the outage, not the system.
        if _failed_generations / _n_generations > max_failed_generation_rate():
            _eval_failures.append(
                _generation_failure(
                    _failed_generations, _n_generations, gen_meter.usage(SYSTEM).cut_off
                )
            )

    _system = _ran_system(
        _corpus_model,
        _corpus_dim,
        _ingestion_overrides,
        task_config,
        reranker_component=(task.config_overrides or {}).get("reranker"),
    )
    # Each track's resolved configuration (its sha256 is on every row), the
    # commit that ran, and how the run was recorded and paced.
    _system["resolved_config"] = _resolved
    if corpus_info.get("ingest_stats") is not None:
        # The ingest's counts (chunks per document, enrichment calls and cache).
        _system["ingest_stats"] = corpus_info["ingest_stats"]
    _system["git"] = _git
    _system["recording"] = _rec.record()
    # How a sample's calls are bounded: its timeout, and which layer retries answers.
    _system["sample_timeout_s"] = sample_timeout_s()
    _system["answer_retries_by"] = _answer_retry_layer
    # The judges' spend by stage (judge, judge_correctness, judge2, ...) and the
    # models that answered, beside the per-row system spend.
    # The RAGAS metrics the judge pass scored (None: no answer was judged).
    _system["judge_metrics"] = _judge_metrics_used
    _system["eval_usage"] = {
        "by_stage": eval_meter.stages(),
        "models": eval_meter.models(EVAL),
    }
    if _generation_skipped:
        _eval_failures.append(_generation_skipped)
    if _eval_failures and _retrieval_metric_keys:
        # Retrieval ran and was scored; only generation failed. Its numbers
        # would describe the failure, so they go, and the retrieval ones stay
        # with the reason: the CLI names it and exits non-zero.
        _system["generation_failed"] = "; ".join(_eval_failures)
        metrics = {k: v for k, v in metrics.items() if k in _retrieval_metric_keys}
        per_sample_scores = per_sample_scores[:_retrieval_rows]
        _eval_failures = []
    # What reached each stage: the configuration each track searched with
    # (session plus this arm's overrides; the retrieval track's routing and
    # depth forced, the generation track's the arm's own) and the components
    # it named. The split keys are recorded per track whether or not the track
    # ran, and `tracks` says which did; the bundle's isolation check compares
    # these across arms.
    try:
        from lasagna.core.config import rag_config as _rc

        from .stages import stage_manifest, track_manifest

        _manifest_components = {
            k: v
            for k, v in (task.config_overrides or {}).items()
            if k in _COMPONENT_KEYS and isinstance(v, str)
        }
        _manifest_harness = {
            "metric_k": _metric_k,
            "retrieval_chunk_overfetch": _chunk_overfetch,
            # Only when set, so every other arm's retriever digest is the
            # one it always had.
            **({"no_rag": True} if _no_rag(task) else {}),
        }
        # Forced the same way whether or not retrieval ran, so an arm digests
        # alike on a retrieval-only run and a full one.
        _retrieval_track_config = dict(task_config)
        _fix_retrieval_routing(_retrieval_track_config)
        # The order each track used: the retrieval track always scores the
        # ranked list; the generator reads its passages reordered when the
        # arm says so. Without this the manifest showed reordering off (the
        # retrieval setting) for an arm whose generator read the reordered
        # list.
        _track_order = _context_order(
            _rc.with_session(shared_session_id).with_query_overrides(gen_config)
        )
        _system["stages"] = track_manifest(
            {
                track: stage_manifest(
                    _rc.with_session(shared_session_id).with_query_overrides(config),
                    _manifest_components,
                    harness={**_manifest_harness, "context_order": _track_order[track]},
                )
                for track, config in (
                    ("retrieval", _retrieval_track_config),
                    ("generation", gen_config),
                )
            }
        )
        _system["tracks"] = [
            track for track, ran in (("retrieval", ir_samples), ("generation", gen_samples)) if ran
        ]
    except Exception as exc:  # the manifest must never cost a result
        logger.warning(f"Could not record the stage manifest: {exc}")
    _routing_tiers = {
        track: dict(sorted(counts.items()))
        for track, counts in (("retrieval", _ir_routing_tiers), ("generation", _gen_routing_tiers))
        if counts
    }
    if _routing_tiers:
        _system["routing_tiers"] = _routing_tiers
    if _context_free:
        # Read by the reports, which say why this arm has no faithfulness.
        _system["generator_context"] = "none"
    # Only when something fell back, so a clean task's row, and the run id of
    # its bundle, are what they were. Outside the comparability key, which
    # reads named fields only: the bundle's integrity block reports it.
    _fell_back = {
        track: tally.to_dict()
        for track, tally in (("retrieval", _ir_degraded), ("generation", _gen_degraded))
        if tally.to_dict()
    }
    if _fell_back:
        _system["degraded_stages"] = _fell_back
    if corpus_info.get("graph"):
        # Whether this corpus's knowledge graph was built by this run, reused
        # from an earlier one, or rebuilt because a reused corpus had none (#55).
        # Outside the comparability key, which reads named fields only.
        _system["graph"] = corpus_info["graph"]
        _graph = corpus_info["graph"]
        # Every query of the arm ran on a graph missing documents, or on none
        # at all: a fallback, reported as the bundle reports the others (#84),
        # under the stage name the search's own graph expansion records.
        _cause = f" ({_graph['error']})" if _graph.get("error") else ""
        _why = None
        if _graph.get("state") == "incomplete":
            _of = _graph.get("documents", 0) + _graph.get("missing", 0)
            _why = f"the corpus graph is missing {_graph.get('missing')} of {_of} documents"
            _why += _cause
        elif _graph.get("state") == "unknown":
            _why = "the corpus graph could not be checked" + _cause
        elif _graph.get("entities") == 0 and _graph.get("unparsed_chunks"):
            # An endpoint that answers 200 with no JSON (a reasoning model's
            # empty content, a proxy's HTML page) leaves every document done
            # and the graph empty.
            _why = (
                "the corpus graph is empty: "
                f"{_graph['unparsed_chunks']} replies of the extraction model held no readable JSON"
            )
        if _why:
            for _track, _tally in (("retrieval", _ir_degraded), ("generation", _gen_degraded)):
                if not _tally.queries:
                    continue
                _stages = _system.setdefault("degraded_stages", {}).setdefault(_track, {})
                _before = _stages.get("graphrag") or {}
                _stages["graphrag"] = {
                    **_before,
                    "queries": _tally.queries,
                    "of": _tally.queries,
                    "reasons": [{"reason": _why, "queries": _tally.queries}]
                    + list(_before.get("reasons") or []),
                }

    result = TaskResult(
        task_key=task.task_key,
        benchmark_name=task.benchmark_name,
        config_name=task.config_name,
        run_index=task.run_index,
        metrics=metrics,
        per_sample_scores=per_sample_scores,
        duration_seconds=time.monotonic() - start,
        # Deduplicate: e2e samples appear in both ir_samples and gen_samples
        n_samples=len({s.query_id for s in ir_samples} | {s.query_id for s in gen_samples}),
        error="; ".join(_eval_failures) or None,
        system=_system,
    )
    result.compute_latency_stats()
    _record_eval_usage(result, eval_meter)
    return result


async def run_benchmark(
    benchmark: str,
    n_samples: Optional[int] = 100,
    mode: str = "auto",
    n_runs: int = 1,
    seed: int = 42,
    output_dir: Optional[str] = None,
    eval_fn: Optional[Callable] = None,
    **kwargs: Any,
) -> BenchmarkResults:
    """One-liner benchmark execution.

    Example::

        from lasagna.sdk import run_benchmark

        results = await run_benchmark("beir/nfcorpus", n_samples=100)
        print(results.to_markdown())

    Args:
        benchmark: Benchmark name (e.g. ``"beir/nfcorpus"``).
        n_samples: Number of samples to evaluate.
        mode: ``"offline"`` or ``"live"``.
        n_runs: Number of runs for variance estimation.
        seed: Random seed.
        output_dir: Optional output directory.
        eval_fn: Optional custom evaluation function.
        **kwargs: Additional pipeline config overrides.

    Returns:
        :class:`BenchmarkResults`.
    """
    config = ExperimentConfig(
        name=f"benchmark_{benchmark.replace('/', '_')}",
        benchmarks=[BenchmarkSpec(name=benchmark, n_samples=n_samples)],
        mode=mode,
        n_runs=n_runs,
        seed=seed,
        output_dir=output_dir or "",
        pipeline=PipelineSweepSpec(
            config_overrides=[kwargs] if kwargs else [],
        ),
    )

    exp = Experiment(config=config, eval_fn=eval_fn)
    try:
        return await exp.run()
    finally:
        # Milvus Lite's threads are not daemons; without this a script that
        # ends with run_benchmark() never exits. A later call reopens it.
        from ..api.rag_backend import close_backend

        close_backend()
