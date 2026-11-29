"""RAGAS evaluation integration for RAG pipeline benchmarking.

Wraps the ragas library to evaluate RAG pipelines on standard metrics
like Faithfulness, Context Precision, Context Recall, and Factual Correctness.

Requirements: pip install lasagna-rag[eval]

Example:
    from lasagna.knowledge_evaluation_sdk.ragas_evaluator import RAGASEvaluator

    evaluator = RAGASEvaluator()
    results = evaluator.evaluate_from_samples(
        questions=["What is RAG?"],
        answers=["RAG is Retrieval-Augmented Generation..."],
        contexts=[["RAG combines retrieval with generation..."]],
        ground_truths=["RAG is a technique that..."],
    )
    print(results)  # {'faithfulness': 0.92, 'context_precision': 0.85, ...}
"""

import functools
import json
import contextlib
import contextvars
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from loguru import logger


# Lazy imports to avoid hard dependency
def _import_ragas():
    """Import ragas components with helpful error messages."""
    try:
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            Faithfulness,
            AnswerRelevancy,
            LLMContextRecall,
            FactualCorrectness,
            LLMContextPrecisionWithReference,
        )
        from ragas import EvaluationDataset, SingleTurnSample

        classes = {
            "evaluate": ragas_evaluate,
            "Faithfulness": Faithfulness,
            "AnswerRelevancy": AnswerRelevancy,
            "LLMContextRecall": LLMContextRecall,
            "FactualCorrectness": FactualCorrectness,
            "LLMContextPrecisionWithReference": LLMContextPrecisionWithReference,
            "EvaluationDataset": EvaluationDataset,
            "SingleTurnSample": SingleTurnSample,
        }
    except ImportError:
        raise ImportError(
            "ragas is required for evaluation. Install with: pip install lasagna-rag[eval]"
        )
    # Opt-in metrics, imported one by one: a RAGAS release that drops one must
    # cost that metric (reported as unknown), not every other metric too.
    import ragas.metrics as _metrics

    for name in ("NoiseSensitivity", "ContextRelevance"):
        try:
            classes[name] = getattr(_metrics, name)
        except (AttributeError, ImportError):
            pass
    return classes


# Mapping of metric names to RAGAS metric classes
METRIC_MAP = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "AnswerRelevancy",
    "context_recall": "LLMContextRecall",
    "factual_correctness": "FactualCorrectness",
    "context_precision": "LLMContextPrecisionWithReference",
    # Opt-in (RAG_EVAL_JUDGE_METRICS), for their judge cost:
    # RAGAS noise sensitivity (relevant mode): the share of the answer's claims
    # that are wrong yet supported by some retrieved context, i.e. errors the
    # retrieved noise led the generator into. LOWER is better.
    "noise_sensitivity": "NoiseSensitivity",
    # Context relevance without a reference (the TruLens RAG triad's first
    # leg; RAGAS's NVIDIA-style judge): how relevant the retrieved contexts
    # are to the question, for corpora with no relevance judgements.
    "context_relevance": "ContextRelevance",
}

# RAGAS v0.4 uses full class names as result keys, not our short aliases.
# This mapping converts RAGAS result keys back to our short names.
_RAGAS_KEY_MAP = {
    "faithfulness": ["faithfulness"],
    "answer_relevancy": ["answer_relevancy", "answer_relevance"],
    "context_recall": ["context_recall", "llm_context_recall"],
    "factual_correctness": ["factual_correctness"],
    "context_precision": [
        "context_precision",
        "llm_context_precision_with_reference",
    ],
    "noise_sensitivity": ["noise_sensitivity"],
    "context_relevance": ["context_relevance", "nv_context_relevance"],
}


class UnusableMetric(Exception):
    """Every judgement for a metric was unusable; it has no score."""


#: RAGAS's own limit on a judge reply (``InstructorModelArgs.max_tokens``), the
#: judge's when ``RAG_EVAL_JUDGE_MAX_TOKENS`` sets none.
RAGAS_JUDGE_MAX_TOKENS = 1024


def judge_max_tokens() -> Optional[int]:
    """``RAG_EVAL_JUDGE_MAX_TOKENS``, or None to keep RAGAS's limit.

    A reasoning model as judge (Qwen3, the DeepSeek-R1 distills, gpt-oss)
    reasons before it answers, and the reasoning counts against this limit: at
    RAGAS's 1024 its judgements are cut off.
    """
    raw = os.environ.get("RAG_EVAL_JUDGE_MAX_TOKENS", "").strip()
    if not raw:
        return None
    if not raw.isdigit() or int(raw) == 0:
        raise ValueError(
            f"RAG_EVAL_JUDGE_MAX_TOKENS must be a whole number of tokens above 0, not {raw!r}"
        )
    return int(raw)


#: Request fields the judge sets itself. The extra body's fields replace the
#: request's, so these would make the run record false or break the judge.
_JUDGE_OWN_FIELDS = frozenset(
    {
        "model",
        "messages",
        "response_format",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
    }
)


#: Set while an answer whose score came back missing is judged again.
_REJUDGING: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "lasagna_rejudging", default=False
)


@contextlib.contextmanager
def rejudging():
    """Judge requests made inside are retries: they add ``RAG_EVAL_JUDGE_RETRY_EXTRA_BODY``."""
    token = _REJUDGING.set(True)
    try:
        yield
    finally:
        _REJUDGING.reset(token)


def judge_extra_body() -> Optional[Dict[str, Any]]:
    """``RAG_EVAL_JUDGE_EXTRA_BODY``: fields added to every judge request, or None.

    For fields a server reads that the judge does not set, such as turning a
    model's reasoning off: for Qwen3, ``{"chat_template_kwargs":
    {"enable_thinking": false}}`` on vLLM or SGLang and ``{"reasoning_effort":
    "none"}`` on Ollama's ``/v1``. A JSON object that sets none of the fields
    the judge sets itself; anything else is refused. The value is not repeated
    in the error, as it may hold what a server takes as a credential.
    """
    body: Dict[str, Any] = {}
    names = ["RAG_EVAL_JUDGE_EXTRA_BODY"]
    if _REJUDGING.get():
        # A retry must be a new call: an endpoint that caches responses (a
        # LiteLLM proxy) would return the reply that lost the score again.
        # For LiteLLM: {"cache": {"no-cache": true}}.
        names.append("RAG_EVAL_JUDGE_RETRY_EXTRA_BODY")
    for name in names:
        raw = os.environ.get(name, "").strip()
        if not raw:
            continue
        try:
            part = json.loads(raw)
        except ValueError:
            part = None
        if not isinstance(part, dict):
            raise ValueError(f"{name} must be a JSON object")
        own = sorted(_JUDGE_OWN_FIELDS & set(part))
        if own:
            raise ValueError(
                f"{name} may not set {', '.join(own)}: the judge sets "
                f"them itself (its token limit is RAG_EVAL_JUDGE_MAX_TOKENS)"
            )
        body.update(part)
    return body or None


class _CutOff:
    """How many of one judge's replies stopped at its token limit, and that limit."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.count = 0
        self._lock = threading.Lock()

    def add(self) -> None:
        with self._lock:  # RAGAS runs judgements in several threads
            self.count += 1


#: The judge attribute that holds its ``_CutOff`` (set by ``_build_judge_llm``).
CUT_OFF_ATTR = "_lasagna_cut_off"


def count_cut_off_replies(client: Any, limit: int) -> _CutOff:
    """Count, on ``client`` in place, the replies cut off at the token limit.

    instructor turns such a reply (``finish_reason: length``) into
    ``IncompleteOutputException`` and RAGAS into NaN, so this count is all that
    says why the judgement was lost. Patched in place, as
    ``instrument_openai_client`` is: instructor dispatches on
    ``isinstance(client, OpenAI)``. Never raises.
    """
    tally = _CutOff(limit)
    try:
        completions = client.chat.completions
        for name in ("create", "parse"):
            original = getattr(completions, name, None)
            if original is None:
                continue

            def counted(*args: Any, _original: Any = original, **kwargs: Any) -> Any:
                response = _original(*args, **kwargs)
                choices = getattr(response, "choices", None) or ()
                if any(getattr(c, "finish_reason", None) == "length" for c in choices):
                    tally.add()
                return response

            setattr(completions, name, functools.wraps(original)(counted))
    except Exception as exc:  # noqa: BLE001 - a missing count must never break the judge
        logger.debug(f"Could not count the judge's cut-off replies: {exc}")
    return tally


def _tally(judge: Any) -> Optional[_CutOff]:
    """``judge``'s tally, read from its own attributes.

    Not ``getattr``: on a ``Mock`` judge that returns a made-up child.
    """
    tally = getattr(judge, "__dict__", {}).get(CUT_OFF_ATTR)
    return tally if isinstance(tally, _CutOff) else None


def cut_off_replies(judge: Any) -> int:
    """How many of ``judge``'s replies so far were cut off at its token limit."""
    tally = _tally(judge)
    return tally.count if tally else 0


def cut_off_note(judge: Any, since: int = 0) -> str:
    """Why ``judge``'s replies after the first ``since`` were lost, and the fix; "" if none were."""
    tally = _tally(judge)
    count = tally.count - since if tally else 0
    if count <= 0:
        return ""
    replies = "reply was" if count == 1 else "replies were"
    return (
        f"{count} judge {replies} cut off at the judge's limit of {tally.limit} output "
        f"tokens, which a reasoning model can spend before it answers: raise "
        f"RAG_EVAL_JUDGE_MAX_TOKENS"
    )


def _extract_score(result: Any, metric_name: str) -> float:
    """Extract a scalar score from a RAGAS result for a given metric.

    RAGAS v0.4 returns lists of per-sample scores from result[key],
    not aggregated scalars. This function averages them.
    """
    candidates = _RAGAS_KEY_MAP.get(metric_name, [metric_name])
    for key in candidates:
        try:
            val = result[key]
        except (KeyError, IndexError):
            continue
        if isinstance(val, list):
            nums = [v for v in val if isinstance(v, (int, float)) and v == v]  # skip NaN
            dropped = len(val) - len(nums)

            if not nums:
                # Every judgement failed. A 0.0 here was indistinguishable from
                # the model genuinely scoring zero, and runs were reported as
                # successful zeros. Raise so the caller records the metric as
                # failed and leaves it out of the scores.
                logger.error(
                    f"Metric '{metric_name}': all {len(val)} judgements were "
                    f"unusable (NaN); recording the metric as failed."
                )
                raise UnusableMetric(metric_name)

            if dropped:
                # The mean is over survivors, so the denominator silently
                # changed. A score over 60 of 100 samples is a different claim
                # from a score over 100.
                logger.warning(
                    f"Metric '{metric_name}': {dropped} of {len(val)} judgements "
                    f"were unusable (NaN) and excluded. Score is the mean over "
                    f"the remaining {len(nums)} samples, not all {len(val)}."
                )
            return sum(nums) / len(nums)
        if isinstance(val, (int, float)):
            return float(val)
    raise KeyError(f"Metric '{metric_name}' not found in RAGAS result")


DEFAULT_METRICS = ["faithfulness", "context_recall", "context_precision"]

#: What the benchmark harness asks the judge for. ``factual_correctness`` is
#: the only judged metric that compares the answer with the reference answer;
#: without it a live run measured groundedness and context quality but never
#: whether the answer was right, except by exact match.
HARNESS_METRICS = [*DEFAULT_METRICS, "factual_correctness"]

#: Metrics that judge the retrieved contexts, so need some.
_NEEDS_CONTEXT = frozenset(
    {
        "faithfulness",
        "context_recall",
        "context_precision",
        "noise_sensitivity",
        "context_relevance",
    }
)


def harness_metrics(has_context: bool = True, names: Any = None) -> List[str]:
    """The judged metrics the harness requests: ``names`` (an arm's
    ``judge_metrics`` harness key: a list or a comma-separated string), else
    ``RAG_EVAL_JUDGE_METRICS`` (comma-separated names from :data:`METRIC_MAP`),
    else :data:`HARNESS_METRICS`.

    Raises ``ValueError`` on an unknown name, since a misspelt metric would
    otherwise be skipped and its absence read as "not requested". Without
    contexts, the metrics that judge them are dropped.
    """
    raw = names if names not in (None, "", []) else os.environ.get("RAG_EVAL_JUDGE_METRICS", "")
    if isinstance(raw, (list, tuple)):
        raw = ",".join(str(n) for n in raw)
    names = [n.strip() for n in str(raw).split(",") if n.strip()] or list(HARNESS_METRICS)
    unknown = sorted(set(names) - set(METRIC_MAP))
    if unknown:
        raise ValueError(
            f"RAG_EVAL_JUDGE_METRICS names unknown metric(s) {unknown}; known: {sorted(METRIC_MAP)}"
        )
    if not has_context:
        names = [n for n in names if n not in _NEEDS_CONTEXT]
    return list(dict.fromkeys(names))


class RAGASEvaluator:
    """Evaluate RAG pipelines using RAGAS metrics.

    Supports both raw sample evaluation and pipeline-integrated evaluation.
    """

    def __init__(self, llm: Any = None, embeddings: Any = None):
        """Initialize the evaluator.

        Args:
            llm: Optional LangChain-compatible LLM for evaluation.
                 If None, ragas will use its default.
            embeddings: Optional embedding model for evaluation metrics.
        """
        self._llm = llm
        self._embeddings = embeddings

    def evaluate_from_samples(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: Optional[List[str]] = None,
        metrics: Optional[List[str]] = None,
        batch_size: int = 8,
    ) -> Dict[str, float]:
        """Evaluate from raw question/answer/context samples.

        Args:
            questions: List of questions
            answers: List of generated answers
            contexts: List of retrieved context lists (one list per question)
            ground_truths: Optional list of ground truth answers
            metrics: List of metric names (default: faithfulness, context_recall, context_precision)

        Returns:
            Dict mapping metric name to score
        """
        ragas = _import_ragas()
        metric_names = metrics or DEFAULT_METRICS

        # Build RAGAS samples
        samples = []
        for i, (q, a, ctx) in enumerate(zip(questions, answers, contexts)):
            sample_kwargs = {
                "user_input": q,
                "response": a,
                "retrieved_contexts": ctx,
            }
            if ground_truths and i < len(ground_truths):
                sample_kwargs["reference"] = ground_truths[i]
            samples.append(ragas["SingleTurnSample"](**sample_kwargs))

        dataset = ragas["EvaluationDataset"](samples=samples)

        # Build metric instances
        metric_instances = []
        for name in metric_names:
            ragas_class_name = METRIC_MAP.get(name)
            if ragas_class_name and ragas_class_name in ragas:
                metric_instances.append(ragas[ragas_class_name]())
            else:
                logger.warning(f"Unknown metric '{name}', skipping")

        if not metric_instances:
            logger.warning("No valid metrics specified")
            return {}

        # Run evaluation — batch_size limits concurrent LLM gateway calls to
        # avoid rate-limit exhaustion (hosted proxies often allow little concurrency).
        eval_kwargs = {"dataset": dataset, "metrics": metric_instances}
        if self._llm:
            eval_kwargs["llm"] = self._llm
        if self._embeddings:
            eval_kwargs["embeddings"] = self._embeddings
        if batch_size:
            from lasagna.core.rate_limiter import clamp_to_inflight

            # Never more judge calls at once than the judge's calls-in-flight cap.
            eval_kwargs["batch_size"] = clamp_to_inflight(batch_size, self._llm)

        try:
            result = ragas["evaluate"](**eval_kwargs)
            scores = {}
            for name in metric_names:
                try:
                    try:
                        scores[name] = _extract_score(result, name)
                    except UnusableMetric:
                        continue  # failed, not zero
                except KeyError:
                    # A requested metric RAGAS never returned. Silently omitting
                    # it makes the metric look un-requested rather than failed.
                    logger.warning(
                        f"Metric '{name}' was requested but absent from the "
                        f"RAGAS result; it will be missing from this run's scores."
                    )
            return scores
        except Exception as e:
            logger.error(f"RAGAS evaluation failed: {e}")
            return {}

    def evaluate(
        self,
        dataset: Any = None,
        pipeline: Any = None,
        metrics: Optional[List[str]] = None,
        **kwargs,
    ) -> Dict[str, float]:
        """Evaluate a pipeline on a dataset (for KnowledgePipeline integration).

        This is the method called by KnowledgePipeline.evaluate().

        Args:
            dataset: Evaluation dataset
            pipeline: KnowledgePipeline instance
            metrics: List of metric names

        Returns:
            Dict mapping metric name to score
        """
        if dataset is None:
            logger.warning("No dataset provided for evaluation")
            return {}

        # If dataset is already a list of dicts, convert
        if isinstance(dataset, list) and dataset and isinstance(dataset[0], dict):
            return self.evaluate_from_samples(
                questions=[d.get("question", d.get("user_input", "")) for d in dataset],
                answers=[d.get("answer", d.get("response", "")) for d in dataset],
                contexts=[d.get("contexts", d.get("retrieved_contexts", [])) for d in dataset],
                ground_truths=[d.get("ground_truth", d.get("reference")) for d in dataset],
                metrics=metrics,
            )

        # If it's already a RAGAS EvaluationDataset, use it directly
        ragas = _import_ragas()
        metric_names = metrics or DEFAULT_METRICS
        metric_instances = []
        for name in metric_names:
            ragas_class_name = METRIC_MAP.get(name)
            if ragas_class_name and ragas_class_name in ragas:
                metric_instances.append(ragas[ragas_class_name]())

        eval_kwargs = {"dataset": dataset, "metrics": metric_instances}
        if self._llm:
            eval_kwargs["llm"] = self._llm
        if self._embeddings:
            eval_kwargs["embeddings"] = self._embeddings

        try:
            result = ragas["evaluate"](**eval_kwargs)
            scores = {}
            for name in metric_names:
                try:
                    try:
                        scores[name] = _extract_score(result, name)
                    except UnusableMetric:
                        continue  # failed, not zero
                except KeyError:
                    # A requested metric RAGAS never returned. Silently omitting
                    # it makes the metric look un-requested rather than failed.
                    logger.warning(
                        f"Metric '{name}' was requested but absent from the "
                        f"RAGAS result; it will be missing from this run's scores."
                    )
            return scores
        except Exception as e:
            logger.error(f"RAGAS evaluation failed: {e}")
            return {}

    def evaluate_detailed(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: Optional[List[str]] = None,
        metrics: Optional[List[str]] = None,
        batch_size: int = 8,
    ) -> "DetailedEvalResult":
        """Evaluate with both aggregate and per-sample scores.

        Unlike ``evaluate_from_samples()`` which returns only aggregate scores,
        this method preserves per-sample scores — essential for paired
        significance testing via ``AblationResults.significance_test()``.

        Args:
            questions: List of questions
            answers: List of generated answers
            contexts: List of retrieved context lists (one list per question)
            ground_truths: Optional list of ground truth answers
            metrics: List of metric names
            batch_size: Max concurrent RAGAS LLM calls (limits proxy load)

        Returns:
            DetailedEvalResult with ``.aggregate`` (Dict[str, float]) and
            ``.per_sample`` (List[Dict[str, float]]) attributes.
        """
        ragas = _import_ragas()
        metric_names = metrics or DEFAULT_METRICS
        cut_off_before = cut_off_replies(self._llm)

        # Build RAGAS samples
        samples = []
        for i, (q, a, ctx) in enumerate(zip(questions, answers, contexts)):
            sample_kwargs = {
                "user_input": q,
                "response": a,
                "retrieved_contexts": ctx,
            }
            if ground_truths and i < len(ground_truths):
                sample_kwargs["reference"] = ground_truths[i]
            samples.append(ragas["SingleTurnSample"](**sample_kwargs))

        dataset = ragas["EvaluationDataset"](samples=samples)

        # Build metric instances
        metric_instances = []
        active_metric_names = []
        for name in metric_names:
            ragas_class_name = METRIC_MAP.get(name)
            if ragas_class_name and ragas_class_name in ragas:
                metric_instances.append(ragas[ragas_class_name]())
                active_metric_names.append(name)
            else:
                logger.warning(f"Unknown metric '{name}', skipping")

        if not metric_instances:
            logger.warning("No valid metrics specified")
            return DetailedEvalResult(aggregate={}, per_sample=[])

        # Run evaluation — batch_size limits concurrent LLM calls to avoid
        # rate-limit exhaustion (hosted proxies often allow little concurrency).
        eval_kwargs = {"dataset": dataset, "metrics": metric_instances}
        if self._llm:
            eval_kwargs["llm"] = self._llm
        if self._embeddings:
            eval_kwargs["embeddings"] = self._embeddings
        if batch_size:
            from lasagna.core.rate_limiter import clamp_to_inflight

            # Never more judge calls at once than the judge's calls-in-flight cap.
            eval_kwargs["batch_size"] = clamp_to_inflight(batch_size, self._llm)

        try:
            result = ragas["evaluate"](**eval_kwargs)

            # Extract aggregate scores (RAGAS v0.4 returns lists, not scalars)
            aggregate: Dict[str, float] = {}
            failed_metrics: List[str] = []
            for name in active_metric_names:
                try:
                    aggregate[name] = _extract_score(result, name)
                except UnusableMetric:
                    failed_metrics.append(name)
                except KeyError:
                    logger.warning(
                        f"Metric '{name}' was requested but absent from the "
                        f"RAGAS result; it will be missing from the aggregate."
                    )

            # Extract per-sample scores from RAGAS result DataFrame
            per_sample: List[Dict[str, float]] = []
            try:
                df = result.to_pandas()
                logger.debug(f"RAGAS DataFrame columns: {list(df.columns)}, shape: {df.shape}")
                # Build reverse map: DataFrame column → our metric name
                col_to_name: Dict[str, str] = {}
                for name in active_metric_names:
                    for candidate in _RAGAS_KEY_MAP.get(name, [name]):
                        if candidate in df.columns:
                            col_to_name[candidate] = name
                            break

                if not col_to_name:
                    logger.warning(
                        f"No metric columns matched in RAGAS DataFrame. "
                        f"Expected: {active_metric_names}, "
                        f"Available: {[c for c in df.columns if c not in ('question', 'answer', 'contexts', 'ground_truth')]}"
                    )

                for _, row in df.iterrows():
                    sample_scores: Dict[str, float] = {}
                    for col, name in col_to_name.items():
                        val = row[col]
                        if isinstance(val, (int, float)) and val == val:  # skip NaN
                            sample_scores[name] = float(val)
                    per_sample.append(sample_scores)

                if per_sample:
                    logger.info(
                        f"Extracted per-sample scores for {len(per_sample)} samples, "
                        f"metrics: {list(col_to_name.values())}"
                    )
            except Exception as e:
                logger.warning(
                    f"Could not extract per-sample scores via to_pandas(): {e}. "
                    f"Result type: {type(result).__name__}. "
                    "Trying list-based fallback."
                )
                # Fallback: RAGAS result[metric] returns lists of per-sample scores
                try:
                    n_samples = len(questions) if questions else 0
                    per_sample = [{} for _ in range(n_samples)]
                    for name in active_metric_names:
                        for candidate in _RAGAS_KEY_MAP.get(name, [name]):
                            try:
                                vals = result[candidate]
                                if isinstance(vals, list) and len(vals) == n_samples:
                                    for i, v in enumerate(vals):
                                        if isinstance(v, (int, float)) and v == v:
                                            per_sample[i][name] = float(v)
                                    break
                            except (KeyError, IndexError):
                                continue
                    # Remove empty dicts
                    if all(not d for d in per_sample):
                        per_sample = []
                        logger.warning("List-based fallback also yielded no per-sample scores")
                    else:
                        logger.info(
                            f"Extracted per-sample scores via list fallback "
                            f"for {sum(1 for d in per_sample if d)} / {n_samples} samples"
                        )
                except Exception as e2:
                    logger.warning(f"List-based fallback also failed: {e2}")
                    per_sample = []

            return DetailedEvalResult(
                aggregate=aggregate,
                per_sample=per_sample,
                failed_metrics=failed_metrics,
                cut_off_note=self._cut_off_since(cut_off_before),
            )

        except Exception as e:
            logger.error(f"RAGAS detailed evaluation failed: {e}")
            return DetailedEvalResult(
                aggregate={},
                per_sample=[],
                failed_metrics=list(active_metric_names),
                cut_off_note=self._cut_off_since(cut_off_before),
            )

    def _cut_off_since(self, before: int) -> str:
        """The judge's replies cut off since ``before``, logged with the fix when any were."""
        note = cut_off_note(self._llm, before)
        if note:
            logger.warning(f"RAGAS: {note}.")
        return note


@dataclass
class DetailedEvalResult:
    """Evaluation result containing both aggregate and per-sample scores.

    Attributes:
        aggregate: Dict mapping metric name to aggregate score.
        per_sample: List of dicts, one per sample, mapping metric name to score.
            Empty list if per-sample extraction failed.
        failed_metrics: Metrics that were requested but could not be scored
            (every judgement unusable, or the evaluation itself failed). They
            are absent from ``aggregate``, never reported as 0.0.
        cut_off_note: How many of the judge's replies in this evaluation were
            cut off at its token limit, and the fix; empty when none were.
    """

    aggregate: Dict[str, float] = field(default_factory=dict)
    per_sample: List[Dict[str, float]] = field(default_factory=list)
    failed_metrics: List[str] = field(default_factory=list)
    cut_off_note: str = ""

    def scores_for_metric(self, metric: str) -> List[float]:
        """Extract per-sample scores for a single metric.

        Args:
            metric: Metric name (e.g., "faithfulness")

        Returns:
            List of per-sample scores.

        Raises:
            ValueError: If no per-sample scores are available.
        """
        if not self.per_sample:
            raise ValueError(
                f"No per-sample scores available for metric '{metric}'. "
                "Ensure evaluate_detailed() completed successfully."
            )
        return [s.get(metric, 0.0) for s in self.per_sample]
