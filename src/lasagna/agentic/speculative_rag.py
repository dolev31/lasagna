"""Speculative RAG: drafts from subsets of the passages, then a verifier picks one.

Generates one draft answer per subset of the retrieved passages, has a
verifier score every draft against all the passages, and returns the draft it
scores highest.

Reference: Wang et al., "Speculative RAG: Enhancing Retrieval Augmented
Generation through Drafting", 2024 (arXiv:2407.08223).

This is an answer step, not a retrieval loop: the evaluation harness calls it
on the passages a search returned, with the agent loop off
(``use_agentic_rag: false``), so the answer it returns is the verified draft.
It differs from the paper in that the drafter is a prompted general model
(``speculative_drafter_model``, by default the generator's own) rather than a
fine-tuned specialist, subsets are contiguous windows of the ranked passages
rather than one passage per cluster, and the verifier gives one 0-1 score
rather than the drafter's and its own token probabilities.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from loguru import logger

from lasagna.utils.token_usage import llm_stage


@dataclass
class DraftAnswer:
    """A candidate answer generated from a subset of contexts."""

    answer: str
    context_indices: List[int]  # which chunks were used
    confidence: float = 0.0
    verification_score: float = 0.0
    #: The verifier's reply, as given.
    verifier_reply: str = ""
    #: Why this draft was not written or not verified; empty when it was.
    error: str = ""
    #: The draft or its verification was refused by the provider's content
    #: filter: not written, or not verified, and never a failure of the run.
    refused: bool = False


@dataclass
class SpeculativeResult:
    """What one question's draft-and-verify run did, for a harness to record.

    ``answer`` is the verified draft, written from ``final_contexts``
    (positions ``final_context_indices`` in the contexts given). ``trace`` is
    the same record every agentic gate level leaves (``lasagna.agentic.trace``).
    """

    answer: str
    final_contexts: List[str]
    final_context_indices: List[int]
    drafts: List[DraftAnswer]
    llm_calls: int
    llm_calls_by_stage: Dict[str, int]
    models: Dict[str, str]
    gate_decisions: List[Dict[str, Any]]
    errors: List[str] = field(default_factory=list)
    iterations: int = 1
    #: Passages the level was given (its drafts are written from subsets of them).
    n_contexts: int = 0
    #: Calls the content filter refused, and whether that left no answer.
    refused_calls: int = 0
    answer_refused: bool = False

    @property
    def trace(self) -> Dict[str, Any]:
        from lasagna.agentic.trace import gate_counters

        trace = {
            "method": "speculative",
            "iterations": self.iterations,
            "llm_calls": self.llm_calls,
            "llm_calls_by_stage": dict(self.llm_calls_by_stage),
            "gate_decisions": [dict(d) for d in self.gate_decisions],
            "final_context": [{"context_index": i} for i in self.final_context_indices],
            "models": dict(self.models),
            "n_drafts": len(self.drafts),
            "n_contexts": self.n_contexts,
            "errors": list(self.errors),
            "stop_reason": "verified_draft" if self.answer else "no_draft",
            "refused_calls": self.refused_calls,
            "answer_refused": self.answer_refused,
        }
        trace["counters"] = gate_counters(trace)
        return trace


_SCORE = re.compile(r"\d+(?:\.\d+)?")


def parse_score(text: str) -> Optional[float]:
    """The verifier's score: the first number in its reply, when it is in [0, 1]."""
    match = _SCORE.search(text or "")
    if not match:
        return None
    score = float(match.group(0))
    return score if 0.0 <= score <= 1.0 else None


def _setting(config: Any, key: str) -> Any:
    """``key`` from a settings mapping or a config object, else the process default."""
    value = config.get(key) if isinstance(config, Mapping) else getattr(config, key, None)
    if value is None:
        from lasagna.core.config import rag_config

        value = getattr(rag_config, key)
    return value


class SpeculativeRAG:
    """Generate drafts from passage subsets and return the one the verifier scores highest.

    Strategy:
    1. Partition the contexts into up to ``n_drafts`` windows of ``subset_size``.
    2. Write one draft from each window (drafter, one call each).
    3. Score every draft against all the contexts (verifier, one call each).
    4. Return the highest-scoring draft; a tie goes to the earlier window.

    LLM calls per question: one draft and one verification per window.

    Fails closed: a draft that fails or comes back empty, or a verification
    that fails or gives no score in [0, 1], raises under strict stages.
    Otherwise the draft is dropped, unwritten or unverified, and the reason is
    recorded in ``SpeculativeResult.errors``. With no verified draft the answer
    is empty: there is no silent single-pass fallback.

    Args:
        draft_llm: LLM for generating draft answers (can be smaller/faster).
        verifier_llm: LLM for verifying drafts; the drafter's when omitted.
        n_drafts: Number of drafts to generate.
        subset_size: Number of context chunks per draft.
    """

    def __init__(
        self,
        draft_llm,
        verifier_llm=None,
        n_drafts: int = 3,
        subset_size: int = 3,
    ):
        self._draft_llm = draft_llm
        self._verifier_llm = verifier_llm or draft_llm
        self._n_drafts = n_drafts
        self._subset_size = subset_size
        #: The last :meth:`run` (or :meth:`generate`) result.
        self.last_result: Optional[SpeculativeResult] = None

    @classmethod
    def from_config(cls, config: Any, llm: Any) -> "SpeculativeRAG":
        """Built from an arm's settings; ``llm`` (the generator) verifies.

        ``config`` is a settings mapping (an arm's overrides) or a config
        object; a setting it lacks takes the process default. The drafter is
        ``speculative_drafter_model`` when set, else ``llm`` itself.
        """
        drafter_name = str(_setting(config, "speculative_drafter_model") or "")
        drafter = llm
        if drafter_name:
            from lasagna.providers import get_llm_provider

            drafter = get_llm_provider().get_llm(model_name=drafter_name)
        return cls(
            draft_llm=drafter,
            verifier_llm=llm,
            n_drafts=int(_setting(config, "speculative_n_drafts")),
            subset_size=int(_setting(config, "speculative_subset_size")),
        )

    async def generate(
        self,
        query: str,
        contexts: List[str],
    ) -> Tuple[str, List[DraftAnswer]]:
        """The verified draft, and every verified draft best first (see :meth:`run`).

        Kept for callers that read a tuple; the full record is on
        ``self.last_result``.
        """
        result = await self.run(query, contexts)
        verified = [d for d in result.drafts if not d.error]
        return result.answer, sorted(verified, key=lambda d: d.verification_score, reverse=True)

    async def run(self, query: str, contexts: List[str]) -> SpeculativeResult:
        """Draft, verify and select for one question."""
        from lasagna.agentic.trace import model_name, record_trace
        from lasagna.core.strict import strict_stages

        strict = strict_stages()
        calls: Dict[str, int] = {}
        models = {"draft": model_name(self._draft_llm), "verify": model_name(self._verifier_llm)}
        errors: List[str] = []
        drafts: List[DraftAnswer] = []

        if contexts:
            subsets = self._create_subsets(contexts) or [
                list(range(min(self._subset_size, len(contexts))))
            ]
            # Sequential: one call at a time keeps a hosted endpoint's rate
            # limit out of the measurement, and the call order reproducible.
            for subset_indices in subsets:
                draft = await self._generate_draft(query, contexts, subset_indices, calls)
                if draft.error:
                    if strict and not draft.refused:
                        raise RuntimeError(f"Speculative RAG draft failed: {draft.error}")
                    errors.append(f"draft {len(drafts)}: {draft.error}")
                drafts.append(draft)

        written = [d for d in drafts if not d.error]
        for d in written:
            await self._verify_draft(query, contexts, d, calls)
            if d.error:
                if strict and not d.refused:
                    raise RuntimeError(f"Speculative RAG verification failed: {d.error}")
                errors.append(f"verify {drafts.index(d)}: {d.error}")

        # Only a verified draft can be the answer: one the verifier could not
        # score is not accepted unchecked.
        verified = [d for d in written if not d.error]
        best: Optional[DraftAnswer] = None
        for d in verified:  # strict '>' keeps the earlier draft on a tie
            if best is None or d.verification_score > best.verification_score:
                best = d
        if best is None:
            logger.warning(f"Speculative RAG: no draft was verified ({len(errors)} errors)")
        else:
            logger.info(
                f"Speculative RAG: selected draft {drafts.index(best)} with score "
                f"{best.verification_score:.2f} from {len(verified)} verified drafts"
            )

        refused_calls = sum(1 for d in drafts if d.refused)
        indices = list(best.context_indices) if best else []
        result = SpeculativeResult(
            answer=best.answer if best else "",
            final_contexts=[contexts[i] for i in indices],
            final_context_indices=indices,
            n_contexts=len(contexts),
            drafts=drafts,
            llm_calls=sum(calls.values()),
            llm_calls_by_stage=calls,
            models=models,
            gate_decisions=[
                {
                    "gate": "verification",
                    "scores": [
                        {
                            "draft": i,
                            "context_indices": list(d.context_indices),
                            "score": d.verification_score,
                            "error": d.error,
                        }
                        for i, d in enumerate(drafts)
                    ],
                    "selected": drafts.index(best) if best else None,
                }
            ],
            errors=errors,
            refused_calls=refused_calls,
            answer_refused=best is None and refused_calls > 0,
        )
        self.last_result = result
        record_trace(result.trace)
        return result

    def _create_subsets(self, contexts: List[str]) -> List[List[int]]:
        """Create overlapping context subsets for diverse draft generation."""
        n = len(contexts)
        k = min(self._subset_size, n)

        if n <= k:
            # Not enough contexts for distinct subsets.
            # Generate multiple drafts with the same full context — the LLM's
            # sampling temperature still provides diversity across drafts.
            return [list(range(n))] * self._n_drafts

        # Enough contexts for sliding windows
        n_drafts = min(self._n_drafts, max(2, n - k + 1))
        stride = max(1, (n - k) // max(1, n_drafts - 1))

        subsets = []
        seen = set()
        for i in range(n_drafts):
            start = min(i * stride, n - k)
            key = start  # dedup identical windows
            if key in seen:
                continue
            seen.add(key)
            subsets.append(list(range(start, start + k)))

        return subsets

    async def _generate_draft(
        self,
        query: str,
        contexts: List[str],
        subset_indices: List[int],
        calls: Optional[Dict[str, int]] = None,
    ) -> DraftAnswer:
        """Generate a single draft answer from a context subset."""
        subset_texts = [contexts[i] for i in subset_indices if i < len(contexts)]
        context_block = "\n\n---\n\n".join(
            f"[Context {i + 1}]: {t}" for i, t in enumerate(subset_texts)
        )

        prompt = (
            f"Answer the following question based ONLY on the provided context. "
            f"Be concise and factual.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

        if calls is not None:
            calls["draft"] = calls.get("draft", 0) + 1
        try:
            from lasagna.core.rate_limiter import raise_if_filtered

            with llm_stage("speculative_draft"):
                response = raise_if_filtered(await self._draft_llm.ainvoke(prompt))
        except Exception as e:
            from lasagna.core.rate_limiter import is_content_filter_refusal

            if is_content_filter_refusal(e):
                return DraftAnswer(
                    answer="", context_indices=subset_indices, error=f"refused: {e}", refused=True
                )
            logger.warning(f"Speculative RAG draft generation failed: {e}")
            return DraftAnswer(
                answer="",
                context_indices=subset_indices,
                error=f"{type(e).__name__}: {e}",
            )
        answer = (response.content if hasattr(response, "content") else str(response)).strip()
        if not answer:
            return DraftAnswer(answer="", context_indices=subset_indices, error="empty draft")
        return DraftAnswer(answer=answer, context_indices=subset_indices, confidence=1.0)

    async def _verify_draft(
        self,
        query: str,
        contexts: List[str],
        draft: DraftAnswer,
        calls: Dict[str, int],
    ) -> None:
        """Score ``draft`` against all the contexts; on failure, ``draft.error`` says why."""
        all_context = "\n\n".join(f"[{i + 1}]: {c}" for i, c in enumerate(contexts))
        prompt = (
            f"You are a fact-checking assistant. Given the contexts and a candidate answer, "
            f"rate the answer's faithfulness and relevance on a scale of 0.0 to 1.0.\n\n"
            f"Contexts:\n{all_context}\n\n"
            f"Question: {query}\n"
            f"Candidate Answer: {draft.answer}\n\n"
            f"Respond with ONLY a number between 0.0 and 1.0 representing the quality score."
        )
        calls["verify"] = calls.get("verify", 0) + 1
        try:
            from lasagna.core.rate_limiter import raise_if_filtered

            with llm_stage("speculative_verify"):
                response = raise_if_filtered(await self._verifier_llm.ainvoke(prompt))
        except Exception as e:
            from lasagna.core.rate_limiter import is_content_filter_refusal

            draft.verification_score = 0.0
            if is_content_filter_refusal(e):
                # Refused: the draft is not verified, so it cannot be the answer.
                draft.error = f"verification refused: {e}"
                draft.refused = True
                return
            draft.error = f"verification {type(e).__name__}: {e}"
            return
        reply = response.content if hasattr(response, "content") else str(response)
        draft.verifier_reply = reply
        score = parse_score(reply)
        if score is None:
            draft.verification_score = 0.0
            draft.error = f"verification gave no score in [0, 1]: {reply[:80]!r}"
        else:
            draft.verification_score = score
