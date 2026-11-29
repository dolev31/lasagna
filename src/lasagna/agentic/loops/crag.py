"""Corrective RAG (Yan et al. 2024), with corrective retrieval from the same corpus.

Yan, Gu, Zhu, Ling. "Corrective Retrieval Augmented Generation".
arXiv:2401.15884.
"""

from __future__ import annotations

import asyncio
import re
from typing import List, Optional, Tuple

from loguru import logger

from lasagna.core.rate_limiter import ContentFilterRefusal

from lasagna.agentic.agentic_rag import (
    CRAG_GRADING_CONCURRENCY,
    CRAG_GRADING_PROMPT,
    AgenticRAGResult,
    RetrievedChunkData,
)
from lasagna.agentic.loops._base import LoopPipeline, LoopRun, message_text, passage_block

#: The evaluator's three labels, and CRAG's three actions, which take their names.
GRADES = ("correct", "ambiguous", "incorrect")

#: The paper rewrites the query for a web search. Here the corrective search is
#: the pipeline's own, over the same corpus, so the rewrite asks for a query
#: that collection can answer.
REWRITE_PROMPT = """The passages retrieved for the question below did not answer it. \
Rewrite the question as one search query for the same document collection: name the \
entities and the fact asked for, and leave out everything else.

Question: {question}

Search query:"""

GENERATE_PROMPT = """Answer the question using only the passages below. \
If they do not contain the answer, say that they do not.

{passages}

Question: {question}
Answer:"""

_GRADE = re.compile(r"\b(correct|ambiguous|incorrect)\b")


def parse_grade(text: str) -> Optional[str]:
    """The evaluator's label: the first of correct, ambiguous or incorrect it says; None if none."""
    match = _GRADE.search(text.strip().lower())
    return match.group(1) if match else None


def decide_action(grades: List[str]) -> str:
    """CRAG's action from the per-passage grades (Yan et al. 2024, section 4.2).

    The paper thresholds each document's evaluator score: Correct when at
    least one document is above the upper threshold, Incorrect when every one
    is below the lower threshold, Ambiguous otherwise. The prompted evaluator
    gives a label per passage, so the label stands for the score's side of the
    thresholds. No passages at all is Incorrect: there is nothing to use.
    """
    if any(g == "correct" for g in grades):
        return "correct"
    if all(g == "incorrect" for g in grades):
        return "incorrect"
    return "ambiguous"


def _rewritten(text: str) -> str:
    line = next((ln.strip() for ln in text.strip().splitlines() if ln.strip()), "")
    line = re.sub(r"^(search query|query)\s*:\s*", "", line, flags=re.I)
    return line.strip().strip("\"'").strip()


class CRAGPipeline(LoopPipeline):
    """CRAG: grade the retrieved passages, then use them, correct them, or mix both.

    Yan et al. 2024, "Corrective Retrieval Augmented Generation"
    (arXiv:2401.15884).

    1. Retrieve ``top_k`` passages for the question with the pipeline's search.
    2. The retrieval evaluator (a prompted LLM, one call per passage) grades
       each passage ``correct``, ``ambiguous`` or ``incorrect``.
    3. The action follows the paper's rule (:func:`decide_action`):

       * **Correct**: the retrieved passages are used as they are.
       * **Incorrect**: they are discarded. The question is rewritten (one
         call) and searched again in the same corpus; the new passages, less
         any already graded incorrect, are used.
       * **Ambiguous**: both. The passages not graded incorrect, then the
         corrective search's new ones, up to ``top_k``.

    4. One call writes the answer from the passages kept.

    Differences from the paper: the evaluator is a prompted LLM rather than a
    fine-tuned T5; the corrective search is the pipeline's own over the same
    corpus rather than a web search; and the knowledge refinement step
    (decompose-then-recompose into strips) is not applied, so a Correct
    action uses the passages whole.

    LLM calls per question: one per passage graded, plus one rewrite for
    Ambiguous and Incorrect, plus one generation. A grade the evaluator gives
    in no label, or a grading call that fails, raises under strict stages;
    otherwise it counts as ``ambiguous`` (never as ``correct``) and is
    recorded in the trace's ``evaluator_errors``.

    Selected by ``enable_crag: true`` with ``use_agentic_rag: false`` (see
    ``AgenticRAG``); ``agentic_models["crag"]`` pins its model.
    """

    method = "crag"

    async def _loop(self, run: LoopRun) -> AgenticRAGResult:
        from lasagna.core.strict import strict_stages

        question = run.input.question
        k = max(1, int(run.input.top_k or 5))

        retrieved = run.search(question, k)
        run.trace["retrieved"] = [c.chunk_id for c in retrieved]
        grades, errors = await self._grade_all(run, question, retrieved)
        if errors and strict_stages():
            raise RuntimeError(f"crag's retrieval evaluator could not grade: {errors[0]}")
        action = decide_action(grades)
        run.trace.update(crag_action=action, crag_grades=list(grades), evaluator_errors=errors)
        run.gate_decisions.append(
            {
                "gate": "retrieval_evaluator",
                "grades": [{"chunk_id": c.chunk_id, "grade": g} for c, g in zip(retrieved, grades)],
                "action": action,
            }
        )
        logger.info(f"[crag] grades={grades} -> action={action}")

        if action == "correct":
            context = list(retrieved)
        else:
            rejected = {c.chunk_id for c, g in zip(retrieved, grades) if g == "incorrect"}
            kept = (
                []
                if action == "incorrect"
                else [c for c in retrieved if c.chunk_id not in rejected]
            )
            query = await self._rewrite(run, question)
            found = run.search(query, k)
            seen = rejected | {c.chunk_id for c in kept}
            added = []
            for c in found:
                if c.chunk_id not in seen:
                    seen.add(c.chunk_id)
                    added.append(c)
            context = (kept + added)[:k]
            run.gate_decisions.append(
                {
                    "gate": "corrective_retrieval",
                    "query": query,
                    "added": [c.chunk_id for c in added],
                }
            )

        try:
            answer = await run.complete(
                GENERATE_PROMPT.format(passages=passage_block(context), question=question),
                stage="generate",
            )
        except ContentFilterRefusal:
            answer = ""  # refused by the content filter: no answer of its own
            run.trace["answer_refused"] = True
        return run.result(
            answer, context, stop_reason=f"crag_{action}", steps=len(run.hops), max_steps=2
        )

    async def _grade_all(
        self, run: LoopRun, question: str, passages: List[RetrievedChunkData]
    ) -> Tuple[List[str], List[str]]:
        """One evaluator call per passage, at most ``RAG_CRAG_GRADING_CONCURRENCY`` at once,
        and never more than the evaluator model's calls-in-flight cap."""
        from lasagna.core.rate_limiter import clamp_to_inflight

        bound = asyncio.Semaphore(clamp_to_inflight(CRAG_GRADING_CONCURRENCY, run.llm))

        async def grade(passage: RetrievedChunkData) -> Tuple[str, Optional[str]]:
            prompt = CRAG_GRADING_PROMPT.format(query=question, document_text=passage.content)
            async with bound:
                try:
                    reply = message_text(await run.ask(prompt, stage="evaluate"))
                except ContentFilterRefusal:
                    # Refused by the content filter: the passage does not pass.
                    return "incorrect", None
                except Exception as exc:
                    return "ambiguous", f"{passage.chunk_id}: {type(exc).__name__}: {exc}"
            label = parse_grade(reply)
            if label is None:
                return "ambiguous", f"{passage.chunk_id}: no label in {reply[:80]!r}"
            return label, None

        results = await asyncio.gather(*(grade(p) for p in passages))
        return [g for g, _ in results], [e for _, e in results if e]

    async def _rewrite(self, run: LoopRun, question: str) -> str:
        from lasagna.core.strict import strict_stages

        try:
            query = _rewritten(
                message_text(
                    await run.ask(REWRITE_PROMPT.format(question=question), stage="rewrite")
                )
            )
        except ContentFilterRefusal:
            return question  # rewrite refused by the content filter: search the question
        if not query:
            if strict_stages():
                raise RuntimeError("crag's query rewrite came back empty")
            logger.warning("[crag] the query rewrite came back empty; searching the question again")
            run.trace.setdefault("evaluator_errors", []).append("rewrite: empty")
            query = question
        return query
