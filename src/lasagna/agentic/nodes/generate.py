"""Generate Node — structured LLM answer generation with citation tracking.

This node replaces the ReAct agent's free-form ``AIMessage`` with a
deterministic generation step.  It formats graded (or refined) chunks as
numbered context, calls the LLM with a grounded-generation prompt, extracts
``[N]`` citation references from the response, and records timing.

A reply the provider's content filter refused is data: the generation is
empty and the run's trace says ``answer_refused``, under strict stages too.
Any other failure raises under strict stages (an evaluation); serving keeps
answering with a fixed message.

With document awareness on (``document_awareness_enabled``), the context the
prompt is filled with ends with document-level context: after the numbered
passages, one line per distinct source document with its opening text
(:func:`~lasagna.agentic.document_awareness.passage_snippets`). The prompt's
own text is unchanged. The lines are kept in the state for the hallucination
check, which grades against the same context, and in the trace, which an
evaluation's judge reads them from.

Owned state fields (write):
    ``generation``, ``agent_summary``, ``generation_citations``,
    ``timing_spans``, ``document_awareness_context`` (document awareness on)
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage
from loguru import logger

from lasagna.agentic.document_awareness import passage_snippets, snippet_section
from lasagna.agentic.graph_state import RAGGraphState
from lasagna.agentic.trace import (
    DOCUMENT_SNIPPETS_KEY,
    call_llm,
    note_answer,
    note_document_snippets,
)
from lasagna.core.rate_limiter import ContentFilterRefusal
from lasagna.utils.model_utils import message_text
from ..prompts import resolve_prompt


# ---------------------------------------------------------------------------
# Generation prompt
# ---------------------------------------------------------------------------

_GENERATION_PROMPT = """\
You are a knowledge-retrieval assistant.  Answer the user's question using
ONLY the numbered documents provided below.  Follow these rules strictly:

1. Base your answer ONLY on the provided documents — do NOT use outside knowledge.
2. Cite sources using [N] notation matching the document numbers (e.g. [1], [2]).
3. Place each citation immediately after the sentence or phrase it supports.
4. Include specific facts, numbers, and direct quotes where available.
5. If the documents do NOT contain enough information to answer, say so explicitly
   and do NOT invent citations.

## User Question
{question}

## Documents
{context}

## Answer (with [N] citations):"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_chunks_as_context(chunks: List[Any]) -> str:
    """Format a list of ``RetrievedChunkData`` objects as numbered context.

    Each chunk is rendered as::

        [N]
        <content>

    separated by blank lines.
    """
    sections: List[str] = []
    for idx, chunk in enumerate(chunks, 1):
        content = getattr(chunk, "content", str(chunk))
        sections.append(f"[{idx}]\n{content}")
    return "\n\n".join(sections)


def _extract_citation_refs(text: str) -> List[str]:
    """Extract unique ``[N]`` citation references from *text*."""
    return list(dict.fromkeys(re.findall(r"\[(\d+)\]", text)))


# ---------------------------------------------------------------------------
# Node function
# ---------------------------------------------------------------------------


async def generate_node(state: RAGGraphState) -> Dict[str, Any]:
    """Generate a grounded answer from retrieved chunks.

    Reads ``graded_chunks`` (preferred) or ``refined_chunks`` as the evidence
    pool, formats them for the LLM, invokes generation, and extracts citation
    references.

    Parameters
    ----------
    state:
        Current ``RAGGraphState``.

    Returns
    -------
    dict
        Updated fields: ``generation``, ``agent_summary``,
        ``generation_citations``, ``timing_spans``.
    """
    llm = state.get("llm")
    question = state.get("original_question", "")
    config = state.get("session_config")
    # Written only with document awareness on, so a run with it off returns
    # what it always did; reset on every answer, so the lines are this one's.
    aware = bool(getattr(config, "document_awareness_enabled", False))

    # Prefer graded chunks (post-CRAG), fall back to refined, then retrieved.
    chunks = (
        state.get("graded_chunks")
        or state.get("refined_chunks")
        or state.get("retrieved_chunks")
        or []
    )

    if not chunks:
        logger.warning("[Generate] No chunks available for generation")
        note_answer(False)
        update: Dict[str, Any] = {
            "generation": "I could not find relevant information in the knowledge base to answer this question.",
            "agent_summary": "",
            "generation_citations": [],
        }
        if aware:
            update[DOCUMENT_SNIPPETS_KEY] = []
        return update

    context_text = _format_chunks_as_context(chunks)
    # Document-level context, after the numbered passages (nothing when off).
    snippets = passage_snippets(chunks, state.get("session_id", ""), config)
    if snippets:
        context_text += "\n\n" + snippet_section(snippets)
    prompt = resolve_prompt("generate", _GENERATION_PROMPT, config).format(
        question=question, context=context_text
    )
    note_document_snippets(len(snippets))

    gen_start = time.time()
    refused = False
    try:
        response = await call_llm(llm, [HumanMessage(content=prompt)])
        generation_text: str = message_text(response).strip()
    except ContentFilterRefusal as exc:
        # Refused by the provider's content filter: no answer of its own.
        logger.info(f"[Generate] The answer was refused by the content filter: {exc}")
        generation_text, refused = "", True
    except Exception as exc:
        from lasagna.core.strict import strict_stages

        if strict_stages():
            raise RuntimeError(f"The generate node could not write the answer: {exc}") from exc
        logger.exception("[Generate] LLM invocation failed")
        generation_text = "Generation failed due to an internal error."
    note_answer(refused)

    gen_ms = (time.time() - gen_start) * 1000

    citation_refs = _extract_citation_refs(generation_text)

    logger.info(
        "[Generate] Generated answer with {n_cites} citation(s) in {ms:.1f} ms",
        n_cites=len(citation_refs),
        ms=gen_ms,
    )

    # Merge timing into existing spans.
    timing_spans: Dict[str, float] = dict(state.get("timing_spans", {}))
    timing_spans["generation_ms"] = gen_ms

    update = {
        "generation": generation_text,
        "agent_summary": generation_text,
        "generation_citations": citation_refs,
        "timing_spans": timing_spans,
    }
    if aware:
        update[DOCUMENT_SNIPPETS_KEY] = snippets
    return update
