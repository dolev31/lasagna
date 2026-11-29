"""Post-generation quality gates — hallucination and answer quality checks.

Inspired by Self-RAG (ISSUP / ISUSE grading).  Both nodes are opt-in and
gated by config flags (``enable_hallucination_check`` / ``enable_answer_quality_check``).
When disabled, the graph builder simply skips wiring them.

Each node calls the LLM with a structured grading prompt and returns a
classification label consumed by the ``route_after_quality_check`` edge
function.

Both gates fail closed. A grading call that fails, or a reply in none of the
gate's labels, used to count as the passing label ("supported",
"addresses_question"), so an outage or a chatty model waved every answer
through and the arm measured no gate at all. Now it raises under strict
stages (an evaluation), and otherwise counts as the failing label
("not_supported", "does_not_address"), with the reason in the decision record.
A call the provider's content filter refused is data, under strict stages
too: it counts as the failing label, and its decision record says
``refused``.

The hallucination check reads the same context the answer was written from:
the numbered passages and, when the generate node's prompt carried them, its
document-awareness lines (``document_awareness_context`` in the state).

Owned state fields (write):
    ``hallucination_check``, ``answer_quality``, ``quality_check_attempts``,
    ``quality_gate_decisions``, ``timing_spans``
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage
from loguru import logger

from lasagna.agentic.document_awareness import snippet_section
from lasagna.agentic.graph_state import RAGGraphState
from lasagna.agentic.trace import DOCUMENT_SNIPPETS_KEY, note_document_snippets
from lasagna.utils.model_utils import message_text
from ..prompts import resolve_prompt


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_HALLUCINATION_PROMPT = """\
You are a hallucination auditor.  Given a set of source documents and a
generated answer, determine whether every claim in the answer is directly
supported by the source documents.

## Source Documents
{context}

## Generated Answer
{generation}

## Instructions
Classify the answer as ONE of the following (return ONLY the label):

- **supported** — Every factual claim is directly supported by the sources.
- **partially_supported** — Most claims are supported, but some minor details
  are not explicitly found in the sources.
- **not_supported** — The answer contains significant claims that cannot be
  traced to the sources.

Classification:"""


_ANSWER_QUALITY_PROMPT = """\
You are an answer quality evaluator.  Given the user's original question
and the generated answer, determine whether the answer adequately addresses
the question.

## Original Question
{question}

## Generated Answer
{generation}

## Instructions
Classify the answer as ONE of the following (return ONLY the label):

- **addresses_question** — The answer directly and fully addresses the
  question with relevant, specific information.
- **partially_addresses** — The answer touches on the topic but misses key
  aspects or is too vague.
- **does_not_address** — The answer fails to address the question or is
  entirely off-topic.

Classification:"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VALID_HALLUCINATION_LABELS = {"supported", "partially_supported", "not_supported"}
_VALID_QUALITY_LABELS = {"addresses_question", "partially_addresses", "does_not_address"}


def _parse_label(raw: str, valid_labels: set, default: Optional[str]) -> Optional[str]:
    """Extract a classification label from the LLM response; ``default`` if none.

    Labels are checked longest-first to avoid substring false positives
    (e.g. ``"not_supported"`` should not match ``"supported"``).
    """
    cleaned = raw.strip().lower().replace("**", "").strip()
    # Sort by length descending so longer labels match before shorter substrings
    for label in sorted(valid_labels, key=len, reverse=True):
        if label in cleaned:
            return label
    return default


async def _grade(gate: str, llm: Any, prompt: str, valid_labels: set, failing_label: str) -> tuple:
    """One gate call: ``(label, error, refused)``, failing closed when it cannot grade.

    ``error`` is empty when the reply named a label. Otherwise it says why,
    and the label is ``failing_label``; under strict stages it raises instead,
    except for a content-filter refusal (``refused``), which is data: a
    deterministic property of the model and the answer, recorded and failed
    closed under strict stages too.
    """
    from lasagna.agentic.trace import call_llm
    from lasagna.core.rate_limiter import ContentFilterRefusal
    from lasagna.core.strict import strict_stages

    refused = False
    try:
        response = await call_llm(llm, [HumanMessage(content=prompt)])
        reply = message_text(response)
        label = _parse_label(reply, valid_labels, None)
        error = "" if label else f"no label in {reply[:80]!r}"
    except ContentFilterRefusal as exc:
        label, error, refused = None, f"ContentFilterRefusal: {exc}", True
    except Exception as exc:
        label, error = None, f"{type(exc).__name__}: {exc}"
    if error:
        if strict_stages() and not refused:
            raise RuntimeError(f"The {gate} gate could not grade the answer: {error}")
        logger.warning(f"[{gate}] could not grade ({error}): counting it as '{failing_label}'")
        label = failing_label
    return label, error, refused


def _decisions(
    state: RAGGraphState, gate: str, label: str, error: str, refused: bool = False
) -> List[Dict[str, Any]]:
    decisions = list(state.get("quality_gate_decisions") or [])
    decision = {"gate": gate, "label": label, "error": error}
    if refused:
        decision["refused"] = True
    decisions.append(decision)
    return decisions


def _no_llm(gate: str) -> None:
    from lasagna.core.strict import strict_stages

    if strict_stages():
        raise RuntimeError(f"The {gate} gate is enabled but has no LLM to grade with")


def _format_chunks_as_context(chunks: list) -> str:
    """Render chunks as numbered text for grading prompts."""
    sections = []
    for idx, chunk in enumerate(chunks, 1):
        content = getattr(chunk, "content", str(chunk))
        sections.append(f"[{idx}]\n{content}")
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------


async def check_hallucination_node(state: RAGGraphState) -> Dict[str, Any]:
    """Grade whether the generation is grounded in the source documents (ISSUP).

    Parameters
    ----------
    state:
        Current ``RAGGraphState``.

    Returns
    -------
    dict
        Updated fields: ``hallucination_check``, ``quality_check_attempts``,
        ``timing_spans``.
    """
    llm = state.get("llm")
    generation = state.get("generation", "")
    chunks = (
        state.get("graded_chunks")
        or state.get("refined_chunks")
        or state.get("retrieved_chunks")
        or []
    )
    quality_check_attempts: int = state.get("quality_check_attempts", 0)

    if not llm or not generation or not chunks:
        if not llm:
            _no_llm("hallucination")
        logger.warning("[HallucinationCheck] Missing LLM, generation, or chunks: skipping")
        return {
            "hallucination_check": "supported",
            "quality_check_attempts": quality_check_attempts,
        }

    context_text = _format_chunks_as_context(chunks)
    # Graded against what the answer was written from: the generate node's
    # document-awareness lines, when its prompt carried any.
    snippets = state.get(DOCUMENT_SNIPPETS_KEY) or []
    if snippets:
        context_text += "\n\n" + snippet_section(snippets)
    prompt = resolve_prompt(
        "check_hallucination", _HALLUCINATION_PROMPT, state.get("session_config")
    ).format(context=context_text, generation=generation)
    note_document_snippets(len(snippets))

    start = time.time()
    label, error, refused = await _grade(
        "hallucination", llm, prompt, _VALID_HALLUCINATION_LABELS, "not_supported"
    )

    elapsed_ms = (time.time() - start) * 1000

    logger.info(
        "[HallucinationCheck] Result: {label} ({ms:.1f} ms)",
        label=label,
        ms=elapsed_ms,
    )

    timing_spans: Dict[str, float] = dict(state.get("timing_spans", {}))
    timing_spans["quality_check_ms"] = timing_spans.get("quality_check_ms", 0) + elapsed_ms

    return {
        "hallucination_check": label,
        "quality_check_attempts": quality_check_attempts + 1,
        "quality_gate_decisions": _decisions(state, "hallucination", label, error, refused),
        "timing_spans": timing_spans,
    }


async def check_answer_quality_node(state: RAGGraphState) -> Dict[str, Any]:
    """Grade whether the generation adequately answers the question (ISUSE).

    Parameters
    ----------
    state:
        Current ``RAGGraphState``.

    Returns
    -------
    dict
        Updated fields: ``answer_quality``, ``quality_check_attempts``,
        ``timing_spans``.
    """
    llm = state.get("llm")
    generation = state.get("generation", "")
    question = state.get("original_question", "")
    quality_check_attempts: int = state.get("quality_check_attempts", 0)

    if not llm or not generation:
        if not llm:
            _no_llm("answer quality")
        logger.warning("[AnswerQualityCheck] Missing LLM or generation: skipping")
        return {
            "answer_quality": "addresses_question",
            "quality_check_attempts": quality_check_attempts,
        }

    prompt = resolve_prompt(
        "check_answer_quality", _ANSWER_QUALITY_PROMPT, state.get("session_config")
    ).format(question=question, generation=generation)

    start = time.time()
    label, error, refused = await _grade(
        "answer quality", llm, prompt, _VALID_QUALITY_LABELS, "does_not_address"
    )

    elapsed_ms = (time.time() - start) * 1000

    logger.info(
        "[AnswerQualityCheck] Result: {label} ({ms:.1f} ms)",
        label=label,
        ms=elapsed_ms,
    )

    timing_spans: Dict[str, float] = dict(state.get("timing_spans", {}))
    timing_spans["quality_check_ms"] = timing_spans.get("quality_check_ms", 0) + elapsed_ms

    return {
        "answer_quality": label,
        "quality_check_attempts": quality_check_attempts + 1,
        "quality_gate_decisions": _decisions(state, "answer_quality", label, error, refused),
        "timing_spans": timing_spans,
    }
