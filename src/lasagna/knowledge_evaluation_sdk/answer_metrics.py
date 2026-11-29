"""Exact Match and Token-F1 metrics for RAG answer evaluation.

Standard QA metrics (the official SQuAD v2.0 normalization) that complement
LLM-judged RAGAS metrics. These are free to compute (no API calls).

Example::

    from lasagna.knowledge_evaluation_sdk.answer_metrics import (
        exact_match,
        token_f1,
    )

    em = exact_match("the Eiffel Tower", "Eiffel Tower", aliases=["Tour Eiffel"])
    f1 = token_f1("the Eiffel Tower is in Paris", "Eiffel Tower")
"""

from __future__ import annotations

import functools
import math
import os
import re
import string
from typing import Callable, Dict, List, Optional, Sequence, Tuple


#: Words that name the passages an answer was given (with an optional
#: qualifier): "the provided documents", "any of the passages", "the knowledge base".
_CONTEXT = (
    r"(?:the |these |those |this |all (?:of )?the |any of the |any )?(?:provided |given"
    r" |retrieved |available |supplied )?(?:context|passages?|documents?|texts?|sources?"
    r"|excerpts?|knowledge base|search results)(?: provided| given| above| supplied)?"
)
#: Past participles that say the passages do not hold something.
_NOT_GIVEN = (
    r"(?:provided|specified|stated|mentioned|given|identified|included|indicated|listed"
    r"|named|found|available|described|discussed|addressed|covered|present|contained)"
)
#: A word of the subject of "<subject> is not provided in the context": no verb,
#: conjunction or negation, so a sentence that asserts something before the
#: hedge ("Courbet was born in 1819 and his birthplace is not ...") is not one.
_SUBJECT_WORD = (
    r"(?!(?:is|are|was|were|and|or|but|which|who|that|has|have|had|not|be|been)\b)[\w'\-]+"
)

#: What an abstention opens with. Matched at the start of the answer's first
#: sentence (after a lead-in like "Sorry," or "Based on the context,"), never
#: anywhere in it: searching the whole answer counted "Paris. There is no
#: mention of the year." as a refusal and scored a correct answer 0.
_ABSTENTION_OPENINGS = re.compile(
    "|".join(
        [
            r"(?:i|we) (?:do not|don't|dont|cannot|can ?not|can't|am unable to|are unable to"
            r"|was unable to|were unable to|could not|couldn't) (?:know|answer|determine|find"
            r"|say|tell|provide|locate|identify)",
            r"i(?:'m| am) (?:not sure|unable to|not able to)",
            # "I don't have enough context to determine which delivery message you mean."
            r"(?:i|we) (?:do not|don't|dont|did not|didn't|does not|doesn't) have (?:enough"
            r"|sufficient|adequate|the (?:necessary|required|needed|relevant)|any)"
            r" (?:relevant )?(?:context|information|details?|data|evidence)",
            r"(?:i|we) lack (?:enough |sufficient |the )?(?:relevant )?(?:context|information"
            r"|details?)",
            # "Cannot tell from the given context."
            r"(?:i |we )?(?:cannot|can ?not|can't|am unable to|are unable to|unable to)"
            r" (?:determine|answer|tell|say|identify)",
            r"(?:the |this )?(?:question|answer|information) (?:cannot|can ?not|can't|could not"
            r"|couldn't) be (?:answered|determined|found|provided|identified)",
            r"(?:it is |it's )?(?:not possible|impossible) to (?:answer|determine|say|tell)",
            r"cannot (?:be )?(?:answer|determin)",
            r"unable to (?:answer|determine|find)",
            r"not enough (?:context|information)",
            r"(?:insufficient|not sufficient) (?:context|information)",
            r"no (?:relevant )?(?:information|context|passages?|mention|evidence|answer)",
            r"there(?: is| are| was| were|'s) no (?:relevant |specific |such )?(?:information"
            r"|mention|evidence|context|answer|data|details?)",
            r"(?:the )?(?:provided |given |retrieved |available )?(?:context|passages?"
            r"|documents?|text|sources?|information)(?: provided| given| above| supplied)?"
            r" (?:does|do|did) not",
            r"(?:the )?(?:provided |given |retrieved |available )?(?:context|passages?"
            r"|documents?|text|sources?)(?: provided| given| above| supplied)? (?:doesn't"
            r"|don't|didn't|lacks?|contains? no|provides? no|has no|have no|mentions? no"
            r"|makes? no mention|is silent|are silent)",
            # "The provided information doesn't specify who won." (qualified: a bare
            # "Information doesn't ..." can open a real answer)
            r"(?:the )?(?:provided|given|retrieved|available|supplied) information(?: provided"
            r"| given)? (?:doesn't|don't|didn't|lacks?|contains? no|provides? no|has no"
            r"|mentions? no|makes? no mention|is silent)",
            # "There is not enough information in the context to answer."
            r"there(?:(?: is| are| was| were|'s) (?:not|insufficient)|(?: isn't| aren't"
            r"| wasn't| weren't)) (?:enough |sufficient )?(?:relevant )?(?:information|context"
            r"|details?|evidence|data)",
            # "The answer is not stated in the context."
            r"(?:the |this |that |such )?(?:answer|information|detail|fact)s? (?:is|are|was"
            r"|were) (?:not|never) (?:stated|given|mentioned|provided|specified|found|included"
            r"|contained|present|available|explicitly|directly|clearly)",
            # "None of the passages state the answer."
            r"(?:none|neither) of the (?:provided |given |retrieved |available )?(?:context"
            r"|passages?|documents?|texts?|sources?|excerpts?)(?: provided| given)? (?:states?"
            r"|mentions?|contains?|says?|gives?|provides?|answers?|specif(?:y|ies)|includes?"
            r"|discuss(?:es)?|addresses?)",
            r"neither (?:passage|document|source|text|excerpt) (?:states?|mentions?|contains?"
            r"|says?|gives?|provides?|answers?|specif(?:y|ies))",
            # The structured graph's answer prompt ("If the documents do NOT
            # contain enough information to answer, say so explicitly"), and
            # forms the stored replication answers showed the rule missing.
            # "Gustave Courbet's date of birth is not provided in the context."
            rf"(?:{_SUBJECT_WORD}\s+){{0,7}}{_SUBJECT_WORD} (?:is|are|was|were) not"
            rf" (?:explicitly |clearly |directly |specifically )?{_NOT_GIVEN}"
            rf" (?:in|by|within|anywhere in) {_CONTEXT}\b",
            # "The specific answer is not given in the documents."
            r"(?:the |this |that |such )?(?:specific |exact |precise |requested |relevant"
            r" |required )(?:answer|information|detail|fact)s? (?:is|are|was|were) (?:not|never)",
            # "Not specified in the documents."
            rf"not (?:explicitly |clearly |directly )?{_NOT_GIVEN} (?:in|by|within) {_CONTEXT}\b",
            # "It is unclear from the documents who won."
            rf"(?:it is |it's )?(?:unclear|not clear) (?:from|based on|in|given) {_CONTEXT}\b",
            # "The provided documents are insufficient to answer this question."
            rf"{_CONTEXT} (?:is|are|was|were) (?:insufficient|not sufficient|inadequate)",
            # "The given documents fail to mention the year."
            rf"{_CONTEXT} (?:fails?|failed) to (?:mention|specify|state|say|provide|identify"
            r"|include|answer|address|give|contain)",
            # "The knowledge base does not contain ...", "The search results don't say."
            r"(?:the )?(?:knowledge base|search results)(?: provided| given)? (?:does not|do not"
            r"|did not|doesn't|don't|didn't|lacks?|contains? no|provides? no|has no|have no"
            r"|mentions? no|makes? no mention)",
            # "No document mentions the river."
            r"no (?:document|passage|source|text|excerpt)s? (?:mentions?|states?|says?|contains?"
            r"|provides?|specif(?:y|ies)|gives?|answers?|addresses?|discuss(?:es)?|includes?)",
            # "I don't see any information about the river in the documents."
            r"(?:i|we) (?:do not|don't|dont|did not|didn't|cannot|can ?not|can't) see (?:any )?"
            r"(?:information|mention|details?|reference|evidence|data|answer)",
        ]
    ),
    re.IGNORECASE,
)

#: Courtesy and framing an abstention is often wrapped in, stripped before the
#: opening is matched: "I'm sorry, but", "Based on the provided context,".
_LEAD_IN = re.compile(
    r"^(?:(?:i'm |i am |we're )?(?:sorry|afraid)|unfortunately|regrettably|apologies"
    r"|i apologi[sz]e|however|(?:based on|according to|from|given|in|after reviewing"
    r"|looking at) (?:all (?:of )?)?(?:the |this |these )?(?:provided |given |available "
    r"|retrieved |supplied )?(?:context|passages?|documents?|information|text|sources?"
    r"|knowledge base|search results)(?: provided| given| above)?"
    # An answer label: "Answer:", "**Final answer:**".
    r"|(?:final |short |direct |brief |the )?answer\s*\**\s*(?=:))\s*[,.:;!]?\s*(?:but\s+)?",
    re.IGNORECASE,
)

#: Characters stripped before an opening is matched: markdown, quotes, bullets.
_MARKUP = " \t*_\"'`>-#:•"

#: A line that only labels what follows ("## Answer", "**Answer:**"): it
#: asserts nothing, and the answer is the text after it.
_LABEL_ONLY = re.compile(
    r"^[#*_\s>]*(?:(?:final|short|direct|brief|my) )?(?:answer|response|result|summary"
    r"|conclusion)s?[\s:*_#]*$",
    re.IGNORECASE,
)

#: One citation marker ("[1]", "[2, 3]", "[1-3]"), or a run of them
#: ("[1][2]", "[1], [2] and [3]", "[1]-[5]").
_CITES = (
    r"\[\d+(?:\s*[-\u2013,]\s*\d+)*\]"
    r"(?:\s*(?:,\s*and|,|and|or|&|to|-|\u2013)?\s*\[\d+(?:\s*[-\u2013,]\s*\d+)*\])*"
)
#: Passage numbers after the word for a passage ("Documents [1] and [2]"),
#: dropped so the sentence reads as one about the passages.
_NUMBERED_PASSAGE = re.compile(
    rf"\b(documents?|passages?|sources?|excerpts?|texts?)\s*\(?{_CITES}\)?", re.IGNORECASE
)
#: Any other citation markers, with the space before them ("Paris [1].",
#: "the documents ([1], [2])").
_CITATION_MARK = re.compile(rf"[ \t]*\(?{_CITES}\)?")

#: A contrast after the opening means an answer follows the hedge: "The
#: context does not give the year, but it says Paris."
_CONTRAST = re.compile(r"\b(?:but|however|although|though|yet|nevertheless)\b", re.IGNORECASE)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n")

#: A later sentence that asserts nothing about the question: a question, a
#: request or offer ("Could you clarify ...?", "Please provide the passage."),
#: or a remark about the context itself ("They discuss other topics.", "The
#: passages only cover the 1990s."). "It was released in 1999." asserts.
_NO_ASSERTION = re.compile(
    r"^(?:.*\?\s*$|(?:please|could you|can you|would you|if you|let me know|feel free"
    r"|kindly)\b|(?:they|these|those|the (?:provided |given |retrieved |available )?"
    r"(?:context|passages?|documents?|texts?|sources?|excerpts?))\b"
    # What a numbered passage is about ("Document [1] discusses the 2019
    # season."), not what it states: "Document [2] states ..." asserts.
    r"|(?:documents?|passages?|sources?|excerpts?|texts?) (?:only |also |instead )?"
    r"(?:discuss(?:es)?|covers?|focus(?:es)? on|deals? with|concerns?|relates? to"
    r"|talks? about|(?:is|are) about|refers? to|mentions? only)\b)",
    re.IGNORECASE,
)


def _opens_with_abstention(sentence: str) -> bool:
    """Whether ``sentence`` opens with an abstention (after a lead-in) with no contrast after it."""
    lead = sentence.lstrip(_MARKUP)
    while True:
        stripped = _LEAD_IN.sub("", lead, count=1).lstrip(_MARKUP)
        if stripped == lead:
            break
        lead = stripped
    match = _ABSTENTION_OPENINGS.match(lead)
    return bool(match) and not _CONTRAST.search(lead[match.end() :])


def _asserts_nothing(sentence: str) -> bool:
    """Whether a sentence after an abstention asserts nothing about the question.

    An abstention, a question or request, a remark about the passages (a
    bullet's markup aside), or a label.
    """
    return (
        _opens_with_abstention(sentence)
        or bool(_NO_ASSERTION.match(sentence.lstrip(_MARKUP)))
        or bool(_LABEL_ONLY.match(sentence))
    )


def normalize_answer(text: str) -> str:
    """The official SQuAD v2.0 answer normalization.

    Lowercase, remove punctuation, remove articles, collapse whitespace, in
    that order. Articles used to be removed before punctuation, so
    ``the-end`` normalized to ``end`` where the official script gives
    ``theend``.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def is_abstention(text: str) -> bool:
    """Whether an answer is primarily an abstention (a refusal to answer).

    True for an empty answer, or when the first sentence opens with an
    abstention ("I don't know", "I don't have enough context", "The context
    does not ...", "There is no information ..."), after any lead-in such as
    "Sorry," or "Based on the provided context,", no contrast ("but",
    "however") follows it, and no later sentence asserts something: each is
    itself an abstention, a question, or a request ("Could you clarify?",
    "Please provide the passage."). A correct answer that also hedges
    ("Paris. There is no mention of the year.") is an answer, and so is a
    hedge followed by an answer ("The context does not say. It was 1999.").
    Case-insensitive; curly apostrophes read as straight ones; citation
    markers ("[1]"), markdown, answer labels ("**Answer:**") and heading
    lines are not words of the answer. Openings include the forms the
    structured graph's answer prompt asks for when the documents fall short
    ("The provided documents are insufficient", "X is not provided in the
    documents", "It is unclear from the documents ...").
    """
    if not text or not text.strip():
        return True
    # Curly apostrophes are what most LLMs emit for "don't".
    flat = text.replace("’", "'").replace("‘", "'").strip()
    # Citation markers are not words of the answer ("Documents [1] and [2] do
    # not say." reads "Documents do not say.").
    flat = _CITATION_MARK.sub("", _NUMBERED_PASSAGE.sub(r"\1", flat))
    sentences = [part.strip() for part in _SENTENCE_END.split(flat) if part.strip()]
    # A heading or label line ("## Answer") is not the answer's first sentence.
    while sentences and _LABEL_ONLY.match(sentences[0]):
        sentences.pop(0)
    if not sentences or not _opens_with_abstention(sentences[0]):
        return False
    return all(_asserts_nothing(s) for s in sentences[1:])


def abstention_rate(answers: Sequence[str]) -> Optional[float]:
    """Share of ``answers`` that :func:`is_abstention` counts as abstentions.

    Worth reporting next to exact match and token F1: an abstention scores 0
    on an answerable question and 1 on an unanswerable one, so two generators
    can tie on F1 while abstaining at very different rates. None for no
    answers.
    """
    if not answers:
        return None
    return sum(1 for a in answers if is_abstention(a)) / len(answers)


_CLAIM_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+|^\s*[-*•]\s+", re.MULTILINE)


def claim_count(text: str) -> int:
    """How many statements an answer makes: its sentences, clauses after ``;`` and list items.

    A deterministic proxy for the atomic claims RAGAS faithfulness extracts
    with its judge (which RAGAS does not return), recorded next to
    faithfulness because an answer with fewer claims has fewer chances to be
    unfaithful. Citation markers are ignored; a part counts only if it holds a
    word. An empty answer and an abstention make no claim: 0.
    """
    if not text or not text.strip() or is_abstention(text):
        return 0
    flat = strip_citations(text)
    return sum(1 for part in _CLAIM_SPLIT.split(flat) if part and re.search(r"\w", part))


def exact_match(
    prediction: str,
    ground_truth: str,
    aliases: Optional[Sequence[str]] = None,
) -> float:
    """Exact match with the official SQuAD v2.0 normalization.

    Args:
        prediction: Generated answer.
        ground_truth: Expected answer (canonical).
        aliases: Additional acceptable answer strings.

    Returns:
        1.0 if normalized prediction matches any reference, 0.0 otherwise.

    No-answer policy (an abstention is judged by :func:`is_abstention`):
        - Both empty/abstention → 1.0 (correct abstention)
        - Prediction empty, GT non-empty → 0.0
        - Prediction non-empty, GT empty → 0.0
    """
    pred_empty = is_abstention(prediction)
    gt_empty = not ground_truth or not ground_truth.strip()

    if pred_empty and gt_empty:
        return 1.0
    if pred_empty or gt_empty:
        return 0.0

    norm_pred = normalize_answer(prediction)

    references: List[str] = [ground_truth]
    if aliases:
        references.extend(aliases)

    valid_refs = [ref for ref in references if ref and ref.strip()]
    if not valid_refs:
        return 0.0
    return max(1.0 if normalize_answer(ref) == norm_pred else 0.0 for ref in valid_refs)


def token_f1(
    prediction: str,
    ground_truth: str,
    aliases: Optional[Sequence[str]] = None,
) -> float:
    """Token-level F1 score with the official SQuAD v2.0 normalization.

    Args:
        prediction: Generated answer.
        ground_truth: Expected answer (canonical).
        aliases: Additional acceptable answer strings.

    Returns:
        Maximum F1 score across all references. Range [0.0, 1.0].

    No-answer policy:
        - Both empty → 1.0
        - Either empty (not both) → 0.0
    """
    pred_empty = is_abstention(prediction)
    gt_empty = not ground_truth or not ground_truth.strip()

    if pred_empty and gt_empty:
        return 1.0
    if pred_empty or gt_empty:
        return 0.0

    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0

    references: List[str] = [ground_truth]
    if aliases:
        references.extend(aliases)

    best_f1 = 0.0
    for ref in references:
        if not ref or not ref.strip():
            continue
        ref_tokens = normalize_answer(ref).split()
        if not ref_tokens:
            continue

        common = set(pred_tokens) & set(ref_tokens)
        n_common = sum(min(pred_tokens.count(t), ref_tokens.count(t)) for t in common)

        if n_common == 0:
            continue

        precision = n_common / len(pred_tokens)
        recall = n_common / len(ref_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)

    return best_f1


def _references(ground_truth: str, aliases: Optional[Sequence[str]]) -> List[str]:
    """The canonical answer and its aliases, without the empty ones."""
    return [r for r in [ground_truth, *(aliases or [])] if r and r.strip()]


def _no_answer_policy(prediction: str, ground_truth: str) -> Optional[float]:
    """The SQuAD v2 rule :func:`token_f1` applies, for the metrics beside it.

    1.0 when both sides are empty or abstain, 0.0 when exactly one is, None
    when both carry an answer and the metric itself decides.
    """
    pred_empty = is_abstention(prediction)
    gt_empty = not ground_truth or not ground_truth.strip()
    if pred_empty and gt_empty:
        return 1.0
    if pred_empty or gt_empty:
        return 0.0
    return None


def _rouge_tokens(text: str) -> List[str]:
    """``rouge_score``'s default tokenizer: lowercase, alphanumeric runs, no stemming."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence, one row at a time."""
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(
    prediction: str,
    ground_truth: str,
    aliases: Optional[Sequence[str]] = None,
) -> float:
    """ROUGE-L F1 (Lin, 2004): longest-common-subsequence overlap.

    ``P = LCS / |prediction|``, ``R = LCS / |reference|``, ``F = 2PR / (P + R)``
    over ``rouge_score``'s default tokens (lowercase alphanumeric runs, no
    stemming), so a value matches ``RougeScorer(["rougeL"]).score(ref, pred)``'s
    ``fmeasure``. Token F1 counts shared words in any order; ROUGE-L rewards
    them in the reference's order, which is what separates a long answer that
    says the right thing from one that lists the right words. The maximum over
    the reference and its aliases. No-answer policy as :func:`token_f1`.

    Returns:
        ROUGE-L F1 in [0.0, 1.0].
    """
    policy = _no_answer_policy(prediction, ground_truth)
    if policy is not None:
        return policy
    pred_tokens = _rouge_tokens(prediction)
    best = 0.0
    for ref in _references(ground_truth, aliases):
        ref_tokens = _rouge_tokens(ref)
        lcs = _lcs_length(pred_tokens, ref_tokens)
        if lcs:
            p, r = lcs / len(pred_tokens), lcs / len(ref_tokens)
            best = max(best, 2 * p * r / (p + r))
    return best


def contains_answer(
    prediction: str,
    ground_truth: str,
    aliases: Optional[Sequence[str]] = None,
) -> float:
    """1.0 if a reference answer appears in the prediction, else 0.0.

    The "accuracy" of PopQA (Mallen et al., 2023) and Self-RAG, FlashRAG's
    Sub-EM and ALCE's STR-EM for one required answer: a generator asked for a
    sentence answers "The Eiffel Tower is in Paris.", which exact match scores
    0 against "Paris". Both sides are normalized as in :func:`exact_match` and
    the reference must appear as a whole run of tokens, which is stricter than
    the raw substring test those papers use: "no" is not found in "I do not
    know", and "1" is not found in "1990". No-answer policy as
    :func:`exact_match`.

    Returns:
        1.0 or 0.0.
    """
    policy = _no_answer_policy(prediction, ground_truth)
    if policy is not None:
        return policy
    padded = f" {normalize_answer(prediction)} "
    for ref in _references(ground_truth, aliases):
        norm = normalize_answer(ref)
        if norm and f" {norm} " in padded:
            return 1.0
    return 0.0


# ---------------------------------------------------------------------------
# Semantic answer similarity (no LLM; a small local embedder)
# ---------------------------------------------------------------------------

#: The embedder :func:`answer_similarity` uses unless ``RAG_EVAL_SIMILARITY_MODEL``
#: names another. Small enough for CPU, and a different model gives different
#: numbers, so change it for a whole comparison or not at all.
DEFAULT_SIMILARITY_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

Encoder = Callable[[List[str]], Sequence[Sequence[float]]]


def similarity_model_name() -> str:
    """The embedder answer similarity is computed with."""
    return os.environ.get("RAG_EVAL_SIMILARITY_MODEL") or DEFAULT_SIMILARITY_MODEL


@functools.lru_cache(maxsize=2)
def load_similarity_encoder(model_name: Optional[str] = None) -> Encoder:
    """A ``texts -> vectors`` function backed by a sentence-transformers model.

    On CPU, separate from the pipeline's embedder: the instrument must not be
    the system under test, and must not change with its device.
    """
    from sentence_transformers import SentenceTransformer

    from lasagna.core import model_downloads

    name = model_name or similarity_model_name()
    model_downloads.check(name, kind="answer similarity model")
    with model_downloads.one_weights_copy():
        model = SentenceTransformer(name, device="cpu")

    def encode(texts: List[str]) -> Sequence[Sequence[float]]:
        return model.encode(texts, convert_to_numpy=True).tolist()

    return encode


def _cosine(u: Sequence[float], v: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v))
    norm = math.sqrt(sum(a * a for a in u)) * math.sqrt(sum(b * b for b in v))
    return dot / norm if norm else 0.0


def answer_similarity(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    encode: Encoder,
) -> List[Optional[float]]:
    """Cosine similarity of each answer to its closest reference answer.

    RAGAS's ``answer_similarity`` and the bi-encoder form of SAS (Risch et al.,
    2021): both texts are embedded and compared, so "two Nobel Prizes" and "she
    won the Nobel twice" score high where token F1 scores near zero. Batched,
    one ``encode`` call for the whole run.

    Args:
        predictions: Generated answers.
        references: For each answer, its acceptable references (canonical
            answer and aliases).
        encode: ``texts -> vectors``, e.g. :func:`load_similarity_encoder`.

    Returns:
        One value per answer: the maximum cosine over its references, in
        [-1, 1] (in practice [0, 1]); 0.0 for an empty answer, which shares
        nothing with any reference; None when there is no reference to
        compare with (an unanswerable question), never 0.0.
    """
    refs = [[r for r in rs if r and r.strip()] for rs in references]
    texts: List[str] = []
    for pred, rs in zip(predictions, refs):
        if rs and pred and pred.strip():
            texts.append(pred)
            texts.extend(rs)
    vectors = iter(encode(texts) if texts else [])
    out: List[Optional[float]] = []
    for pred, rs in zip(predictions, refs):
        if not rs:
            out.append(None)
        elif not (pred and pred.strip()):
            out.append(0.0)
        else:
            p = next(vectors)
            out.append(max(_cosine(p, next(vectors)) for _ in rs))
    return out


# ---------------------------------------------------------------------------
# Citation quality (ALCE)
# ---------------------------------------------------------------------------

#: ``[1]``, ``[2][3]`` or ``[2, 3]``: 1-based passage numbers, as ALCE prompts.
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_LEADING_CITATIONS = re.compile(r"^(?:\s*\[\d+(?:\s*,\s*\d+)*\])+")

#: ``premise, hypothesis -> entailed``; None when the judge could not decide.
Entails = Callable[[str, str], Optional[bool]]


def has_citations(text: str) -> bool:
    """Whether an answer cites passages with ``[n]`` markers."""
    return bool(text) and bool(_CITATION.search(text))


def strip_citations(text: str) -> str:
    """The answer without its ``[n]`` markers: "Paris [1]." -> "Paris.".

    What answer correctness is scored on, as ALCE does: the markers are not
    part of the answer, and left in, "Paris [1]" fails exact match against
    "Paris" and every citing generator loses token F1 to its own "1" tokens.
    Text without markers is returned unchanged.
    """
    if not has_citations(text):
        return text
    return re.sub(r"\s+([.,;:!?])", r"\1", " ".join(_CITATION.sub(" ", text).split()))


def _cited_statements(text: str) -> List[Tuple[str, List[int]]]:
    """Split an answer into sentences, each with the passage numbers it cites.

    Markers that open a sentence ("Paris. [1] It is ...") belong to the
    sentence before them, which is where the claim they support was made.
    """
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]
    statements: List[Tuple[str, List[int]]] = []
    for sentence in sentences:
        lead = _LEADING_CITATIONS.match(sentence)
        if lead and statements:
            prior, ids = statements[-1]
            statements[-1] = (prior, ids + _citation_ids(lead.group(0)))
            sentence = sentence[lead.end() :].strip()
        if not sentence:
            continue
        claim = strip_citations(sentence)
        if claim:
            statements.append((claim, _citation_ids(sentence)))
    return [(claim, list(dict.fromkeys(ids))) for claim, ids in statements]


def _citation_ids(text: str) -> List[int]:
    return [int(n) for group in _CITATION.findall(text) for n in group.split(",")]


def citation_precision_recall(
    answer: str,
    passages: Sequence[str],
    entails: Entails,
) -> Optional[Dict[str, float]]:
    """ALCE citation recall and precision (Gao et al., 2023).

    The answer is split into sentences; each cites passages ``[n]`` (1-based
    into ``passages``, the contexts the generator was shown).

    * **Citation recall**: the share of sentences whose cited passages,
      concatenated, entail the sentence. A sentence with no citation, or citing
      a passage number that was never shown, scores 0.
    * **Citation precision**: the share of citations that are not irrelevant.
      A citation on a single-citation sentence counts if it entails the
      sentence. On a multi-citation sentence that its citations jointly
      entail, a citation is irrelevant when it does not entail the sentence
      alone and the others still do without it; on one they do not jointly
      entail, none counts.

    ``entails(premise, hypothesis)`` is the NLI judge (ALCE uses TRUE; the
    harness uses the judge LLM).

    Returns:
        ``{"citation_recall": r, "citation_precision": p}``, or None when the
        answer cites nothing (the metric does not apply, which is not 0.0) or
        the judge could not decide one of the entailments.
    """
    if not has_citations(answer):
        return None
    statements = _cited_statements(answer)
    if not statements:
        return None

    def joined(ids: Sequence[int]) -> str:
        return "\n\n".join(passages[i - 1] for i in ids)

    supported = 0
    credited = 0
    n_citations = 0
    for claim, ids in statements:
        n_citations += len(ids)
        if not ids or any(i < 1 or i > len(passages) for i in ids):
            continue
        joint = entails(joined(ids), claim)
        if joint is None:
            return None
        if not joint:
            continue
        supported += 1
        if len(ids) == 1:
            credited += 1
            continue
        for i in ids:
            alone = entails(passages[i - 1], claim)
            if alone is None:
                return None
            if alone:
                credited += 1
                continue
            rest = entails(joined([j for j in ids if j != i]), claim)
            if rest is None:
                return None
            if not rest:
                credited += 1
    if not n_citations:
        return None
    return {
        "citation_recall": supported / len(statements),
        "citation_precision": credited / n_citations,
    }
