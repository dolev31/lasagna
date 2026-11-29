"""Abstentions the judge controls found the rule missing, and answers it must not take for one.

Four of twenty constructed abstentions passed as answers: a refusal that
opens with "There is not enough information", "The answer is not stated",
"The context provided doesn't" or "None of the passages". Each is now one,
with its close variants. An answer that gives an answer and then hedges is
still an answer.
"""

from __future__ import annotations

import pytest

from lasagna.knowledge_evaluation_sdk.answer_metrics import is_abstention
from lasagna.knowledge_evaluation_sdk.recording import is_abstention_answer


@pytest.mark.parametrize(
    "text",
    [
        # The four the controls found.
        "There is not enough information in the context to answer.",
        "The answer is not stated in the context.",
        "The context provided doesn't contain this information.",
        "None of the passages state the answer.",
        # Close variants.
        "There isn't enough information here.",
        "There is insufficient information in the passages to answer this question.",
        "There's not enough context to determine the year.",
        "The answer is not explicitly mentioned in the passages.",
        "This information is not provided in the context.",
        "The information is not given in the documents.",
        "The passages provided do not mention his birthplace.",
        "The context given doesn't say.",
        "The documents provided lack this detail.",
        "None of the provided documents mention the river.",
        "Neither passage states when it was built.",
        "Neither of the documents gives the answer.",
        "Based on the context, the answer is not stated.",
        "Unfortunately, none of the passages answer the question.",
        "The context is silent on this point.",
    ],
)
def test_a_refusal_is_an_abstention(text):
    assert is_abstention(text)
    assert is_abstention_answer(text)


@pytest.mark.parametrize(
    "text",
    [
        # An answer, then a hedge.
        "Paris. The answer is not stated directly, but the passages imply it.",
        "1889. None of the passages state the month.",
        "Lisbon. There is not enough information to give the exact date.",
        # A hedge with an answer after a contrast.
        "The answer is not stated explicitly, but it is the Seine.",
        "None of the passages state it outright, but Ulm is named as his birthplace.",
        "There is not enough information for the year, however the city is Paris.",
        # Answers that merely contain the words.
        "The Seine flows through Paris; there is not enough water in summer for barges.",
        "None of the bridges survived the war.",
        "The answer is the Danube.",
    ],
)
def test_an_answer_that_hedges_is_not_an_abstention(text):
    assert not is_abstention(text)
