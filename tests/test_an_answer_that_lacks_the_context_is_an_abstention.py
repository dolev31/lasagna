"""An answer that says it lacks the context or information to answer is an abstention.

It matters beyond faithfulness: on an unanswerable question an abstention is
the correct answer, so a missed one is scored wrong. The rule stays
conservative: the abstention must open the first sentence (after a lead-in),
no contrast may follow it, and no later sentence may assert something.
"""

import pytest

from lasagna.knowledge_evaluation_sdk.answer_metrics import is_abstention
from lasagna.knowledge_evaluation_sdk.recording import is_abstention_answer

POSITIVES = [
    "I don’t have enough context to determine which delivery message you mean.",  # squad_v2_validation_0048
    "I don't have enough information to answer.",
    "I do not have sufficient context to answer this question.",
    "i DON'T HAVE ENOUGH INFORMATION.",
    "There is not enough context to determine the answer.",
    "There is insufficient information to answer.",
    "The provided information doesn’t specify who won.",
    "The passages do not mention when the treaty was signed.",
    "Cannot determine from the given context.",
    "I can’t tell based on the provided context.",
    "It is not possible to determine from the context.",
    "Based on the provided context, I don't have enough information to answer. Could you share the passage?",
]

#: Later sentences that assert nothing about the question keep an abstention one.
LATER = [
    "The answer cannot be determined from the passages. They discuss other topics.",
    "I don't have enough context. Please provide the passage.",
]

NEGATIVES = [
    "Kevin Spacey. The context does not say which film came first.",
    "Paris. I don't have enough context to confirm the year.",
    "The context of the 1999 film is suburban America.",
    "The context does not say the year, but the film is American Beauty.",
    "I don't have enough context to be certain. It was released in 1999.",
    "Information about the band is in the first passage: Fall Out Boy.",
    "Insufficient funding ended the project in 1972.",
    "Unable to finish the race, Senna retired on lap 12.",
]


@pytest.mark.parametrize("answer", POSITIVES)
def test_an_answer_that_lacks_the_context_is_an_abstention(answer):
    assert is_abstention(answer) and is_abstention_answer(answer)


@pytest.mark.parametrize("answer", NEGATIVES)
def test_an_answer_that_asserts_something_is_not(answer):
    assert not is_abstention(answer) and not is_abstention_answer(answer)


@pytest.mark.parametrize("answer", LATER)
def test_a_later_sentence_about_the_context_or_a_request_keeps_it_an_abstention(answer):
    assert is_abstention(answer)
