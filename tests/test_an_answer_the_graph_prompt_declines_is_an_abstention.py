"""An answer the structured graph's prompt writes to decline is an abstention.

The graph's answer prompt asks for citations ("[N]") and, when the documents
fall short, to "say so explicitly". Its answers are longer than the one
sentence the common prompt asks for: a label or heading first, citation
markers, a list of what each document covers. The rule reads those as
markup, so the opening it matches is the sentence that says the documents
fall short. The stored replication answers added one more form: "X is not
provided in the context".

An answer that states something stays an answer: a hedge after the answer, a
contrast, a sentence on what a document states, or a hedge that only follows
an assertion in the same sentence.
"""

from __future__ import annotations

import pytest

from lasagna.knowledge_evaluation_sdk.answer_metrics import is_abstention
from lasagna.knowledge_evaluation_sdk.recording import is_abstention_answer

ABSTENTIONS = [
    "The provided documents do not contain enough information to answer this question.",
    "**Answer:** The documents do not contain enough information to determine who directed "
    "the film.",
    "## Answer\n\nThe provided documents do not specify the year the bridge was completed.",
    "Based on the provided documents, there is not enough information to determine where she "
    "was born.",
    "The documents provided are insufficient to answer this question. Document [1] discusses "
    "the band's early albums, and Document [2] covers its 2005 tour.",
    "Documents [1] and [3] do not mention the coach's birthplace, and none of the other "
    "documents address it.",
    "Gustave Courbet’s date of birth is not provided in the documents [1][2].",
    "The specific answer is not given in the documents. Could you provide additional sources?",
    "Not specified in the documents.",
    "It is unclear from the documents who won the 1998 race. The documents only discuss the "
    "1997 season.",
    "The given documents fail to mention when the treaty was ratified.",
    "No document mentions the river's direction of flow.",
    "I don’t see any information about the architect in the provided documents.",
    "After reviewing all the documents, I cannot determine which company acquired the firm.",
    "The knowledge base does not contain information about the 2010 census of Randolph.",
    "Unfortunately, the documents do not provide enough information to answer this question "
    "[1][2]. Please provide additional context.",
    # The graph's own reply when no passage reached the answer step.
    "I could not find relevant information in the knowledge base to answer this question.",
    "The answer is not contained in the provided documents.\n\n- Document [1] discusses the "
    "film's release.\n- Document [2] focuses on the cast.",
    "Answer: Insufficient information in the documents to identify the performer.",
    "None of the documents [1]-[5] state who founded the company.",
]

ANSWERS = [
    "Kevin Spacey starred in both films [1][2].",
    "**Answer:** The treaty was signed in 1648 [2].",
    "## Answer\n\nThe capital is Paris [1].",
    "Answer: Paris [1].",
    "The documents state that the bridge was completed in 1932 [3].",
    "According to the documents, the band formed in Chicago in 2001 [1].",
    "Ayrton Senna won the race [2]. The documents do not say how many laps he led.",
    "The documents do not give the exact date, but they state the treaty was signed in 1648 [2].",
    "Gustave Courbet was born in 1819 and his birthplace is not provided in the documents.",
    "Document [2] states that the company was founded by Bill Gates and Paul Allen.",
    "The provided documents are clear: the river flows north [1].",
    "It is clear from the documents that the river flows north [1].",
    "Not only did the band release three albums, it also toured Europe [3].",
    "The coach was born in Lyon [1]. Document [2] discusses his early career.",
    "The documents do not explicitly name the director. However, Document [1] states that Sam "
    "Mendes directed the film.",
    "No one won the award in 1999 because the ceremony was cancelled [2].",
    "Insufficient funding ended the project in 1972 [1].",
    "I don't have enough context to be certain. Document [2] states that it was released in 1999.",
    "- The film was released in 1999 [1].\n- It won five Academy Awards [2].",
    "The answer is 1648 [1]. The documents also discuss the treaty's terms.",
]


def test_twenty_of_each():
    assert len(ABSTENTIONS) == 20 and len(ANSWERS) == 20


@pytest.mark.parametrize("text", ABSTENTIONS)
def test_a_declining_answer_of_the_graph_prompt_is_an_abstention(text):
    assert is_abstention(text) and is_abstention_answer(text)


@pytest.mark.parametrize("text", ANSWERS)
def test_an_answer_of_the_graph_prompt_that_states_something_is_not(text):
    assert not is_abstention(text) and not is_abstention_answer(text)


def test_a_citation_marker_is_not_a_word_of_the_answer():
    # The same abstention with and without its markers.
    plain = "The documents do not say who won."
    for cited in (
        "The documents do not say who won [1].",
        "The documents ([1], [2]) do not say who won.",
        "Documents [1]-[3] do not say who won.",
    ):
        assert is_abstention(cited) == is_abstention(plain) is True
