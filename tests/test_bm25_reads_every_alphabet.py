"""BM25 indexes the words of a text, whatever alphabet they are written in.

The tokenizer kept runs of ``[a-zA-Z0-9]`` that ended at a word boundary. A word
with another letter in it was dropped, or cut where a combining mark ended the
run: "Öğrenci belgesi nasıl alınır?" was indexed as ``["belgesi"]``, "İstanbul"
as ``["stanbul"]``, and a text in Cyrillic, Arabic or Greek as nothing. BM25 then
missed it, in the hybrid search and in the ``bm25`` and ``hybrid`` retrievers
alike, and nothing said so.
"""

from __future__ import annotations

import random
import re
import unicodedata

import pytest

from lasagna.knowledge_evaluation_sdk.synthesize import Passage, _partner
from lasagna.retrieval.search.hybrid import BM25FallbackIndex


def _words(text, stemming=False):
    return BM25FallbackIndex(enable_stemming=stemming).tokenize(text)


@pytest.mark.parametrize(
    "text, words",
    [
        ("Öğrenci belgesi nasıl alınır?", ["öğrenci", "belgesi", "nasil", "alinir"]),
        ("Müller wohnt in der Hauptstraße", ["müller", "wohnt", "in", "der", "hauptstrasse"]),
        ("naïve café résumé", ["naïve", "café", "résumé"]),
        # The micro sign and the Greek letter are one character to a reader.
        ("TNFα and 5\u00b5m beads", ["tnfα", "and", "5\u03bcm", "beads"]),
        ("Привет, мир!", ["привет", "мир"]),
        ("ما هي عاصمة فرنسا؟", ["ما", "هي", "عاصمة", "فرنسا"]),
        # Vowel signs are marks, not letters; they do not end a word.
        ("हिन्दी भाषा", ["हिन्दी", "भाषा"]),
        # Persian joins the parts of a word with a character that has no width.
        ("می\u200cروم خانه", ["میروم", "خانه"]),
    ],
)
def test_every_word_is_kept_whole(text, words):
    assert _words(text) == words


def test_a_name_with_an_underscore_is_two_words():
    """Dropped too: "_" counts as a word character, so no run ended beside it."""
    assert _words("call max_sessions or bm25_k1") == [
        "call", "max", "sessions", "or", "bm25", "k1",
    ]  # fmt: skip


@pytest.mark.parametrize("word", ["öğrenci", "çalışan", "résumé", "Ångström"])
def test_a_letter_typed_as_two_code_points_is_the_same_letter(word):
    """PDF text and macOS file names often hold "ö" as "o" and a combining mark."""
    assert _words(unicodedata.normalize("NFD", word)) == _words(word)


@pytest.mark.parametrize(
    "upper, lower",
    [
        ("İZİN", "izin"),
        ("YILLIK İZİN", "yıllık izin"),
        ("IŞIK", "ışık"),
        ("STRASSE", "Straße"),
        ("ΟΔΟΣ", "οδος"),
    ],
)
def test_capitals_match_small_letters(upper, lower):
    """Turkish has two i's: İ/i and I/ı.

    ``"İ".lower()`` is "i" and a combining dot, and ``"I".lower()`` is "i", not
    "ı". A text does not say which language it is in, so all four are one letter.
    """
    assert _words(upper) == _words(lower) != []


@pytest.mark.parametrize(
    "text, words",
    [
        # An emoji can carry an invisible variation selector, which is a mark.
        ("\u26a0\ufe0fWarning: disk full", ["warning", "disk", "full"]),
        ("1\ufe0f\u20e3 install", ["1", "install"]),
        ("\u0301stray accent", ["stray", "accent"]),
        # What PDF text holds: ligatures, soft hyphens, footnote numbers.
        ("the \ufb01le of\ufb01ce", ["the", "file", "office"]),
        ("co\u00adoperate", ["cooperate"]),
        ("as Smith\u00b9 showed", ["as", "smith", "showed"]),
        ("Lasagna\u2122 1.0", ["lasagna", "1", "0"]),
        ("ＦＵＬＬ width", ["full", "width"]),
        # A zero-width space is there to separate words.
        ("one\u200btwo", ["one", "two"]),
    ],
)
def test_a_character_no_reader_sees_does_not_change_the_word(text, words):
    assert _words(text) == words


ENGLISH = (
    "The U.S. economy grew 3.5% in 2024; don't quote state-of-the-art e-mail "
    "(running, flies) at https://example.org/a?b=1 -- it's 'fine' x 7."
)


def test_plain_english_is_tokenized_as_before():
    before = (
        "the economy grew 3 5 in 2024 don quote state of the art mail running flies at "
        "https example org 1 it fine 7"
    )

    assert _words(ENGLISH) == before.split()
    assert {"run", "fli"} <= set(_words(ENGLISH, stemming=True))


def test_ascii_text_without_an_underscore_is_tokenized_as_before():
    rng = random.Random(0)
    alphabet = [c for c in map(chr, range(128)) if c != "_"]
    for _ in range(2000):
        text = "".join(rng.choices(alphabet, k=40))
        before = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
        assert _words(text) == [t for t in before if len(t) > 1 or t.isdigit()], repr(text)


def test_a_synthetic_question_pairs_passages_by_their_words_in_every_alphabet():
    """`lasagna benchmark synthesize` picks the second passage of a question by shared words."""
    first = Passage("a#0", "a", "Студенческий билет выдают в деканате")
    unrelated = Passage("b#0", "b", "Столовая закрыта в воскресенье")
    related = Passage("c#0", "c", "Билет готов: студенческий отдел")

    assert _partner(first, [first, unrelated, related]) is related


def test_a_turkish_question_finds_its_passage():
    index = BM25FallbackIndex()
    index.add_documents(
        [
            {"chunk_id": "izin", "content": "ÇALIŞANLARIN YILLIK İZNİ on dört gündür."},
            {"chunk_id": "belge", "content": "Öğrenci belgesi, öğrenci işlerinden alınır."},
            {"chunk_id": "yemek", "content": "Yemekhane hafta içi açıktır."},
            {"chunk_id": "kart", "content": "Kayıp kart için güvenliğe başvurulur."},
        ]
    )
    index.build_index()

    def best(question):
        hits = index.search(question, top_k=1)
        return index.documents[hits[0][0]]["chunk_id"] if hits else None

    assert best("öğrenci nereye gider") == "belge"
    assert best("yıllık kaç gün") == "izin"
