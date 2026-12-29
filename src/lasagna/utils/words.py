"""Split text into words, whatever alphabet it is written in."""

from __future__ import annotations

import re
import unicodedata
from typing import List

_WORD = re.compile(r"[^\W_]\S*")


def _in_place_of(char: str) -> str:
    """What `words` puts in place of ``char``: itself, a space, or nothing."""
    if char.isalpha() or char.isdecimal():
        return char
    if "\ufe00" <= char <= "\ufe0f":  # picks the drawing of an emoji
        return ""
    category = unicodedata.category(char)
    if category in ("Mn", "Mc"):  # an accent, or a vowel sign of Hindi or Thai
        return char
    if category == "Cf" and char != "\u200b":  # joiners, soft hyphen, text direction
        return ""
    return " "


def words(text: str) -> List[str]:
    """The runs of letters and digits in ``text``, with their marks, for matching.

    Two spellings a reader takes for the same word give the same word: capitals
    and small letters (Straße, STRASSE), "ö" typed as "o" and a combining mark,
    the "ﬁ" ligature of a PDF. Turkish has İ/i and I/ı where other languages have
    one pair, and a text does not say which language it is in, so all four are
    read as "i". A footnote number (Smith¹) is not part of the word before it.

    Text without spaces between words (Chinese, Japanese, Thai) is not
    segmented: a run between two punctuation marks is one word.
    """
    kept = text.translate({ord(char): _in_place_of(char) for char in set(text)})
    folded = unicodedata.normalize("NFKC", kept).casefold()
    folded = unicodedata.normalize("NFC", folded).replace("i\u0307", "i").replace("\u0131", "i")
    return _WORD.findall(folded)
