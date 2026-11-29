"""Words of a text, in any language, for name matching and search.

    words("Café Ørsted, Zürich")       -> ["café", "ørsted", "zürich"]
    has_word("I use C++ daily", "c++") -> True

A word is a run of letters, digits and combining marks (the vowel signs of
Hindi, the accents of decomposed Latin letters), so names in any script keep
their words. Lowercased with str.lower(), like the full-text index (and
Kotlin's lowercase()). Text without spaces between words (Japanese,
Chinese) comes out as one word per run.
"""

from __future__ import annotations

import unicodedata

# The words the full-text index's English analyzer ignores; dropping them
# first keeps the search to words that can match.
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then "
    "there these they this to was will with".split()
)


def _is_word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LNM"  # letter, number, mark


def words(text: str) -> list[str]:
    """Split a text into lowercase words, in order (repeats kept).

    Args:
        text: Any text, e.g. "The Hotel-Granvia!".

    Returns:
        Its words, e.g. ["the", "hotel", "granvia"]. Empty if it has none.
    """
    out: list[str] = []
    current: list[str] = []
    for ch in text.lower():
        if _is_word_char(ch):
            current.append(ch)
        elif current:
            out.append("".join(current))
            current = []
    if current:
        out.append("".join(current))
    return out


def has_word(text: str, phrase: str) -> bool:
    """Is `phrase` in `text`, not as part of a longer word?

    "anna" is in "ask anna." but not in "annabelle"; a phrase that starts or
    ends with a symbol ("c++", "c#") needs no word break on that side. Both
    are compared as given: lowercase them first to ignore case.

    Args:
        text: Where to look, e.g. "you could try c++ or rust".
        phrase: What to find, e.g. "c++".

    Returns:
        True if it occurs as whole words. False for an empty phrase.
    """
    if not phrase:
        return False
    start = text.find(phrase)
    while start >= 0:
        end = start + len(phrase)
        before = start == 0 or not _is_word_char(text[start - 1]) or not _is_word_char(phrase[0])
        after = end == len(text) or not _is_word_char(text[end]) or not _is_word_char(phrase[-1])
        if before and after:
            return True
        start = text.find(phrase, start + 1)
    return False
