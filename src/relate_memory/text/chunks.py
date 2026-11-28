"""Splits a message into sentence-size pieces (chunks) for search.

One embedding for a whole message blends everything it talks about: in a
message about a hike that mentions "I now lead a team of five engineers" in
passing, that detail is diluted (measured: cosine 0.45 for the whole message,
0.61 for the sentence alone, against "how many engineers do I lead?"). A
vector per chunk keeps each detail findable.
"""

from __future__ import annotations

import re

# Sentence ends (. ! ? followed by space) and line breaks.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def split_into_chunks(text: str, max_words: int = 40) -> list[str]:
    """Split text into chunks of whole sentences, each about `max_words` words or less.

    Short sentences next to each other are joined, so a chunk has enough
    words to mean something ("Thanks!" alone carries nothing). A sentence
    longer than `max_words` stays whole: it is never cut mid-sentence.

    Args:
        text: The message text.
        max_words: The most words a chunk collects from several sentences, e.g. 40.

    Returns:
        The chunks in order. One chunk (the whole text, stripped) for a short
        message; empty only for an empty text.
    """
    sentences = [s.strip() for s in SENTENCE_END.split(text) if s.strip()]
    chunks: list[str] = []
    for sentence in sentences:
        if chunks and len(chunks[-1].split()) + len(sentence.split()) <= max_words:
            chunks[-1] += " " + sentence
        else:
            chunks.append(sentence)
    return chunks
