"""Text helpers.

    chunks.py   split_into_chunks: a message -> sentence-size pieces for search
    words.py    words, has_word: words in any language, for names and search

Embedder and TokenCounter (the interfaces) live in relate_memory.providers
and are re-exported here for the modules that use them.
"""

from relate_memory.providers.embeddings import Embedder
from relate_memory.providers.tokens import TokenCounter

from .chunks import split_into_chunks
from .words import STOPWORDS, has_word, words

__all__ = ["Embedder", "TokenCounter", "split_into_chunks", "words", "has_word", "STOPWORDS"]
