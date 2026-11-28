"""Text helpers.

    chunks.py   split_into_chunks: a message -> sentence-size pieces for search

Embedder and TokenCounter (the interfaces) live in relate_memory.providers
and are re-exported here for the modules that use them.
"""

from relate_memory.providers.embeddings import Embedder
from relate_memory.providers.tokens import TokenCounter

from .chunks import split_into_chunks

__all__ = ["Embedder", "TokenCounter", "split_into_chunks"]
