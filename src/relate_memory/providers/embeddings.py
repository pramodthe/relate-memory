"""Embedders: turn text into vectors (lists of numbers) that capture meaning.

Texts with similar meaning get similar vectors. That is what lets "how much
money can I spend" find "My budget is about 3000 dollars".

Two ready-made embedders, or bring your own (anything with `name`,
`dimensions`, `embed` and `embed_many`):

    OpenAIEmbedder()                       any OpenAI-compatible embeddings API (default)
    LocalEmbedder()                        a local model, no API (pip install "relate-memory[local]")

A memory file is tied to the embedder that made its vectors: vectors from
two models can't be compared, so MemoryClient refuses to open a file with a
different embedder (see `name`).

Questions and stored texts: some models embed a question differently from
the texts it should find (EmbeddingGemma: "task: search result | query:
..."). Such an embedder sets `separate_queries = True` and has
`embed_query(text)`; memory uses it for what it searches with (a question,
a task to find similar past tasks). Others embed everything the same way.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    """What memory needs from an embedder.

    Attributes:
        name: Identifies the model, e.g. "local:sentence-transformers/all-MiniLM-L6-v2";
            stored in the memory file, so a file is never mixed with another model.
        dimensions: How many numbers each vector has, e.g. 384.

    Optional: `separate_queries = True` with an `embed_query(text)` method,
    for a model that embeds questions differently from stored texts.
    """

    name: str

    @property
    def dimensions(self) -> int: ...

    def embed(self, text: str) -> list[float]: ...

    def embed_many(self, texts: list[str]) -> list[list[float]]: ...


def embed_query(embedder: Embedder, text: str) -> list[float]:
    """Return the vector of a question or search text.

    Uses the embedder's own question mode when it has one (`separate_queries`
    and `embed_query`, e.g. EmbeddingGemma's "query" prompt), else embeds it
    like any text.

    Args:
        embedder: Any embedder.
        text: What to search with, e.g. "Which hotel did my sister recommend?".

    Returns:
        The vector, scaled to length 1.
    """
    if getattr(embedder, "separate_queries", False):
        return embedder.embed_query(text)  # type: ignore[attr-defined]
    return embedder.embed(text)


class CachingEmbedder:
    """An embedder that remembers recent vectors, so the same text is embedded once.

    One chat turn embeds the same text several times: the question for past
    tasks, for search and for its trace, and a one-sentence message again as
    its own chunk. With an embeddings API each call is a network request, so
    MemoryClient wraps every embedder in this cache. The vectors are the same
    as without it; only repeated calls are saved. Safe to share between threads.

    Attributes:
        inner: The embedder that makes the vectors.
        name: The inner embedder's name (the cache doesn't change the model).
    """

    def __init__(self, inner: Embedder, max_entries: int = 512) -> None:
        """Wrap an embedder.

        Args:
            inner: The embedder that makes the vectors, e.g. OpenAIEmbedder().
            max_entries: How many texts to remember, e.g. 512; the least
                recently used are forgotten first.
        """
        self.inner = inner
        self.name = inner.name
        self.separate_queries = bool(getattr(inner, "separate_queries", False))
        self._max = max_entries
        self._cache: OrderedDict[str | tuple[str, str], list[float]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def dimensions(self) -> int:
        """Return the inner embedder's vector size."""
        return self.inner.dimensions

    def embed(self, text: str) -> list[float]:
        """Return the vector of one text."""
        return self.embed_many([text])[0]

    def embed_query(self, text: str) -> list[float]:
        """Return the vector of a question (the inner embedder's question mode, if it has one)."""
        if not self.separate_queries:
            return self.embed(text)
        key = ("query", text)  # questions are cached apart from the same text stored
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        vector = embed_query(self.inner, text)
        with self._lock:
            self._cache[key] = vector
            while len(self._cache) > self._max:
                self._cache.popitem(last=False)
        return vector

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Return the vectors of `texts`, asking the inner embedder only for new ones.

        Args:
            texts: The texts, e.g. ["I live in Tokyo.", "Where do I live?"].

        Returns:
            One vector per text, in the same order. Empty if `texts` is empty.
        """
        if not texts:
            return []
        found: dict[str, list[float]] = {}
        with self._lock:
            for text in texts:
                if text in self._cache:
                    self._cache.move_to_end(text)
                    found[text] = self._cache[text]
        missing = [t for t in dict.fromkeys(texts) if t not in found]
        if missing:  # one request for all texts not seen recently
            vectors = self.inner.embed_many(missing)
            found.update(zip(missing, vectors, strict=True))
            with self._lock:
                for text, vector in zip(missing, vectors, strict=True):
                    self._cache[text] = vector
                    self._cache.move_to_end(text)
                while len(self._cache) > self._max:
                    self._cache.popitem(last=False)
        return [found[t] for t in texts]


class OpenAIEmbedder:
    """Embeddings from any OpenAI-compatible API (OpenAI, Azure, Nebius, Ollama...).

    Uses the `openai` package; like it, reads OPENAI_API_KEY and
    OPENAI_BASE_URL from the environment when `api_key` / `base_url` are not
    given. The vector size is asked from the API once (one short request)
    unless `dimensions` is given.

    Attributes:
        name: "openai:<model>".
        model: The embedding model, e.g. "text-embedding-3-small".
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
        dimensions: int | None = None,
    ) -> None:
        """Set up the client (no request is made yet).

        Args:
            model: The embedding model, e.g. "text-embedding-3-small".
            api_key: The key; None uses OPENAI_API_KEY.
            base_url: The API address, e.g. "https://api.openai.com/v1"; None
                uses OPENAI_BASE_URL or OpenAI.
            dimensions: The vector size if known, e.g. 1536; None asks the API.
        """
        from openai import OpenAI

        self.model = model
        self.name = f"openai:{model}"
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        """Return the vector size (asked from the API on first use if not given)."""
        if self._dimensions is None:
            self._dimensions = len(self.embed("dimension check"))
        return self._dimensions

    def embed(self, text: str) -> list[float]:
        """Return the vector of one text, scaled to length 1."""
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Return the vectors of several texts in one request, in the same order. Empty in, empty out."""
        if not texts:
            return []
        response = self._client.embeddings.create(model=self.model, input=texts)
        vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
        return [_unit(v) for v in vectors]


class LocalEmbedder:
    """A sentence-transformers model running on this machine: no API, no cost.

    Needs the `local` extra (`pip install "relate-memory[local]"`, which
    installs PyTorch). Downloads the model once (all-MiniLM-L6-v2: about
    90 MB), then loads it from the cache.

    Attributes:
        name: "local:<model>".
        model_name: e.g. "sentence-transformers/all-MiniLM-L6-v2".
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        """Load the model.

        Args:
            model_name: A sentence-transformers model, e.g.
                "sentence-transformers/all-MiniLM-L6-v2" (384 numbers).

        Raises:
            ImportError: If the `local` extra is not installed.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                'LocalEmbedder needs the "local" extra: pip install "relate-memory[local]"'
            ) from error
        self.model_name = model_name
        self.name = f"local:{model_name}"
        self._model = SentenceTransformer(model_name)
        # Models trained with prompts (EmbeddingGemma: "query" and "document")
        # get them; others (all-MiniLM-L6-v2) have none and work as before.
        prompts = getattr(self._model, "prompts", None) or {}
        self._query_prompt = "query" if "query" in prompts else None
        self._document_prompt = "document" if "document" in prompts else None
        self.separate_queries = self._query_prompt is not None

    @property
    def dimensions(self) -> int:
        """Return the model's vector size, e.g. 384."""
        # Newer sentence-transformers renamed the method; support both.
        size = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        return int(size())

    def embed(self, text: str) -> list[float]:
        """Return the vector of one text, scaled to length 1."""
        # normalize_embeddings=True scales every vector to length 1,
        # which is what cosine similarity expects.
        return self.embed_many([text])[0]

    def embed_query(self, text: str) -> list[float]:
        """Return the vector of a question (with the model's "query" prompt, if it has one)."""
        return self._model.encode(text, prompt_name=self._query_prompt, normalize_embeddings=True).tolist()

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Return the vectors of several texts in one batch (much faster than one by one)."""
        if not texts:
            return []
        return self._model.encode(texts, prompt_name=self._document_prompt, normalize_embeddings=True).tolist()


def _unit(vector: list[float]) -> list[float]:
    # Scale to length 1, like the local model does; cosine scores don't change.
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]
