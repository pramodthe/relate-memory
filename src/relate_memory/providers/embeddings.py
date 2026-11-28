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
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    """What memory needs from an embedder.

    Attributes:
        name: Identifies the model, e.g. "local:sentence-transformers/all-MiniLM-L6-v2";
            stored in the memory file, so a file is never mixed with another model.
        dimensions: How many numbers each vector has, e.g. 384.
    """

    name: str

    @property
    def dimensions(self) -> int: ...

    def embed(self, text: str) -> list[float]: ...

    def embed_many(self, texts: list[str]) -> list[list[float]]: ...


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
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Return the vectors of several texts in one batch (much faster than one by one)."""
        if not texts:
            return []
        return self._model.encode(texts, normalize_embeddings=True).tolist()


def _unit(vector: list[float]) -> list[float]:
    # Scale to length 1, like the local model does; cosine scores don't change.
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]
