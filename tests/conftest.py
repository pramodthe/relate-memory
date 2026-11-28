"""Test helpers: a scripted LLM, a word-hash embedder, and in-memory Relate.

No API key, no model download, no files: every test runs offline in seconds.
"""

from __future__ import annotations

import json
import math
import re
import zlib
from typing import Any

import pytest

from relate_memory import Memory

EMPTY = {"entities": [], "relations": [], "ended": [], "preferences": []}


class ScriptedLLM:
    """Answers extraction prompts with fixed JSON, chosen by a phrase in the message.

    Attributes:
        rules: (phrase, reply) pairs; the first phrase found in the message wins.
        calls: Every message it was asked about, with the temperature used.
    """

    def __init__(self, rules: list[tuple[str, dict[str, Any]]] | None = None) -> None:
        self.rules = rules or []
        self.calls: list[tuple[str, float | None]] = []

    def chat(self, messages: list[dict[str, Any]], temperature: float | None = None) -> str:
        text = messages[-1]["content"]
        self.calls.append((text, temperature))
        for phrase, reply in self.rules:
            if phrase in text:
                return json.dumps({**EMPTY, **reply})
        return json.dumps(EMPTY)

    def complete(self, messages, tools=None, temperature=None):  # noqa: D102 (not used by extraction)
        raise NotImplementedError("ScriptedLLM only answers extraction prompts")


class HashEmbedder:
    """A tiny deterministic embedder: texts that share words get similar vectors."""

    name = "test:hash-64"
    dimensions = 64

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.dimensions] += 1.0
        length = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / length for x in vector] if any(vector) else [1.0 / math.sqrt(self.dimensions)] * self.dimensions

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


def fact(source: str, type_: str, target: str, evidence: str) -> dict[str, Any]:
    """Return one relation as the extraction LLM writes it."""
    return {"source": source, "type": type_, "target": target, "confidence": 0.9, "evidence": evidence}


def entity(name: str, type_: str, aliases: list[str] | None = None) -> dict[str, Any]:
    """Return one entity as the extraction LLM writes it."""
    return {"name": name, "type": type_, "aliases": aliases or []}


# Replies for the messages the tests use.
SISTER = ("My sister Anna recommended Hotel Granvia", {
    "entities": [entity("user", "PERSON"), entity("Anna", "PERSON", ["sister"]), entity("Hotel Granvia", "LOCATION")],
    "relations": [fact("Anna", "SIBLING_OF", "user", "My sister Anna"),
                  fact("Anna", "RECOMMENDED", "Hotel Granvia", "recommended Hotel Granvia")],
})
TOKYO_USA = ("I live in Tokyo, which is in the USA", {
    "entities": [entity("user", "PERSON"), entity("Tokyo", "LOCATION"), entity("USA", "LOCATION")],
    "relations": [fact("user", "RESIDES_AT", "Tokyo", "I live in Tokyo"),
                  fact("Tokyo", "LOCATED_IN", "USA", "Tokyo, which is in the USA")],
})
TOKYO_JAPAN = ("Correction: Tokyo is not in the USA", {
    # As a real LLM answered: only the NEW entity is listed; Tokyo is already known.
    "entities": [entity("Japan", "LOCATION")],
    "relations": [fact("Tokyo", "LOCATED_IN", "Japan", "it's in Japan")],
    "ended": [{"source": "Tokyo", "type": "LOCATED_IN", "target": "USA", "correction": True,
               "evidence": "Tokyo is not in the USA"}],
})
PEANUTS = ("allergic to peanuts", {
    "preferences": [{"category": "diet_health", "preference": "allergic to peanuts", "context": None,
                     "replaces": None, "confidence": 0.95, "evidence": "I'm allergic to peanuts"}],
})
INVENTED = ("I like trains", {
    "entities": [entity("user", "PERSON"), entity("Paris", "LOCATION")],
    "relations": [fact("user", "VISITED", "Paris", "I went to Paris last year")],  # quote not in the message
    "preferences": [{"category": "transport", "preference": "likes trains", "evidence": "I like trains"}],
})


@pytest.fixture
def llm() -> ScriptedLLM:
    """A scripted LLM that knows the messages above."""
    return ScriptedLLM([SISTER, TOKYO_USA, TOKYO_JAPAN, PEANUTS, INVENTED])


@pytest.fixture
def memory(llm: ScriptedLLM):
    """A throwaway in-memory Memory with the scripted LLM and the hash embedder."""
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        yield m
