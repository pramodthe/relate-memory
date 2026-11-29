"""Settings, as plain objects: nothing is read from the environment unless asked.

    MemoryConfig   the memory file and memory options       (used by MemoryClient)
    LLMSettings    an OpenAI-compatible LLM server           (used by OpenAICompatibleLLM)

Build them in code, or with `from_env()`, which reads environment variables
(for example from a .env file the application loaded):

    RELATE_DATABASE   the memory file, default "memory.rl" in the working folder
    VALUE_FACTS       "true" to store times, dates, amounts and counts as facts (experimental)
    OPENAI_BASE_URL, OPENAI_API_KEY, LLM_MODEL, LLM_TEMPERATURE   the LLM
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MemoryConfig:
    """Where memory is stored, and memory options.

    The embedder and token counter are objects, passed to MemoryClient (or
    Memory) directly; see relate_memory.providers.

    Attributes:
        database_path: The Relate file holding the memory graph, e.g.
            "memory.rl" (created on first use). Relative paths are relative to
            the working folder; ":memory:" is a throwaway in-memory database.
        value_facts: Also store times, dates, amounts and counts as facts
            ("meeting SCHEDULED_AT 2024-03-22 16:30"). Experimental, off by
            default: on our tests it did not beat memory without it.
        search_min_score: How similar a message must be to come back from
            search, 0 to 1 ((1 + cosine) / 2), e.g. 0.6. Each embedding model
            uses the scale differently: 0.6 was measured for
            all-MiniLM-L6-v2 (every answer kept, most unrelated questions
            finding nothing); measure again for another model.
    """

    database_path: str = "memory.rl"
    value_facts: bool = False
    search_min_score: float = 0.6

    def __post_init__(self) -> None:
        # One rule for every path: "~" is the home folder, relative paths are
        # made absolute now (from the working folder), ":memory:" stays as is.
        if self.database_path != ":memory:":
            object.__setattr__(self, "database_path", str(Path(self.database_path).expanduser().resolve()))

    @classmethod
    def from_env(cls, database_path: str | Path | None = None) -> MemoryConfig:
        """Read the settings from environment variables.

        Args:
            database_path: Use this file instead of RELATE_DATABASE, e.g. a
                separate file for tests.

        Returns:
            The settings. Nothing is required: the file defaults to
            memory.rl in the working folder, value facts to off.
        """
        return cls(
            database_path=str(database_path or os.getenv("RELATE_DATABASE") or "memory.rl"),
            value_facts=os.getenv("VALUE_FACTS", "false").lower() == "true",
            search_min_score=float(os.getenv("SEARCH_MIN_SCORE") or 0.6),
        )


# The name used before MemoryConfig; kept so older code keeps working.
Settings = MemoryConfig


@dataclass(frozen=True)
class LLMSettings:
    """An OpenAI-compatible LLM server.

    Attributes:
        base_url: The API address, e.g. "https://api.openai.com/v1" or
            "http://localhost:11434/v1"; None uses OPENAI_BASE_URL or OpenAI.
        api_key: The key; None uses OPENAI_API_KEY.
        model: The model name, e.g. "gpt-4o-mini".
        temperature: The default randomness, 0 to 2, e.g. 0.3.
    """

    base_url: str | None
    api_key: str | None
    model: str
    temperature: float = 0.3

    @classmethod
    def from_env(cls) -> LLMSettings:
        """Read OPENAI_BASE_URL, OPENAI_API_KEY, LLM_MODEL and LLM_TEMPERATURE.

        Raises:
            RuntimeError: If OPENAI_API_KEY or LLM_MODEL is not set.
        """
        api_key = os.getenv("OPENAI_API_KEY")
        model = os.getenv("LLM_MODEL")
        if not api_key or not model:
            raise RuntimeError("Set OPENAI_API_KEY and LLM_MODEL (e.g. in a .env file). See .env.example.")
        return cls(
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=api_key,
            model=model,
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.3")),
        )
