"""relate-memory: long-term memory for AI agents, as a graph in one local Relate file.

    from relate_memory import Memory

    with Memory("memory.rl") as memory:
        memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice")
        print(memory.search("which hotel did my sister recommend?", user_id="alice"))

What it keeps, per user: the conversations (messages, in order), the people,
places and things in them with facts that change over time (a change or
correction ends the old fact, history stays, every fact traced to the words
that said it), preferences with their history, and how earlier questions
were answered (reasoning memory).

Main pieces:
    Memory                    the one object most programs need (memory_api.py)
    MemoryConfig              the memory file and options
    OpenAICompatibleLLM       the LLM that extracts facts (any OpenAI-compatible API)
    OpenAIEmbedder, LocalEmbedder, ApproxTokenCounter, HFTokenCounter   pluggable parts
    MemoryClient, MemoryWriter, Agent, MemoryTools   lower-level building blocks
"""

from relate_memory.agent import TOOL_SPECS, Agent, MemoryTools, ToolCall, Turn, record_turn
from relate_memory.config import LLMSettings, MemoryConfig
from relate_memory.ingestion import MemoryUpdate, MemoryWriter
from relate_memory.memory import (
    DuplicatePair, EntityMatch, EntitySearchResult, Message, MemoryClient, Preference, Relation, SearchResult,
    new_session_id,
)
from relate_memory.memory.analytics import Community, GraphAnalysis, RankedEntity, SimilarPair
from relate_memory.memory_api import AddResult, Memory, SearchResults
from relate_memory.ontology import Ontology, load_ontology
from relate_memory.providers import (
    ApproxTokenCounter, CachingEmbedder, ChatModel, Embedder, HFTokenCounter, LLMError, LocalEmbedder,
    OpenAICompatibleLLM, OpenAIEmbedder, TokenCounter,
)

__version__ = "0.2.0"

__all__ = [
    "Memory", "AddResult", "SearchResults", "MemoryConfig", "LLMSettings",
    "OpenAICompatibleLLM", "ChatModel", "LLMError",
    "Embedder", "OpenAIEmbedder", "LocalEmbedder", "CachingEmbedder", "TokenCounter", "ApproxTokenCounter", "HFTokenCounter",
    "MemoryClient", "MemoryWriter", "MemoryUpdate", "Agent", "Turn", "MemoryTools", "ToolCall", "TOOL_SPECS",
    "record_turn", "Message", "SearchResult", "EntitySearchResult", "Relation", "Preference",
    "Ontology", "load_ontology", "new_session_id", "GraphAnalysis", "RankedEntity", "Community", "SimilarPair",
    "DuplicatePair", "EntityMatch",
]
