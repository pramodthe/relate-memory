"""Ingestion: turn conversations into memory, using an LLM.

    writer.py       MemoryWriter: after each turn, for each message extract -> store; then resolve duplicates
    extractor.py    EntityExtractor: one LLM call, a message in, JSON out (parsed safely)
    prompts.py      the extraction prompt and its context sections
    summarizer.py   ConversationSummarizer: a summary of a whole conversation, on demand

It doesn't know a chat agent exists: it could just as well process old chat
logs in a batch job.
"""

from .extractor import EntityExtractor, ExtractedPreference, Extraction, parse_extraction
from .summarizer import ConversationSummarizer
from .writer import MemoryUpdate, MemoryWriter

__all__ = [
    "MemoryWriter", "MemoryUpdate", "ConversationSummarizer",
    "EntityExtractor", "Extraction", "ExtractedPreference", "parse_extraction",
]
