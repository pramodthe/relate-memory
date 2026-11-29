"""What the agent remembers, stored in a Relate graph, and how to read it back.

Short-term memory is one conversation, in order. Long-term memory is about the
user and their world, shared by all sessions.

    client.py                MemoryClient: the one object you create
    conversations.py         short-term memory: messages in order, window, search
    context.py               the memory block pasted into the prompt
    entities.py              long-term: people, places, things, and facts between them
    resolution.py            long-term: are two entities the same thing?
    preferences.py           long-term: what the user likes, over time
    reasoning.py             how the agent answered each question (tools, steps)
    *_cypher.py              the Cypher each of the above runs

    from relate_memory.memory import MemoryClient, new_session_id

    # Opens the app's memory.rl: stop the app first, or pass another file,
    # MemoryClient(Settings.from_env(database_path="scratch.rl")).
    with MemoryClient() as client:
        session = new_session_id()
        client.short_term.add_message("default", session, "user", "Hi!")
        print(client.get_context("default", session, "greeting"))

Every call names the user: each user's memory is separate.
"""

from .client import LongTermMemory, MemoryClient
from .conversations import ConversationInfo, ConversationSummary, Message, SearchResult, ShortTermMemory, new_session_id
from .entities import (
    EndedFact, Entity, EntityMemory, EntitySearchResult, Relation, ValueFact, normalize_relation_type,
    out_of_date_note,
)
from .preferences import Preference, PreferenceChange, PreferenceMemory
from .reasoning import (
    AnswerFeedback, PastTask, ReasoningMemory, StepRecord, ToolCallRecord, ToolStats, Trace, format_call, past_tasks_block,
)
from .resolution import DuplicatePair, EntityMatch, EntityResolver
from .sources import Source, SourceMemory, SourceRemoval, split_into_parts

__all__ = [
    "MemoryClient", "ShortTermMemory", "LongTermMemory",
    "EntityMemory", "EntityResolver", "PreferenceMemory",
    "Message", "SearchResult", "ConversationInfo", "ConversationSummary", "new_session_id", "Entity", "Relation", "EndedFact", "ValueFact", "EntitySearchResult", "EntityMatch", "DuplicatePair",
    "Preference", "PreferenceChange", "normalize_relation_type", "out_of_date_note",
    "AnswerFeedback", "PastTask", "ReasoningMemory", "StepRecord", "ToolCallRecord", "ToolStats", "Trace", "format_call",
    "past_tasks_block",
    "Source",
    "SourceMemory",
    "SourceRemoval",
    "split_into_parts",
]
