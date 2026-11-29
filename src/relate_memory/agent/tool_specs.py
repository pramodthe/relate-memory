"""What the LLM is told about each memory tool.

This JSON goes in the API request's `tools` field. It is the ONLY thing the
LLM knows about a tool: its name, what it does, and its arguments. The LLM
never sees the code in tools.py, so the descriptions matter.
"""

from __future__ import annotations

from typing import Any

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": (
                "Search past messages by meaning. Searches this conversation unless "
                "all_sessions is true, then searches all of this user's past conversations "
                "and their saved notes, documents and emails."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, in a few words."},
                    "all_sessions": {"type": "boolean", "description": "Search all of this user's conversations, notes, documents and emails, not just this conversation."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_entity_mentions",
            "description": (
                "Every message, in any conversation, that mentions one person, place or thing "
                "by name. More exact than search_memory when you know the name."
            ),
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "e.g. 'Hotel Granvia' or 'sister'."}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_entity_relations",
            "description": (
                "Known facts about one person, place or thing, e.g. 'sister RECOMMENDED Hotel Granvia'. "
                "Call it again on a name in the results to follow the chain further."
            ),
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "e.g. 'sister' or 'user'."}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_preference_history",
            "description": (
                "The user's preferences over time, including ones they changed their mind about, "
                "with when each was true. The CURRENT ones are already in <user_preferences>; "
                "use this for questions about the past ('did I use to like...?')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "Optional, e.g. 'food'. Leave out for all."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_conversation",
            "description": (
                "A summary of this whole conversation: what was discussed, decided and left open. "
                "Use it only for questions about the conversation as a whole ('what have we talked "
                "about?', 'where did we leave off?', 'remind me what we decided'), which search_memory "
                "can't answer. Not needed for questions about one specific thing."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_entities",
            "description": (
                "Find people, places and things in memory by a word in their name, each with "
                "its main facts. Use it to get the exact name for the other tools, or to see "
                "which one the user means when several could fit (e.g. two museums)."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "One or a few words, e.g. 'museum' or 'Granvia'."}},
                "required": ["query"],
            },
        },
    },
]
