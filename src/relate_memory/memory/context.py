"""Builds the memory block an agent pastes into its LLM prompt.

Two sources, each in its own tagged section that says what it is:

  <earlier_excerpts>      older turns found by meaning, expanded to their
                          neighbours, oldest first, gaps marked "..."
  <recent_conversation>   the newest turns that fit the size budget

Recent comes last on purpose: it's the latest state, and LLMs pay most
attention to what sits closest to the question.

A message that stated a fact the user later changed or corrected gets a
note, "[out of date: ...]", so its old words aren't taken as true.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from .conversations import Message, SearchResult, ShortTermMemory
from .entities import EntityMemory, out_of_date_note

EXCERPTS_NOTE = (
    "Older parts of this conversation, chosen because they relate to the user's new "
    'message. They are not the whole history: "..." marks a gap. Oldest first.'
)
RECENT_NOTE = "The most recent messages, oldest first. This is the latest state of the conversation."
EMPTY = "(This is the start of the conversation. There is nothing earlier to remember.)"


def build_context(
    memory: ShortTermMemory,
    user_id: str,
    session_id: str,
    query: str,
    max_tokens: int = 1000,
    entities: EntityMemory | None = None,
    now: datetime | None = None,
) -> str:
    """Build the conversation part of the prompt: relevant older turns + the recent ones.

    Args:
        memory: The user's short-term memory.
        user_id: Whose conversation, e.g. "default".
        session_id: Which conversation.
        query: The user's new message; older turns are picked by meaning against it.
        max_tokens: The budget for the recent window, e.g. 1000.
        entities: Long-term memory, to mark messages whose facts have since
            ended ("[out of date: ...]"); None leaves messages unmarked.
        now: The current time, for "3 days ago"; None means the real now.

    Returns:
        Up to two tagged sections, <earlier_excerpts> then <recent_conversation>,
        or a note that this is the start of the conversation.
    """
    recent = memory.get_window(user_id, session_id, max_tokens=max_tokens)
    recent_ids = {message.id for message in recent}
    results = memory.search(user_id, query, session_id=session_id)

    # One lookup for every message that may be shown: which of them stated
    # facts that have ended since.
    shown = recent_ids | {m.id for r in results for m in (r.before, r.message, r.after) if m is not None}
    ended = entities.ended_facts_stated_in(list(shown)) if entities else {}

    now = now or datetime.now(timezone.utc)

    def line(message: Message) -> str:
        return _line(message, now) + out_of_date_note(ended.get(message.id, []))

    excerpts = _excerpt_lines(memory, results, skip_ids=recent_ids, line=line)

    if not recent and not excerpts:
        return EMPTY

    sections = []
    if excerpts:
        sections.append(_section("earlier_excerpts", EXCERPTS_NOTE, excerpts))
    if recent:
        sections.append(_section("recent_conversation", RECENT_NOTE, [line(m) for m in recent]))
    return "\n\n".join(sections)


def _section(tag: str, note: str, lines: list[str]) -> str:
    return "\n".join([f"<{tag}>", note, *lines, f"</{tag}>"])


def _line(message: Message, now: datetime) -> str:
    """Write a message as '[2023-03-15 14:02, 26 days ago] role: text'."""
    when = f"{message.created_at:%Y-%m-%d %H:%M}, " if message.created_at else ""
    return f"[{when}{_time_ago(message.created_at, now)}] {message.role}: {message.content}"


def _time_ago(when: datetime | None, now: datetime) -> str:
    """'just now', '5 min ago', '3 hours ago', 'yesterday', '12 days ago'."""
    if when is None:
        return "unknown time"
    seconds = (now - when).total_seconds()
    minutes, hours, days = seconds / 60, seconds / 3600, seconds / 86400
    if minutes < 1:
        return "just now"
    if hours < 1:
        return f"{int(minutes)} min ago"
    if days < 1:
        return f"{int(hours)} hour{'s' if int(hours) > 1 else ''} ago"
    if days < 2:
        return "yesterday"
    return f"{int(days)} days ago"


def _excerpt_lines(
    memory: ShortTermMemory,
    results: list[SearchResult],
    skip_ids: set[str],
    line: Callable[[Message], str],
) -> list[str]:
    """Merge hits and their neighbours into excerpts, oldest first.

    - The same message can arrive several times (as a hit, and as another
      hit's neighbour), so each message is kept once.
    - Messages already in the recent window are skipped.
    - "..." separates excerpts that are not next to each other in the chain.
    - `line` writes one message (with its date and any out-of-date note).
    """
    messages: dict[str, Message] = {}
    for result in results:
        for message in (result.before, result.message, result.after):
            if message is not None:
                messages[message.id] = message

    ordered = sorted(
        (m for m in messages.values() if m.id not in skip_ids),
        key=lambda m: m.position,
    )
    if not ordered:
        return []

    # Ask the graph which of these follow each other directly.
    linked = memory.linked_pairs([m.id for m in ordered])

    lines: list[str] = []
    previous: Message | None = None
    for message in ordered:
        if previous is not None and (previous.id, message.id) not in linked:
            lines.append("...")
        lines.append(line(message))
        previous = message
    return lines
