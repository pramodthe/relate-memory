"""Sources: notes, documents, emails... learned like messages, each fact traced to its words.

    memory.add_source("note-42", "My sister Anna recommended Hotel Granvia.", user_id="alice",
                      kind="note", title="Kyoto trip")

A source's text is split into parts (paragraphs, at most `part_chars`
characters each), saved as the messages of the source, and learned from like
chat messages: every fact quotes the part that states it, and its people and
places are the same entities as in the user's chats. Saving a source again
with new text first forgets what the old text taught; deleting a source
forgets everything that only it taught.

Who wrote it matters. The user's own source (author None: a note, a document
they wrote) is read as the user's words. Someone else's (author "Anna": an
email, a shared document) is read as Anna's: "I" is Anna, and it never ends a
fact or adds a preference of the user.

The graph: a source is a Conversation that is also a :Source (see
sources_cypher.py), so search, quotes and the graph view work for it as for a chat.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from relate_memory.graph import Database

from . import sources_cypher as cypher
from .conversations import Message, ShortTermMemory, message_from_row

# A source's conversation is "source:<user>:<its id>": it can't clash with a chat's
# session id, and two users' apps may both have a "note-1".
SESSION_PREFIX = "source:"


def session_of(user_id: str, source_id: str) -> str:
    """Return the conversation (session id) that holds a source's parts, e.g. "source:alice:note-42"."""
    return f"{SESSION_PREFIX}{user_id}:{source_id}"


@dataclass
class Source:
    """A note, document, email... that memory learned from.

    Attributes:
        id: The app's own id for it, e.g. "note-42" or "gmail:18c2f0".
        user_id: Whose memory it is in, e.g. "alice".
        kind: What it is, e.g. "note", "document", "email".
        title: Its title, e.g. "Kyoto trip"; None if it has none.
        author: Who wrote it; None means the user did.
        metadata: Small extras the app keeps with it, e.g. {"url": "..."}.
        created_at: When it was written.
        updated_at: When memory last saved it.
        parts: How many parts its text was split into.
        pending: How many of them are not learned from yet (see Memory.learn_source).
    """

    id: str
    user_id: str
    kind: str
    title: str | None = None
    author: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None
    parts: int = 0
    pending: int = 0
    content_hash: str | None = None

    @property
    def session_id(self) -> str:
        """The conversation that holds its parts."""
        return session_of(self.user_id, self.id)

    @property
    def role(self) -> str:
        """The role of its parts: "user" for the user's own source, "source" for someone else's."""
        return "user" if self.author is None else "source"

    def label(self) -> str:
        """Return how to name it next to its words, e.g. 'note "Kyoto trip"' or 'email "Moving!" from Anna'."""
        return label(self.kind, self.title, self.author)


def label(kind: str, title: str | None, author: str | None) -> str:
    """Return how to name a source, e.g. 'email "Moving!" from Anna' (see Source.label)."""
    return kind + (f' "{title}"' if title else "") + (f" from {author}" if author else "")


@dataclass
class SourceRemoval:
    """What forgetting a source's text took out of memory.

    Attributes:
        facts_removed: Facts that only this text stated, now gone.
        facts_restored: Facts this text had ended, current again (nothing else replaced them).
        preferences_removed: Preferences this text stated, gone (the ones they replaced are current again).
        entities_removed: Names of the people, places and things nothing else mentions any more.
    """

    facts_removed: int = 0
    facts_restored: int = 0
    preferences_removed: int = 0
    entities_removed: list[str] = field(default_factory=list)


# Whitespace as both Python and Kotlin read it (Python's \s would also match other Unicode spaces).
_SPACE = "[ \\t\\n\\r\\f]"
_PARAGRAPHS = re.compile("\\n[ \\t\\r\\f]*\\n")
_SENTENCE_END = re.compile(f"(?<=[.!?]){_SPACE}+")
_WORDS = re.compile(f"{_SPACE}+")


def split_into_parts(text: str, max_chars: int = 1200) -> list[str]:
    """Split a source's text into parts to learn from, one at a time.

    Paragraphs (separated by a blank line) are kept together and packed into
    parts of at most `max_chars` characters; a longer paragraph is split
    between sentences, and a longer sentence between words.

    Args:
        text: The whole text, e.g. a note.
        max_chars: The most characters in a part, e.g. 1200.

    Returns:
        The parts, in order, without blank lines around them. Empty if the text is blank.
    """
    # Pieces no longer than max_chars, each with what joins it to the one before:
    # a blank line between paragraphs, a space inside one.
    pieces: list[tuple[str, str]] = []
    for paragraph in _PARAGRAPHS.split(text.replace("\r\n", "\n")):
        paragraph = paragraph.strip(" \t\n\r\f")
        if not paragraph:
            continue
        joiner = "\n\n"
        for sentence in _SENTENCE_END.split(paragraph) if len(paragraph) > max_chars else [paragraph]:
            for piece in _cut_words(sentence, max_chars):
                pieces.append((joiner, piece))
                joiner = " "
    parts: list[str] = []
    for joiner, piece in pieces:
        if parts and len(parts[-1]) + len(joiner) + len(piece) <= max_chars:
            parts[-1] += joiner + piece
        else:
            parts.append(piece)
    return parts


def _cut_words(sentence: str, max_chars: int) -> list[str]:
    """A sentence in pieces of at most max_chars, cut between words (a longer word is cut where it must be)."""
    if len(sentence) <= max_chars:
        return [sentence]
    pieces, current = [], ""
    for word in _WORDS.split(sentence):
        while len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:max_chars])
            word = word[max_chars:]
        if not word:
            continue
        if current and len(current) + 1 + len(word) <= max_chars:
            current += " " + word
        else:
            if current:
                pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def content_hash(text: str, author: str | None) -> str:
    """Return what identifies a source's content: who wrote it and its text (a change means learning again)."""
    return hashlib.sha256(f"{author or ''}\n{text}".encode()).hexdigest()


def _source_from_row(row: dict[str, Any], user_id: str) -> Source:
    return Source(
        id=row["id"],
        user_id=user_id,
        kind=row["kind"],
        title=row["title"],
        author=row["author"],
        metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        parts=row["parts"] or 0,
        pending=row["pending"] or 0,
        content_hash=row["content_hash"],
    )


class SourceMemory:
    """Sources in the graph: save, list, find the parts to learn from, and forget.

    Learning from the parts (extraction) is the Memory API's job (add_source,
    learn_source), which uses the same writer as chat messages.
    """

    def __init__(self, db: Database, short_term: ShortTermMemory) -> None:
        self._db = db
        self._short_term = short_term

    def get(self, user_id: str, source_id: str) -> Source | None:
        """Return one of the user's sources by its id; None if there is none."""
        return self.of_session(user_id, session_of(user_id, source_id))

    def of_session(self, user_id: str, session_id: str) -> Source | None:
        """Return the user's source whose parts a conversation holds; None for a chat."""
        if not session_id.startswith(SESSION_PREFIX):
            return None
        rows = self._db.run(cypher.GET_SOURCE, user_id=user_id, session_id=session_id)
        return _source_from_row(rows[0], user_id) if rows and rows[0]["id"] is not None else None

    def list(self, user_id: str) -> list[Source]:
        """Return the user's sources, most recently saved first. Empty if none."""
        return [_source_from_row(r, user_id) for r in self._db.run(cypher.LIST_SOURCES, user_id=user_id)]

    def save(
        self,
        user_id: str,
        source_id: str,
        text: str,
        *,
        kind: str = "document",
        title: str | None = None,
        author: str | None = None,
        created_at: datetime | None = None,
        metadata: dict[str, Any] | None = None,
        part_chars: int = 1200,
    ) -> tuple[Source, list[Message], SourceRemoval | None]:
        """Save a source and its parts, ready to learn from; forget what its old text taught.

        The same text by the same author again changes nothing but the
        details (title, kind, metadata). New text first forgets the old one
        (see forget), then saves the new parts, not learned from yet. The
        text's fingerprint is written last, so a save stopped part way (the
        process killed) leaves none: the same text saved again counts as new
        and is saved whole, instead of a source with missing or unmarked parts
        that would never be learned.

        Returns:
            The source; its new parts (empty if the text didn't change); and what
            forgetting the old text took out (None if there was no old text).

        Raises:
            ValueError: If the text is blank, kind is empty, or the id is another user's.
        """
        if not text.strip():
            raise ValueError("a source needs some text")
        if not kind.strip():
            raise ValueError("a source needs a kind, e.g. \"note\"")
        new_hash = content_hash(text, author)
        old = self.get(user_id, source_id)
        changed = old is None or old.content_hash != new_hash
        removal = None
        if old is not None and changed:
            removal = self.forget(user_id, source_id)
        saved = self._db.run(
            cypher.SAVE_SOURCE, user_id=user_id, session_id=session_of(user_id, source_id), source_id=source_id, kind=kind,
            title=title, author=author, created_at=created_at, content_hash=None if changed else new_hash,
            metadata=json.dumps(metadata, ensure_ascii=False, sort_keys=True) if metadata else None,
        )
        if not saved:
            raise ValueError(f"source {source_id!r} belongs to another user")
        parts: list[Message] = []
        if changed:
            role = "user" if author is None else "source"
            parts = [
                self._short_term.add_message(user_id, session_of(user_id, source_id), role, piece, created_at)
                for piece in split_into_parts(text, part_chars)
            ]
            self.mark_learned([p.id for p in parts], learned=False)
            self._db.run(cypher.SET_SOURCE_HASH, user_id=user_id, session_id=session_of(user_id, source_id), content_hash=new_hash)
        source = self.get(user_id, source_id)
        assert source is not None
        return source, parts, removal

    def pending_parts(self, user_id: str, source_id: str, limit: int | None = None) -> list[Message]:
        """Return the source's parts not learned from yet, in order; at most `limit` (None: all)."""
        rows = self._db.run(cypher.PENDING_PARTS, user_id=user_id, session_id=session_of(user_id, source_id),
                            limit=limit if limit is not None else 1_000_000)
        return [message_from_row(r) for r in rows]

    def mark_learned(self, message_ids: list[str], learned: bool = True) -> None:
        """Mark parts as learned from (or not yet)."""
        if message_ids:
            self._db.run(cypher.MARK_PARTS, message_ids=message_ids, extracted=learned)

    def labels(self, user_id: str, session_ids: list[str]) -> dict[str, str]:
        """Return how to name the sources among some conversations, by session id.

        Returns:
            {session_id: 'note "Kyoto trip"'} for each conversation that is a
            source; chats are left out.
        """
        ids = sorted({s for s in session_ids if s.startswith(SESSION_PREFIX)})
        if not ids:
            return {}
        rows = self._db.run(cypher.SOURCE_LABELS, user_id=user_id, session_ids=ids)
        return {r["session_id"]: label(r["kind"], r["title"], r["author"]) for r in rows}

    def delete(self, user_id: str, source_id: str) -> SourceRemoval:
        """Delete a source and everything that only it taught (see forget). Does nothing if there is none."""
        removal = self.forget(user_id, source_id)
        self._db.run(cypher.DELETE_SOURCE, user_id=user_id, session_id=session_of(user_id, source_id))
        return removal

    def forget(self, user_id: str, source_id: str) -> SourceRemoval:
        """Forget what a source's text taught, and remove its parts (the source stays).

        - A fact only its parts stated is removed; one other messages also state
          keeps the support of those messages.
        - A fact other messages also state, whose start its parts gave, starts at
          its oldest remaining statement; one its parts brought back after it
          ended is ended again.
        - A fact its parts ended (changed or corrected) is current again, unless
          a fact that replaced it is still stated elsewhere.
        - A preference its parts stated is removed; the one it replaced is current again.
        - A person, place or thing nothing else is about or mentions is removed
          (never the user).

        Returns:
            What was taken out; all zero if the source had no parts.
        """
        session_id = session_of(user_id, source_id)
        ids = [r["id"] for r in self._db.run(cypher.SOURCE_PART_IDS, user_id=user_id, session_id=session_id)]
        if not ids:
            return SourceRemoval()
        facts = self._db.run(cypher.FACTS_STATED_BY, user_id=user_id, message_ids=ids)
        dying = [f["id"] for f in facts if f["left"] == 0]
        kept = [f for f in facts if f["left"] > 0]
        if kept:
            self._db.run(cypher.SET_SUPPORT, user_id=user_id, rows=kept)
            self._db.run(cypher.RESET_STARTS, user_id=user_id, fact_ids=[f["id"] for f in kept], message_ids=ids)
        restored = self._db.run(cypher.RESTORE_ENDED_FACTS, user_id=user_id, message_ids=ids, dying=dying)
        self._db.run(cypher.CLEAR_PLANNED_ENDS, user_id=user_id, message_ids=ids)
        entities = [r["id"] for r in self._db.run(cypher.ENTITIES_MENTIONED_BY, message_ids=ids)]
        entities += [e for r in self._db.run(cypher.FACT_ENDPOINTS, user_id=user_id, fact_ids=dying) for e in r["ids"]]
        preferences = [r["id"] for r in self._db.run(cypher.PREFERENCES_FROM, user_id=user_id, message_ids=ids)]
        if preferences:
            self._db.run(cypher.REMOVE_PREFERENCES, user_id=user_id, preference_ids=preferences)
        if dying:
            self._db.run(cypher.DELETE_FACTS, user_id=user_id, fact_ids=dying)
        self._db.run(cypher.DELETE_PARTS, user_id=user_id, session_id=session_id)
        self._db.run(cypher.RESET_POSITIONS, user_id=user_id, session_id=session_id)
        orphans = self._db.run(cypher.REMOVE_ORPHANS, user_id=user_id, entity_ids=sorted(set(entities)))
        return SourceRemoval(
            facts_removed=len(dying),
            facts_restored=len(restored),
            preferences_removed=len(preferences),
            entities_removed=sorted(r["name"] for r in orphans),
        )
