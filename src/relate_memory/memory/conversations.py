"""Short-term memory: conversations and their messages, in order.

ShortTermMemory only translates between Python and the Cypher in
conversations_cypher.py. It holds no state of its own;
everything lives in the memory graph.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from relate_memory.graph import Database
from relate_memory.providers.embeddings import embed_query
from relate_memory.text import Embedder, TokenCounter, split_into_chunks

from . import conversations_cypher as cypher


# How search combines a message's two scores (whole message, best chunk):
#   message  the whole message only (one vector per message)
#   chunks   the best chunk only: finds details in long messages, but a long
#            message has more chunks, so more chances to match by coincidence
#   max      the better of the two
#   mix      the average of the two: a lucky chunk in an unrelated message is
#            pulled down by its low whole-message score
#   rrf      reciprocal rank fusion: rank the candidates by each score, then
#            add 1/(60 + rank) from both rankings; a message must do well in both
SEARCH_MODES = ("message", "chunks", "max", "mix", "rrf")
SEARCH_MODE = "rrf"  # the default: best MRR and fewest regressions in our retrieval test
RRF_K = 60  # the usual constant: dampens the difference between the top ranks


# The similarity floor for message search, on Relate's 0-1 scale
# ((1 + cosine) / 2). Measured with the local embedder on 20 LongMemEval
# questions: every message holding an answer scored 0.64 or more, while the
# best match for a question the user never talked about scored 0.49-0.68
# (median 0.56). At 0.6 all answers are kept and 84% of unrelated questions
# find nothing, instead of almost none at 0.5 (cosine 0). Other embedders use
# the scale differently: set MemoryConfig.search_min_score for another model.
MIN_SCORE = 0.6


def rank_candidates(rows: list[dict[str, Any]], mode: str, min_score: float) -> list[tuple[str, float]]:
    """Order candidate messages by one combination of their two scores.

    Args:
        rows: Candidates, each {"id", "whole_score", "chunk_score"} (chunk_score
            may be None for a message without chunks: the whole score is used).
        mode: One of SEARCH_MODES, e.g. "rrf".
        min_score: Drop candidates whose whole and best chunk scores are both below it.

    Returns:
        (message id, score) pairs, best first. Empty if no candidate clears min_score.
    """
    kept = [
        (r["id"], r["whole_score"], r["chunk_score"] if r["chunk_score"] is not None else r["whole_score"])
        for r in rows
        if max(r["whole_score"], r["chunk_score"] or 0.0) >= min_score
    ]
    if mode == "rrf":
        by_whole = {i: n for n, (i, _, _) in enumerate(sorted(kept, key=lambda k: -k[1]), start=1)}
        by_chunk = {i: n for n, (i, _, _) in enumerate(sorted(kept, key=lambda k: -k[2]), start=1)}
        scored = [(i, 1 / (RRF_K + by_whole[i]) + 1 / (RRF_K + by_chunk[i])) for i, _, _ in kept]
    else:
        combine = {
            "message": lambda w, c: w,
            "chunks": lambda w, c: c,
            "max": lambda w, c: max(w, c),
            "mix": lambda w, c: (w + c) / 2,
        }[mode]
        scored = [(i, combine(w, c)) for i, w, c in kept]
    return sorted(scored, key=lambda pair: -pair[1])


@dataclass
class Message:
    id: str
    role: str  # "user" or "assistant"
    content: str
    position: int  # 0 for the first message, 1 for the next, ...
    created_at: datetime | None = None


@dataclass
class SearchResult:
    message: Message  # the message that matched the search
    session_id: str
    score: float  # how well it matched, in the search's mode; higher = better (compare within one search)
    before: Message | None = None  # the message right before it in the chain
    after: Message | None = None  # the message right after it


@dataclass
class ConversationInfo:
    """One conversation in a user's list (ShortTermMemory.list_conversations)."""

    session_id: str
    title: str  # its first message, or "(empty)"
    updated_at: datetime | None = None  # when a message was last added


@dataclass
class ConversationSummary:
    """A saved summary of a conversation (ShortTermMemory.get_summary)."""

    text: str
    covers_up_to: int  # position of the last message the summary includes
    updated_at: datetime | None = None


def new_session_id() -> str:
    """Return a new, unique session id for a new conversation.

    A random UUID, so two conversations can never share an id, even
    across users. The id identifies a conversation; who may read it is
    decided by the owner link (User)-[:HAS_CONVERSATION]->(Conversation).

    Returns:
        e.g. "3f2b8c1e-5d4a-4e1b-9c7f-2a6d8e0b1c3d".
    """
    return str(uuid.uuid4())


def message_from_row(row: dict[str, Any]) -> Message:
    """Turn a row with MESSAGE_COLUMNS (see conversations_cypher.py) into a Message."""
    return Message(
        id=row["id"],
        role=row["role"],
        content=row["content"],
        position=row["position"],
        created_at=row.get("created_at"),  # a Python datetime (or None)
    )


class ShortTermMemory:
    def __init__(self, db: Database, embedder: Embedder, tokens: TokenCounter, min_score: float | None = None) -> None:
        self._db = db
        self._embedder = embedder
        self._tokens = tokens
        # The search floor when a call doesn't give one (MemoryConfig.search_min_score).
        self._min_score = MIN_SCORE if min_score is None else min_score

    # --- write ----------------------------------------------------------------

    def add_message(
        self, user_id: str, session_id: str, role: str, content: str, created_at: datetime | None = None
    ) -> Message:
        """Append a message to the end of a user's conversation, creating it if new.

        Writes (:User)-[:HAS_CONVERSATION]->(:Conversation)-[:HAS_MESSAGE]->(:Message)
        and links the message into the chain: the conversation's
        FIRST_MESSAGE if it is the first, otherwise
        (previous last message)-[:NEXT_MESSAGE]->(this one). The text is
        embedded on the way in, whole and in sentence-size chunks
        (-[:HAS_CHUNK]->), so search() can find it by meaning, including a
        detail inside a long message.

        Args:
            user_id: Who owns the conversation, e.g. "default".
            session_id: Which conversation, e.g. a UUID from new_session_id().
            role: "user" or "assistant".
            content: The message text.
            created_at: When it was written (timezone-aware); None means now.
                Set it when importing older conversations, so dates stay right.

        Returns:
            The saved Message, with its new id, its position (0 for the first
            message, then 1, 2, ...) and the time it was created.

        Raises:
            PermissionError: If the session already belongs to another user.
        """
        rows = self._db.run(
            cypher.ADD_MESSAGE,
            user_id=user_id,
            session_id=session_id,
            role=role,
            content=content,
            embedding=self._embedder.embed(content),
            chunks=self._chunks(content),
            created_at=created_at,
        )
        if not rows:
            raise PermissionError(f"Session {session_id!r} belongs to another user.")
        return message_from_row(rows[0])

    def delete_message(self, user_id: str, message_id: str) -> bool:
        """Delete one of a user's messages and reconnect the chain around it.

        Positions are not renumbered and never given again, so a gap is left
        (0, 1, 3, ...); ordering still works, because only the order of the
        numbers matters. Copies of its words go too: the conversation's saved
        summary (the next one is made again from what is left), the reasoning
        trace of the question it asked, and the quote kept with preferences
        learned from it. Facts and preferences learned from it stay in
        long-term memory. Limit: tool results recorded with answers to other
        questions may still quote it.

        Args:
            user_id: Whose message, e.g. "default".
            message_id: The message to delete.

        Returns:
            True if it was deleted; False if this user has no message with that id.
        """
        rows = self._db.run(cypher.DELETE_MESSAGE, user_id=user_id, message_id=message_id)
        return bool(rows) and rows[0]["deleted"] > 0

    def delete_conversation(self, user_id: str, session_id: str) -> None:
        """Delete one of a user's conversations and all its messages.

        The entities, facts and preferences extracted from it stay (they are
        long-term memory; preferences lose the quote of the user's words);
        EntityMemory.delete_unmentioned(user_id) removes orphaned entities.

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation. Does nothing if the user has no such session.
        """
        self._db.run(cypher.DELETE_CONVERSATION, user_id=user_id, session_id=session_id)

    # --- read -----------------------------------------------------------------

    def list_conversations(self, user_id: str) -> list[ConversationInfo]:
        """List a user's conversations, most recently used first.

        Args:
            user_id: Whose conversations, e.g. "default".

        Returns:
            One ConversationInfo per conversation, with its first message as a
            title. Empty for a new user.
        """
        rows = self._db.run(cypher.LIST_CONVERSATIONS, user_id=user_id)
        return [
            ConversationInfo(
                session_id=row["session_id"],
                title=row["first_message"] or "(empty)",
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def get_conversation(self, user_id: str, session_id: str) -> list[Message]:
        """Return all messages of one conversation, in order.

        Walks the chain from FIRST_MESSAGE along NEXT_MESSAGE.

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation.

        Returns:
            The messages, oldest first. Empty if the user has no such session.
        """
        rows = self._db.run(cypher.GET_CONVERSATION, user_id=user_id, session_id=session_id)
        return [message_from_row(row) for row in rows]

    def get_last(self, user_id: str, session_id: str, n: int) -> list[Message]:
        """Return the last `n` messages of one conversation, oldest first.

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation.
            n: How many messages, e.g. 21.

        Returns:
            Up to n messages, oldest first. Empty if the user has no such session.
        """
        rows = self._db.run(cypher.GET_LAST_MESSAGES, user_id=user_id, session_id=session_id, n=n)
        return [message_from_row(row) for row in rows]

    def get_before(self, user_id: str, session_id: str, position: int, n: int) -> list[Message]:
        """Return the `n` messages just before a position in one conversation.

        Unlike get_last, this works for any message, also one followed by
        messages saved after it (a long chat imported at once).

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation.
            position: The message's position; only earlier messages come back, e.g. 40.
            n: How many messages, e.g. 20.

        Returns:
            Up to n messages, oldest first. Empty if there are none before it.
        """
        rows = self._db.run(cypher.GET_MESSAGES_BEFORE, user_id=user_id, session_id=session_id, position=position, n=n)
        return [message_from_row(row) for row in rows]

    def get_since(self, user_id: str, session_id: str, minutes: int) -> list[Message]:
        """Return the messages of one conversation from the last few minutes.

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation.
            minutes: How far back, e.g. 10.

        Returns:
            The messages, oldest first. Empty if none are that recent.
        """
        rows = self._db.run(cypher.GET_MESSAGES_SINCE, user_id=user_id, session_id=session_id, minutes=minutes)
        return [message_from_row(row) for row in rows]

    def get_window(
        self, user_id: str, session_id: str, max_tokens: int = 1000, min_messages: int = 2
    ) -> list[Message]:
        """The sliding window: the newest messages that fit in a token budget.

        An LLM can only read so much text at once (its context window), so an
        agent keeps the newest messages that fit and drops older ones. Older
        messages aren't lost: they stay in the graph, and search() can bring them
        back when they matter.

        The newest `min_messages` are always kept, even if they alone go over
        the budget. Otherwise one long reply would leave the window empty, and
        the LLM wouldn't even see what it just said.

        Tokens are counted with the LLM's own tokenizer. Only the message text
        is counted, not the "[time] role:" labels around it. It reads the whole
        conversation each time, so very long conversations get slower.

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation.
            max_tokens: The budget, e.g. 1000 tokens.
            min_messages: How many of the newest messages to keep no matter what.

        Returns:
            The messages in the window, oldest first. Empty for a new conversation.
        """
        window: list[Message] = []
        used = 0
        # Walk backwards from the newest message until the budget runs out.
        for message in reversed(self.get_conversation(user_id, session_id)):
            size = self._tokens.count(message.content)
            if len(window) >= min_messages and used + size > max_tokens:
                break
            window.append(message)
            used += size
        window.reverse()  # back to oldest-first
        return window

    def get_summary(self, user_id: str, session_id: str) -> ConversationSummary | None:
        """Return the conversation's saved summary, if one was made.

        Summaries are made on demand (ingestion/summarizer.py) and saved, so
        the next request only has to add the messages written since.

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation.

        Returns:
            The summary with the position of the last message it covers, or
            None if the conversation has never been summarized.
        """
        rows = self._db.run(cypher.GET_SUMMARY, user_id=user_id, session_id=session_id)
        if not rows:
            return None
        row = rows[0]
        return ConversationSummary(
            text=row["text"],
            covers_up_to=row["covers_up_to"],
            updated_at=row["updated_at"],
        )

    def save_summary(self, user_id: str, session_id: str, text: str, covers_up_to: int) -> None:
        """Save a conversation's summary, replacing the previous one.

        The original messages are never changed or deleted: the summary is
        an extra, shorter view of them.

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation.
            text: The summary.
            covers_up_to: Position of the last message the summary includes, e.g. 21.
        """
        self._db.run(
            cypher.SAVE_SUMMARY, user_id=user_id, session_id=session_id, text=text, covers_up_to=covers_up_to
        )

    def _chunks(self, content: str) -> list[dict[str, Any]]:
        """Split a message into chunks and embed them: [{text, embedding, position}]."""
        texts = split_into_chunks(content) or [content]
        return [
            {"text": text, "embedding": vector, "position": i}
            for i, (text, vector) in enumerate(zip(texts, self._embedder.embed_many(texts), strict=True))
        ]

    def add_missing_chunks(self, batch: int = 200) -> int:
        """Give chunks to messages saved before messages had them.

        Search looks up chunks, so a message without any can't be found.
        Safe to run every time: it only touches messages without chunks.

        Args:
            batch: How many messages to embed per round trip, e.g. 200.

        Returns:
            How many messages got chunks (0 once all have them).
        """
        done = 0
        while rows := self._db.run(cypher.GET_MESSAGES_WITHOUT_CHUNKS, limit=batch):
            items = [{"id": r["id"], "chunks": self._chunks(r["content"] or "")} for r in rows]
            self._db.run(cypher.ADD_CHUNKS, items=items)
            done += len(rows)
        return done

    def linked_pairs(self, message_ids: list[str]) -> set[tuple[str, str]]:
        """Pairs (a, b) among these messages where a -[:NEXT_MESSAGE]-> b."""
        rows = self._db.run(cypher.GET_LINKED_PAIRS, ids=message_ids)
        return {(row["before_id"], row["after_id"]) for row in rows}

    def search(
        self,
        user_id: str,
        query: str,
        session_id: str | None = None,
        limit: int = 5,
        min_score: float | None = None,
        mode: str = SEARCH_MODE,
        exclude_session_id: str | None = None,
    ) -> list[SearchResult]:
        """Find messages by meaning, each with the message before and after it.

        Two steps:
        1. Entry: two vector indexes, one of whole messages and one of their
           chunks (sentence-size pieces), propose candidate messages. Each
           candidate gets two scores: the question against the whole message
           and against its closest chunk. `mode` combines them (see
           SEARCH_MODES): a chunk finds a detail inside a long message ("I now
           lead five engineers" inside a message about a hike), the whole
           message keeps an idea spread over sentences together.
        2. Expansion: one hop each way along NEXT_MESSAGE, so a hit like
           "Yes, that one is safe" arrives with the question it answered.

        Only this user's messages are searched and returned (one session's
        if `session_id` is given): the indexes rank only those, so other
        users' messages can never crowd a match out. Not limited by the
        number of users; cost grows with this user's number of messages.

        Args:
            user_id: Whose messages to search, e.g. "default".
            query: What to look for, e.g. "sister hotel".
            session_id: Search only this conversation; None searches all of this user's.
            limit: The most hits to return, e.g. 5.
            min_score: The similarity floor, 0 to 1 ((1 + cosine) / 2): a message
                is kept if its whole or its best chunk clears it, e.g. 0.6;
                None uses this memory's (MemoryConfig.search_min_score). 0.5 is
                cosine 0, so it keeps almost everything.
            mode: How to combine the two scores, one of SEARCH_MODES, e.g. "rrf".
            exclude_session_id: Leave out this conversation, e.g. the current
                one when looking in the others; None leaves nothing out.

        Returns:
            The hits, best first. Each has the message, its session, its score
            in this mode (comparable only within one search), and the messages
            before and after it (None at the start or end). Empty if nothing
            clears min_score.

        Raises:
            ValueError: If `mode` is not one of SEARCH_MODES.
        """
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {list(SEARCH_MODES)}, not {mode!r}")
        candidates = self._db.run(
            cypher.SEARCH_CANDIDATES,
            # Extra candidates: several chunks can belong to one message, and
            # other users' and sessions' messages are filtered out afterwards.
            candidates=limit * 12,
            query_embedding=embed_query(self._embedder, query),
            user_id=user_id,
            session_id=session_id,
            exclude_session_id=exclude_session_id,
        )
        floor = self._min_score if min_score is None else min_score
        scored = rank_candidates(candidates, mode, floor)[:limit]
        if not scored:
            return []
        rows = self._db.run(cypher.GET_HITS_WITH_NEIGHBOURS, ids=[message_id for message_id, _ in scored])
        # Each row gets its own message's score (a message deleted in between has no row).
        score_of = dict(scored)
        return [
            SearchResult(
                message=message_from_row(row["hit"]),
                session_id=row["session_id"],
                score=score_of[row["hit"]["id"]],
                before=message_from_row(row["before"]) if row["before"] else None,
                after=message_from_row(row["after"]) if row["after"] else None,
            )
            for row in rows
        ]
