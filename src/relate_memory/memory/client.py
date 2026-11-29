"""MemoryClient: the one object your application creates.

It wires the pieces together (database, embedder, schema, memory layers) so
callers don't have to. Use it with `with`, and the connection closes for you.

The memory layers:

    client.short_term               one conversation's messages, in order     conversations.py
    client.long_term.entities       people, places, things and facts          entities.py
    client.long_term.resolver       finds and merges duplicate entities       resolution.py
    client.long_term.preferences    what the user likes and dislikes, over time   preferences.py
    client.reasoning                how the agent answered each question          reasoning.py
"""

from __future__ import annotations

from datetime import datetime

from relate_memory.config import MemoryConfig
from relate_memory.graph import Database, check_embedder, setup_schema
from relate_memory.providers import ApproxTokenCounter, CachingEmbedder, Embedder, OpenAIEmbedder, TokenCounter

from . import users_cypher
from .context import build_context
from .conversations import ShortTermMemory
from .entities import EntityMemory
from .preferences import PreferenceMemory, preferences_block
from .reasoning import ReasoningMemory, past_tasks_block
from .sources import SourceMemory
from .resolution import EntityResolver


class LongTermMemory:
    """What outlives a conversation: about the user and their world, shared by
    all sessions. (Short-term memory is one conversation, in order.)"""

    def __init__(self, db: Database, embedder: Embedder) -> None:
        self.entities = EntityMemory(db)
        self.resolver = EntityResolver(db)
        self.preferences = PreferenceMemory(db, embedder)


class MemoryClient:
    """All memory layers of one memory file: messages, facts, preferences, reasoning.

    Attributes:
        config: The file and options in use.
        embedder: Turns text into vectors for search (see relate_memory.providers).
        tokens: Counts tokens for the recent-messages window.
        db: The database connection.
        short_term, long_term, reasoning: The memory layers (module docstring).
    """

    def __init__(
        self,
        config: MemoryConfig | None = None,
        embedder: Embedder | None = None,
        tokens: TokenCounter | None = None,
    ) -> None:
        """Open (or create) the memory file.

        Args:
            config: The file and options; None uses MemoryConfig() (memory.rl
                in the working folder).
            embedder: None uses OpenAIEmbedder() (an embeddings API; needs
                OPENAI_API_KEY). A file stays tied to the embedder it was
                first opened with.
            tokens: None uses ApproxTokenCounter() (about 4 characters per token).

        Raises:
            ValueError: If the file was made with a different embedder.
            relate.OperationalError: If another program has the file open for writing.
        """
        self.config = config or MemoryConfig()
        self.settings = self.config  # the older name
        # Cached: one turn embeds the same text several times (see CachingEmbedder).
        embedder = embedder or OpenAIEmbedder()
        self.embedder = embedder if isinstance(embedder, CachingEmbedder) else CachingEmbedder(embedder)
        self.tokens = tokens or ApproxTokenCounter()
        # Ask the embedder its size before opening the file: if that fails (no
        # key, no internet), the file was never opened, so it isn't left locked.
        dimensions = self.embedder.dimensions
        self.db = Database(self.config)
        try:
            check_embedder(self.db, self.embedder.name, dimensions)
            setup_schema(self.db, dimensions)
            self.short_term = ShortTermMemory(self.db, self.embedder, self.tokens, min_score=self.config.search_min_score)
            # Messages saved before messages had chunks get them now (search needs them).
            self.short_term.add_missing_chunks()
            self.long_term = LongTermMemory(self.db, self.embedder)
            self.reasoning = ReasoningMemory(self.db, self.embedder)
            self.sources = SourceMemory(self.db, self.short_term)
        except BaseException:
            self.db.close()  # a half-built client must not keep the file locked
            raise

    def get_context(
        self,
        user_id: str,
        session_id: str,
        query: str,
        max_tokens: int = 1000,
        include_reasoning: bool = True,
        now: datetime | None = None,
    ) -> str:
        """Build the memory block for the prompt.

        In this order:
        1. The user's CURRENT preferences: short and always relevant (an
           allergy matters in every conversation), so they are sent every
           turn instead of waiting for a tool call.
        2. Similar past tasks (reasoning memory): earlier questions like this
           one from other conversations, with the tool calls that found their
           answers, so the agent can go straight to what worked.
        3. The conversation: relevant older turns, then the recent ones (see
           context.py). Last, because it is the latest state.

        Args:
            user_id: Whose memory, e.g. "default".
            session_id: Which conversation.
            query: The user's new message.
            max_tokens: The budget for the recent window, e.g. 1000.
            include_reasoning: Add similar past tasks; False leaves them out.
            now: The current time, for "3 days ago"; None means the real now.

        Returns:
            The memory block as text, ready to paste into the system prompt.
            Sections with nothing to show are left out.
        """
        preferences = preferences_block(self.long_term.preferences.active(user_id))
        past = (
            past_tasks_block(self.reasoning.past_tasks(user_id, query, exclude_session_id=session_id))
            if include_reasoning else ""
        )
        conversation = build_context(
            self.short_term, user_id, session_id, query, max_tokens=max_tokens,
            entities=self.long_term.entities, now=now,
        )
        return "\n\n".join(part for part in (preferences, past, conversation) if part)

    def delete_user(self, user_id: str) -> None:
        """Delete one user's whole memory: conversations, facts, preferences, traces.

        Nothing of any other user is touched (each user's memory is its own
        island). It can't be undone.

        Args:
            user_id: Whose memory, e.g. "alice".
        """
        self.db.run(users_cypher.DELETE_USER_TREE, user_id=user_id)
        self.db.run(users_cypher.DELETE_USER_NODES, user_id=user_id)

    def close(self) -> None:
        self.db.close()

    # These two methods make `with MemoryClient() as client:` work.
    def __enter__(self) -> MemoryClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
