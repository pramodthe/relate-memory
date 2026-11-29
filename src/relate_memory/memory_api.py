"""Memory: the one object most programs need.

    from relate_memory import Memory

    with Memory("memory.rl") as memory:                 # uses OPENAI_API_KEY by default
        memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice")
        print(memory.get_context("Which hotel did my sister recommend?", user_id="alice"))

It wraps the lower-level pieces (MemoryClient, MemoryWriter, MemoryTools,
record_turn, Agent), which stay available for finer control.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from relate_memory.agent import TOOL_SPECS, Agent, MemoryTools, ToolCall, record_turn
from relate_memory.config import MemoryConfig
from relate_memory.ingestion import ConversationSummarizer, MemoryUpdate, MemoryWriter
from relate_memory.memory import (
    DuplicatePair, EntityMatch, EntitySearchResult, Message, MemoryClient, Preference, Relation, SearchResult,
    new_session_id, out_of_date_note,
)
from relate_memory.memory.analytics import GraphAnalysis, SimilarPair, analyze_user, similar_entities
from relate_memory import viewer
from relate_memory.ontology import Ontology, load_ontology
from relate_memory.providers import (
    ChatModel, Embedder, LocalEmbedder, OpenAICompatibleLLM, OpenAIEmbedder, TokenCounter,
)


@dataclass
class AddResult:
    """What Memory.add() saved and learned.

    Attributes:
        session_id: The conversation the messages went to (new if none was given).
        messages: The saved messages, in order (their ids are needed for record_turn).
        update: What long-term memory learned: entities, facts, ended facts,
            preferences, merges, and what was not stored and why.
    """

    session_id: str
    messages: list[Message]
    update: MemoryUpdate = field(default_factory=MemoryUpdate)


@dataclass
class SearchResults:
    """What Memory.search() found.

    Attributes:
        entities: People, places and things whose names match, each with its
            main current facts, best first.
        messages: Past messages that mean something similar, best first,
            each with the message before and after it.
    """

    entities: list[EntitySearchResult]
    messages: list[SearchResult]


class Memory:
    """Long-term memory for an agent, in one Relate file.

    Each user's memory is separate (`user_id`); each conversation has a
    `session_id`. Long-term memory (facts, preferences) is shared across a
    user's conversations.

    Attributes:
        client: The lower-level MemoryClient (all memory layers).
    """

    def __init__(
        self,
        path: str = "memory.rl",
        llm: ChatModel | None = None,
        embedder: Embedder | None = None,
        tokens: TokenCounter | None = None,
        config: MemoryConfig | None = None,
        ontology: Ontology | None = None,
    ) -> None:
        """Open (or create) a memory file.

        Args:
            path: The memory file, e.g. "memory.rl" (relative to the working
                folder), or ":memory:" for a throwaway memory. Ignored if
                `config` is given.
            llm: The LLM that extracts facts; None creates
                OpenAICompatibleLLM.from_env() when first needed (add()).
            embedder: None uses OpenAIEmbedder() (needs OPENAI_API_KEY). A
                file stays tied to the embedder it was first opened with.
            tokens: None uses ApproxTokenCounter().
            config: Full settings (file, value facts); overrides `path`.
            ontology: The allowed entity and fact types; None uses the
                built-in personal-assistant ontology.

        Raises:
            ValueError: If the file was made with a different embedder.
            relate.OperationalError: If another program has the file open for writing.
        """
        self.client = MemoryClient(config or MemoryConfig(database_path=path), embedder=embedder, tokens=tokens)
        self._llm = llm
        self._ontology = ontology or load_ontology()

    @classmethod
    def from_env(cls, path: str | None = None) -> Memory:
        """Open memory set up from environment variables (e.g. loaded from a .env file).

        Reads RELATE_DATABASE and VALUE_FACTS (MemoryConfig.from_env), the LLM
        from OPENAI_BASE_URL / OPENAI_API_KEY / LLM_MODEL, and the embedder
        from EMBEDDER: "openai" (default; EMBEDDING_MODEL, default
        "text-embedding-3-small", EMBEDDING_BASE_URL and EMBEDDING_API_KEY
        default to the LLM's) or "local" (EMBEDDING_MODEL, default
        all-MiniLM-L6-v2; needs the `local` extra).

        Args:
            path: The memory file; None uses RELATE_DATABASE or "memory.rl".

        Returns:
            The opened Memory.
        """
        if os.getenv("EMBEDDER", "openai").lower() == "local":
            embedder: Embedder = LocalEmbedder(os.getenv("EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2")
        else:
            embedder = OpenAIEmbedder(
                model=os.getenv("EMBEDDING_MODEL") or "text-embedding-3-small",
                api_key=os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("EMBEDDING_BASE_URL") or os.getenv("OPENAI_BASE_URL"),
            )
        return cls(config=MemoryConfig.from_env(database_path=path), embedder=embedder,
                   llm=OpenAICompatibleLLM.from_env())

    @property
    def llm(self) -> ChatModel:
        """Return the LLM used for extraction, creating it from the environment if none was given."""
        if self._llm is None:
            self._llm = OpenAICompatibleLLM.from_env()
        return self._llm

    # --- write ----------------------------------------------------------------

    def add(
        self,
        messages: str | list[dict[str, Any]],
        user_id: str,
        session_id: str | None = None,
        extract: bool = True,
    ) -> AddResult:
        """Save messages to a conversation and learn from them.

        Each message is saved in order (short-term memory). Then, unless
        `extract` is False, one LLM call per message extracts people, places,
        facts and preferences into long-term memory: a change or correction
        ends the old fact, and every fact must quote the message.

        Args:
            messages: One user message as text, e.g. "I'm allergic to
                peanuts.", or chat messages, e.g. [{"role": "user", "content":
                "..."}, {"role": "assistant", "content": "..."}]; a message may
                carry "created_at" (a timezone-aware datetime) for imported history.
            user_id: Whose memory, e.g. "alice".
            session_id: The conversation; None starts a new one.
            extract: False saves the messages without the LLM (no facts).

        Returns:
            The session, the saved messages, and what was learned.

        Raises:
            ValueError: If a message has no "role" of "user" or "assistant".
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        session_id = session_id or new_session_id()
        saved = []
        for m in messages:
            if m.get("role") not in ("user", "assistant"):
                raise ValueError(f'message role must be "user" or "assistant", not {m.get("role")!r}')
            saved.append(self.client.short_term.add_message(
                user_id, session_id, m["role"], m["content"], created_at=m.get("created_at"),
            ))
        update = MemoryUpdate()
        if extract and saved:
            update = MemoryWriter(self.client, self.llm, user_id, ontology=self._ontology).write(session_id, saved)
        return AddResult(session_id, saved, update)

    # --- read -----------------------------------------------------------------

    def search(self, query: str, user_id: str, session_id: str | None = None, limit: int = 5) -> SearchResults:
        """Find what memory knows about a question: matching entities with their facts, and messages.

        No LLM call: entity names are matched by word, messages by meaning.

        Args:
            query: What to look for, e.g. "which hotel did my sister recommend?".
            user_id: Whose memory, e.g. "alice". Only this user's memory is searched.
            session_id: Search messages of this conversation only; None searches all.
            limit: The most entities and the most messages, e.g. 5.

        Returns:
            The entities and messages found, best first. Both empty if nothing matches.
        """
        return SearchResults(
            entities=self.client.long_term.entities.search(user_id, query, limit=limit),
            messages=self.client.short_term.search(user_id, query, session_id=session_id, limit=limit),
        )

    def get_context(
        self,
        query: str,
        user_id: str,
        session_id: str | None = None,
        max_tokens: int = 1000,
        long_term: bool = True,
        limit: int = 5,
    ) -> str:
        """Return a memory block to put in the LLM's prompt for this question.

        Sections, in this order, each left out when empty: with `long_term`,
        the current facts about the entities the question names and relevant
        messages from the user's OTHER conversations (dated, and marked when
        what they said has since changed); then the user's current
        preferences; similar past tasks (with the tool calls that answered
        them); and this conversation's relevant older and recent messages.
        No LLM call.

        Args:
            query: The user's new message, e.g. "Any food I should avoid?".
            user_id: Whose memory, e.g. "alice".
            session_id: The current conversation; None means none yet.
            max_tokens: The budget for this conversation's recent messages, e.g. 1000.
            long_term: Add facts and other conversations' messages. False
                gives only what the ready-made Agent sees (it reaches other
                conversations through tools instead).
            limit: The most entities and the most other-conversation
                messages to add, e.g. 5.

        Returns:
            Tagged text sections, ready to paste into a system prompt.
        """
        session_id = session_id or ""
        parts = []
        if long_term:
            facts = [f for e in self.client.long_term.entities.search(user_id, query, limit=limit) for f in e.facts]
            if facts:
                parts.append("<known_facts>\n" + "\n".join(f"- {f}" for f in dict.fromkeys(facts)) + "\n</known_facts>")
            hits = self.client.short_term.search(user_id, query, limit=limit, exclude_session_id=session_id or None)
            if hits:
                ended = self.client.long_term.entities.ended_facts_stated_in([h.message.id for h in hits])
                lines = [
                    "- " + (f"[{h.message.created_at:%Y-%m-%d}] " if h.message.created_at else "")
                    + f"{h.message.role}: {h.message.content}{out_of_date_note(ended.get(h.message.id, []))}"
                    for h in hits
                ]
                parts.append("<from_other_conversations>\n" + "\n".join(lines) + "\n</from_other_conversations>")
        parts.append(self.client.get_context(user_id, session_id, query, max_tokens=max_tokens))
        return "\n\n".join(p for p in parts if p)

    def graph_data(self, user_id: str) -> dict[str, Any]:
        """Return one user's memory as the graph viewer's data (what graph_html draws).

        No LLM call. Reads all of the user's entities, facts (current and
        ended), preferences and chats: see relate_memory.viewer.graph_data.

        Args:
            user_id: Whose memory, e.g. "alice".

        Returns:
            A JSON-ready dict of entities, facts, preferences, chats, the
            latest answers and the "maybe the same" pairs; its lists are empty
            for an empty memory.
        """
        return viewer.graph_data(self.client.db, user_id)

    def graph_html(self, user_id: str, title: str = "Memory graph", theme: str | None = None,
                   embedded: bool = False) -> str:
        """Return one user's memory as an interactive graph, in one web page.

        The page needs no network: save it, serve it, show it in a notebook
        (IPython.display.HTML) or in Streamlit (components.html). Click a
        person, place or arrow to see what memory knows and the words it came
        from; step the timeline back to see memory as it was after an earlier chat.

        Args:
            user_id: Whose memory, e.g. "alice".
            title: Shown top left, e.g. "Alice's memory".
            theme: "light" or "dark"; None follows the viewer's system setting.
            embedded: True hides the title (when the page sits inside an app).

        Returns:
            The HTML page.

        Raises:
            ValueError: If theme is not "light", "dark" or None.
        """
        return viewer.graph_page(self.graph_data(user_id), title=title, theme=theme, embedded=embedded)

    def show_graph(self, user_id: str, path: str | None = None) -> str:
        """Write one user's memory graph to a web page and open it in the browser.

        Args:
            user_id: Whose memory, e.g. "alice".
            path: Where to write the page; None makes a temporary file.

        Returns:
            The path of the page written.
        """
        return str(viewer.show(self.graph_html(user_id), path))

    def analyze(self, user_id: str) -> GraphAnalysis:
        """Find the user's most important entities (PageRank) and their topics (Louvain).

        Runs two graph algorithms on the user's entity graph (entities linked
        by current facts and by messages that mention both) and saves the
        results on the entities (`pagerank`, `community`). No LLM call. Reads
        the user's whole graph: milliseconds for a personal memory.

        Args:
            user_id: Whose memory, e.g. "alice".

        Returns:
            The entities, most important first, each with its topic number; the
            topics (communities), biggest first; and how clearly the graph splits
            into topics (modularity). Empty for a user without entities.
        """
        return analyze_user(self.client.db, user_id)

    def similar_entities(self, user_id: str, min_similarity: float = 0.8, limit: int = 20) -> list[SimilarPair]:
        """Find the user's entities that sit in similar places in the graph: maybe duplicates.

        FastRP gives each entity a vector describing its neighbours (and theirs);
        pairs of the same type, not linked to each other, with similar vectors
        come back. A hint to check, not proof: two friends who know the same
        people also look alike. No LLM call.

        Args:
            user_id: Whose memory, e.g. "alice".
            min_similarity: Keep pairs at least this similar, -1 to 1, e.g. 0.8.
            limit: The most pairs to return, e.g. 20.

        Returns:
            The pairs, most similar first, each with the neighbours both share.
            Empty if none is similar enough.
        """
        return similar_entities(self.client.db, user_id, min_similarity, limit)

    def duplicates(self, user_id: str) -> list[DuplicatePair]:
        """Return the "maybe the same" pairs waiting for the user's answer.

        Memory merges two entities on its own only when the evidence is clear
        ("Granvia" / "Hotel Granvia" with shared neighbours). When it isn't
        ("sister" next to two named sisters, or "my brother" next to Anna),
        it flags the pair instead; show these to the user and pass the answer
        to settle_duplicate().

        Args:
            user_id: Whose entities, e.g. "alice".

        Returns:
            The pairs, oldest first, each with a few current facts of both.
            Empty if none are waiting.
        """
        return self.client.long_term.resolver.pending(user_id)

    def settle_duplicate(self, user_id: str, pair: DuplicatePair, same: bool) -> EntityMatch | None:
        """Answer a "maybe the same" pair: merge the two, or keep them apart for good.

        Same merges them (a real name is kept over a role word like "sister";
        the other becomes its alias, so it still finds the entity). Different
        is remembered: no automatic rule merges or flags the pair again (only
        the user saying so explicitly, "Bob is Robert", still can).

        Args:
            user_id: Whose entities, e.g. "alice".
            pair: From duplicates().
            same: True if they are one thing, False if two.

        Returns:
            What was done ("merged" with the kept name, or "different"). None
            if the pair no longer exists (e.g. already merged).
        """
        return self.client.long_term.resolver.settle(user_id, pair.a_id, pair.b_id, same)

    def facts(self, user_id: str, about: str | None = None, include_ended: bool = False) -> list[Relation]:
        """Return what memory holds as true (and, if asked, what used to be true).

        Args:
            user_id: Whose memory, e.g. "alice".
            about: Only facts about this entity, e.g. "Anna" or "sister"
                (aliases work); None returns all of the user's facts.
            include_ended: Also facts that changed or were corrected, with
                when they ended and what replaced them.

        Returns:
            Facts like "Anna RECOMMENDED Hotel Granvia", current first. Empty if none.
        """
        if about:
            return self.client.long_term.entities.relations_of(user_id, about, include_ended=include_ended)
        return self.client.long_term.entities.user_facts(user_id, include_ended=include_ended)

    def preferences(self, user_id: str, include_history: bool = False) -> list[Preference]:
        """Return the user's preferences ("dislikes apples"), current only unless asked.

        Args:
            user_id: Whose memory, e.g. "alice".
            include_history: Also preferences that were replaced.

        Returns:
            The preferences. Empty if none.
        """
        prefs = self.client.long_term.preferences
        return prefs.history(user_id) if include_history else prefs.active(user_id)

    def conversation(self, user_id: str, session_id: str) -> list[Message]:
        """Return one conversation's messages in order (empty if it doesn't exist)."""
        return self.client.short_term.get_conversation(user_id, session_id)

    # --- agents ---------------------------------------------------------------

    def tools(
        self, user_id: str, session_id: str, skip_message_ids: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], Callable[[str, str], ToolCall]]:
        """Return memory tools for an LLM with tool calling, and the function that runs them.

        The tools only read memory (search messages, facts about an entity,
        mentions, preferences history, ...). Give `specs` to the LLM; when it
        asks for a tool, call `run(name, arguments_json)` and send back
        `.result`. Keep the ToolCalls for record_turn().

        Args:
            user_id: Whose memory the tools read.
            session_id: The current conversation.
            skip_message_ids: Messages search should not return, e.g. the
                question being answered.

        Returns:
            (specs, run): OpenAI-format tool definitions, and run(name, arguments) -> ToolCall.
            The summary tool (summarize_conversation) needs this memory's LLM;
            without one it is left out of the specs.
        """
        try:
            summarizer = ConversationSummarizer(self.client, self.llm)
        except RuntimeError:  # no LLM given and none set up in the environment
            summarizer = None
        tools = MemoryTools(self.client, session_id, user_id, skip_ids=skip_message_ids or set(), summarizer=summarizer)
        specs = TOOL_SPECS if summarizer else [s for s in TOOL_SPECS if s["function"]["name"] != "summarize_conversation"]
        return specs, tools.call

    def record_turn(
        self, user_id: str, session_id: str, question: Message, reply: str,
        calls: list[ToolCall], started_at: datetime | None = None, success: bool = True,
    ) -> str:
        """Record how a question was answered (reasoning memory), so similar ones reuse it.

        Args:
            user_id: Whose turn.
            session_id: Which conversation.
            question: The saved question (AddResult.messages).
            reply: The answer given, or the error if it failed.
            calls: The ToolCalls from tools()' run function; empty if none.
            started_at: When the turn began; None = now.
            success: False if the turn failed.

        Returns:
            The trace id (for set_feedback).
        """
        return record_turn(self.client, user_id, session_id, question, reply, calls,
                           started_at or datetime.now(timezone.utc), success=success)

    def set_feedback(self, user_id: str, trace_id: str, feedback: str | None) -> bool:
        """Mark an answer right ("up"), wrong ("down"), or clear it (None); see ReasoningMemory.set_feedback."""
        return self.client.reasoning.set_feedback(user_id, trace_id, feedback)

    def agent(self, user_id: str, llm: ChatModel | None = None) -> Agent:
        """Return the ready-made chat agent for one user, using this memory.

        Args:
            user_id: Whose memory, e.g. "alice".
            llm: The chat model; None uses the memory's LLM.

        Returns:
            An Agent: agent.handle_turn(session_id, text) answers and remembers.
        """
        return Agent(self.client, llm or self.llm, user_id=user_id, ontology=self._ontology)

    # --- delete ---------------------------------------------------------------

    def delete_session(self, user_id: str, session_id: str) -> None:
        """Delete one conversation: its messages, summary and reasoning traces.

        Facts and preferences learned from it stay (preferences lose the quote
        of the user's words). Limit: tool results recorded with answers in
        OTHER conversations may still quote it; forget() removes everything.

        Args:
            user_id: Whose conversation, e.g. "alice".
            session_id: Which one, e.g. "chat-1".
        """
        self.client.short_term.delete_conversation(user_id, session_id)
        self.client.reasoning.delete_session_traces(user_id, session_id)

    def forget(self, user_id: str) -> None:
        """Delete everything of one user: conversations, facts, preferences, traces. Can't be undone."""
        self.client.delete_user(user_id)

    def close(self) -> None:
        """Close the memory file (also done automatically at exit)."""
        self.client.close()

    def __enter__(self) -> Memory:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
