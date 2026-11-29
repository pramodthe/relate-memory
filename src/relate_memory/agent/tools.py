"""What runs when the LLM calls a memory tool.

The LLM never touches the database. It only says "call search_memory with
query='sister hotel'"; our code runs the fixed Cypher and sends back text.
The tools only READ memory, except that summarize_conversation saves the
summary it makes, so the next request can reuse it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from relate_memory.ingestion import ConversationSummarizer
from relate_memory.ingestion.summarizer import NOTHING_YET
from relate_memory.providers.llm import LLMError
from relate_memory.memory import MemoryClient, Message, Relation, out_of_date_note


@dataclass
class ToolCall:
    """One tool call, with what reasoning memory records about it (see MemoryTools.call)."""

    name: str
    arguments: str  # JSON text, exactly as the LLM wrote it
    result: str  # what our code sent back
    step: int = 1  # which round of the tool loop (calls asked for together share a step)
    duration_ms: int = 0
    touched: list[str] = field(default_factory=list)  # entity names the call used
    found: bool = False  # False if the tool ran but found nothing ("No known facts...")
    useful: bool = False  # True if it led to the answer (see mark_useful)
    used_facts: list[str] = field(default_factory=list)  # ids of the facts it returned or relied on

    @property
    def status(self) -> str:
        """Return "error" if the tool reported an error, else "success"."""
        return "error" if self.result.startswith("Error:") else "success"


class MemoryTools:
    """Runs the tools for one conversation (session_id) of one user (user_id)."""

    def __init__(
        self,
        memory: MemoryClient,
        session_id: str,
        user_id: str,
        skip_ids: set[str] | None = None,
        summarizer: ConversationSummarizer | None = None,
    ) -> None:
        self._memory = memory
        self._session_id = session_id
        self._user_id = user_id
        # Messages never to return, e.g. the question being answered right now
        # (it is already saved, so a search would find it).
        self._skip_ids = skip_ids or set()
        # Summaries need an LLM; without a summarizer the tool says so.
        self._summarizer = summarizer
        # What the last tool call used and whether it found anything; reasoning
        # memory records them (TOUCHED entities, USED_FACT facts, and `found`
        # on the ToolCall). Reset by run() before each call.
        self.last_touched: list[str] = []
        self.last_facts: list[str] = []  # ids of the facts it returned or relied on
        self.last_found = False
        self._handlers: dict[str, Callable[..., str]] = {
            "search_memory": self.search_memory,
            "summarize_conversation": self.summarize_conversation,
            "get_entity_mentions": self.get_entity_mentions,
            "get_entity_relations": self.get_entity_relations,
            "find_entities": self.find_entities,
            "get_preference_history": self.get_preference_history,
        }

    def run(self, name: str, arguments: str) -> str:
        """Run a tool call from the LLM. Errors go back to the LLM as text, so it can recover."""
        self.last_touched = []
        self.last_facts = []
        self.last_found = False
        handler = self._handlers.get(name)
        if handler is None:
            return f"Error: there is no tool called {name!r}."
        try:
            parsed = json.loads(arguments or "{}")
        except json.JSONDecodeError as error:
            return f"Error: bad arguments for {name}: {error}"
        if not isinstance(parsed, dict):
            return f"Error: bad arguments for {name}: expected a JSON object"
        try:
            return handler(**parsed)
        except TypeError as error:  # missing or unknown arguments
            return f"Error: bad arguments for {name}: {error}"
        except Exception as error:  # noqa: BLE001 - a wrong value or a database error: the LLM can try again
            return f"Error: {name} failed: {error}"

    def call(self, name: str, arguments: str, step: int = 1) -> ToolCall:
        """Run a tool call and return it with everything reasoning memory records.

        Use this instead of run() when the turn will be recorded (record_turn
        in agent.py): it times the call and keeps which entities and facts it
        used and whether it found anything.

        Args:
            name: The tool, e.g. "search_memory".
            arguments: Its arguments as JSON text, exactly as the LLM wrote them.
            step: Which round of the tool loop it belongs to, 1 for the first.

        Returns:
            The ToolCall; its `result` is the text to send back to the LLM.
        """
        start = time.perf_counter()
        result = self.run(name, arguments)
        return ToolCall(
            name, arguments, result, step=step, duration_ms=round((time.perf_counter() - start) * 1000),
            touched=list(self.last_touched), found=self.last_found, used_facts=list(self.last_facts),
        )

    # --- the tools --------------------------------------------------------------

    def search_memory(self, query: str, all_sessions: bool = False) -> str:
        """Search past messages by meaning (vector search), each with its neighbours.

        Searches this conversation unless all_sessions is true, then all of
        this user's past conversations and saved sources (notes, documents,
        emails; never other users'). Each hit comes with the message before and after
        it, so a reply like "Yes, that one" arrives with its question.

        Args:
            query: What to look for, in a few words, e.g. "sister hotel".
            all_sessions: Search all of this user's conversations and sources, not just this one.

        Returns:
            One message per line, "[date | session #position] role: text" (for a note
            or email, its name instead of the role, e.g. `note "Kyoto trip"`), grouped by
            session and in conversation order. A message that states a fact
            the user later changed or corrected ends with "[out of date: ...]".
            Or "No matching messages."
        """
        session = None if all_sessions else self._session_id
        results = self._memory.short_term.search(self._user_id, query, session_id=session, limit=5)
        # Hits and their neighbours overlap, so keep each message once,
        # then order by session and position so each conversation reads in order.
        found: dict[str, tuple[str, Message]] = {}
        for r in results:
            for m in (r.before, r.message, r.after):
                if m is not None and m.id not in self._skip_ids:
                    found[m.id] = (r.session_id, m)
        if not found:
            return "No matching messages."
        # What the found messages talk about (one hop along MENTIONS), and the
        # facts they stated (one hop along STATES).
        entities = self._memory.long_term.entities
        self.last_touched = [e.name for e in entities.entities_in(list(found))]
        self.last_facts = [f.id for f in entities.facts_stated_in(list(found))]
        self.last_found = True
        ordered = sorted(found.values(), key=lambda item: (item[0], item[1].position))
        ended = entities.ended_facts_stated_in(list(found))
        who = self._memory.sources.labels(self._user_id, [session for session, _ in ordered])
        return "\n".join(
            f"[{_date(m)}{session} #{m.position}] {who.get(session, m.role)}: {m.content}"
            + out_of_date_note(ended.get(m.id, []))
            for session, m in ordered
        )

    def summarize_conversation(self) -> str:
        """Summarize this whole conversation: what was discussed, decided and left open.

        For questions about the conversation as a whole ("what have we talked
        about?", "where did we leave off?"), which search can't answer. Made
        on demand and saved, so asking again with no new messages costs
        nothing. Works for conversations of any length (see
        ingestion/summarizer.py). The question being answered right now is
        left out.

        Returns:
            The summary as plain text, a note that there's nothing to
            summarize yet, or an error message if the LLM call fails or one
            message is too long to read in one call.
        """
        if self._summarizer is None:
            return "Summaries are not available."
        try:
            summary = self._summarizer.summarize(self._user_id, self._session_id, exclude_ids=self._skip_ids)
        except (LLMError, ValueError) as error:  # LLM unreachable, or one message too long
            return f"Error: could not make a summary right now ({error})."
        self.last_found = summary != NOTHING_YET
        return summary

    def get_entity_mentions(self, name: str) -> str:
        """Every message, in any conversation, that mentions one entity.

        Follows (:Message)-[:MENTIONS]->(:Entity) backwards. More exact than
        search_memory when the name is known. A merged-away name ("Granvia")
        still works: it leads to the entity it was merged into.

        Args:
            name: The entity's name, e.g. "Hotel Granvia" or "sister".

        Returns:
            One message per line, oldest first, "[date | session #position] role: text"
            (a note or email named instead of the role),
            with "[out of date: ...]" after a message whose facts have since
            ended. Or a hint to use find_entities if no message mentions that name.
        """
        mentions = [(s, m) for s, m in self._memory.long_term.entities.mentions_of(self._user_id, name) if m.id not in self._skip_ids]
        if not mentions:
            return f"No messages mention {name!r}. Try find_entities for the exact name."
        entities = self._memory.long_term.entities
        ids = [m.id for _, m in mentions]
        # The entity asked about, and every entity the returned messages name:
        # the answer may use one of those ("Hotel Granvia" in a message about Anna).
        self.last_touched = list(dict.fromkeys([name] + [e.name for e in entities.entities_in(ids)]))
        self.last_found = True
        self.last_facts = [f.id for f in entities.facts_stated_in(ids)]
        ended = entities.ended_facts_stated_in(ids)
        who = self._memory.sources.labels(self._user_id, [session for session, _ in mentions])
        return "\n".join(
            f"[{_date(m)}{session} #{m.position}] {who.get(session, m.role)}: {m.content}"
            + out_of_date_note(ended.get(m.id, []))
            for session, m in mentions
        )

    def get_entity_relations(self, name: str) -> str:
        """Known facts about one entity, in either direction: one hop in the graph.

        Current facts first. Facts the user changed or corrected are listed
        after them as history ("no longer true"), so questions like "where
        did I live before?" can be answered, and an old message saying
        otherwise can be recognized as out of date.

        Calling it again on a name in the results follows the chain one more
        hop (sister -> hotel -> station); that is how the LLM answers
        multi-hop questions with fixed queries.

        Args:
            name: The entity's name, e.g. "sister" or "user".

        Returns:
            The current facts, one per line, "source TYPE target  (you said
            2x, assistant said 1x)": who stated it and how often ("you" is
            the user and their own notes, "sources" someone else's email or
            document), what the user said first, with ", since DATE". Then,
            if any, "No longer true:" and the ended facts, each "(from DATE
            until it changed on DATE, now: new fact)" or "(corrected on
            DATE: it was never true)". Or a hint to use find_entities if
            nothing is known.
        """
        relations = self._memory.long_term.entities.relations_of(self._user_id, name, include_ended=True)
        if not relations:
            return f"No known facts about {name!r}. Try find_entities for the exact name."
        # The entity asked about, and the ones its current facts lead to
        # (what the answer can use: "sister" -> Hotel Granvia).
        current_facts = [r for r in relations if r.valid_until is None]
        self.last_touched = list(dict.fromkeys([name] + [n for r in current_facts for n in (r.source, r.target)]))
        self.last_found = True
        self.last_facts = [r.id for r in relations if r.id]
        current = [f"{r}  ({_who_said(r)})" for r in relations if r.valid_until is None]
        ended = [f"{r}  ({_how_it_ended(r)})" for r in relations if r.valid_until is not None]
        lines = current or ["(no current facts)"]
        if ended:
            lines += ["No longer true:", *ended]
        return "\n".join(lines)

    def find_entities(self, query: str) -> str:
        """Find entities by a word in their name (full-text index), with their main facts.

        Used to get the exact name for the other tools, or to see which one
        the user means when several could fit (e.g. two museums). Never loads
        every entity: the index returns only the matches.

        Args:
            query: One or a few words, e.g. "museum" or "Granvia".

        Returns:
            Up to 10 matches, one per line, "Name (type): fact; fact".
            Or a message saying nothing matches.
        """
        found = self._memory.long_term.entities.search(self._user_id, query, limit=10)
        if not found:
            return f"No person, place or thing in memory matches {query!r}."
        self.last_touched, self.last_found = [e.name for e in found], True
        self.last_facts = [fact_id for e in found for fact_id in e.fact_ids]
        return "\n".join(
            f"{e.name} ({e.type.lower()})" + (f": {'; '.join(e.facts)}" if e.facts else "") for e in found
        )

    def get_preference_history(self, category: str | None = None) -> str:
        """The user's preferences over time, including ones they changed their mind about.

        The current ones are already in the prompt (<user_preferences>), so
        this is for questions about the past ("did I use to like...?").

        Args:
            category: Optional, e.g. "food". Leave out for all categories.

        Returns:
            One preference per line, oldest first:
            "[category] preference  (from ... to ..., replaced by: ...)" for old ones,
            "[category] preference  (from ..., still current)" for current ones.
            Or "No preferences recorded."
        """
        history = self._memory.long_term.preferences.history(self._user_id)
        if category:
            history = [p for p in history if p.category == category.lower()]
        if not history:
            return "No preferences recorded" + (f" in {category!r}." if category else ".")
        self.last_found = True
        lines = []
        for p in history:
            when = f"from {p.valid_from:%Y-%m-%d %H:%M}" if p.valid_from else ""
            if p.valid_until:
                lines.append(f"[{p.category}] {p.preference}  ({when} to {p.valid_until:%Y-%m-%d %H:%M}, "
                             f"replaced by: {p.replaced_by})")
            else:
                lines.append(f"[{p.category}] {p.preference}  ({when}, still current)")
        return "\n".join(lines)


def _who_said(relation: Relation) -> str:
    """Say who stated a fact, how often and since when, e.g. "you said 1x, since 2023-07-11"."""
    parts = []
    if relation.user_support:
        parts.append(f"you said {relation.user_support}x")
    if relation.assistant_support:
        parts.append(f"assistant said {relation.assistant_support}x")
    # The rest came from sources someone else wrote (the user's own notes count as "you").
    if others := relation.support - relation.user_support - relation.assistant_support:
        parts.append(f"sources said {others}x")
    text = ", ".join(parts) or f"said {relation.support}x"
    return text + (f", since {relation.valid_from:%Y-%m-%d}" if relation.valid_from else "")


def _how_it_ended(relation: Relation) -> str:
    """Say how an ended fact ended, e.g. "corrected on 2026-11-27: it was never true"."""
    when = f" on {relation.valid_until:%Y-%m-%d}" if relation.valid_until else ""
    since = f"from {relation.valid_from:%Y-%m-%d} " if relation.valid_from else ""
    if relation.ended == "corrected":
        text = f"corrected{when}: it was never true"
    else:
        text = f"{since}until it changed{when}"
    return text + (f", now: {relation.replaced_by}" if relation.replaced_by else "")


def _date(message: Message) -> str:
    """Write when a message was written, e.g. "2023-03-15 | " ("" if unknown)."""
    return f"{message.created_at:%Y-%m-%d} | " if message.created_at else ""
