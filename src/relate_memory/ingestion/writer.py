"""After a turn: turn the new messages into long-term memory.

For each saved message (the user's and the reply):
  1. gather a small slice of context, never the whole graph
  2. one extraction LLM call -> entities, relations, preferences (as JSON)
  3. store them: entities first (relations need both ends to exist), then
     relations, then end the facts the user changed or corrected, then
     preferences (the last two only from the user's own words)
Then, once per turn:
  4. look for duplicate entities. Their evidence is shared neighbours, so this
     has to run after the facts are stored, not before.

This is a fixed sequence of steps, not an agent: the extraction LLM gets one
prompt and answers once, without tools. Our code does all the lookups.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from relate_memory.providers.llm import LLM
from relate_memory.memory import (
    EndedFact, Entity, EntityMatch, EntitySearchResult, MemoryClient, Message, Preference, PreferenceChange, Relation,
    Source,
)
from relate_memory.ontology import Ontology

from .extractor import EntityExtractor, Extraction


@dataclass
class MemoryUpdate:
    """What one turn added to long-term memory."""

    entities: list[Entity] = field(default_factory=list)  # found in the turn's messages
    relations: list[Relation] = field(default_factory=list)  # facts found in them
    preference_changes: list[PreferenceChange] = field(default_factory=list)  # from the user's message
    entity_matches: list[EntityMatch] = field(default_factory=list)  # duplicates merged or flagged
    errors: list[str] = field(default_factory=list)  # messages whose extraction failed, and why
    dropped: list[Relation] = field(default_factory=list)  # facts the ontology doesn't allow, not stored
    unsupported: list[str] = field(default_factory=list)  # what had no words of the message behind it, not stored
    ended_facts: list[EndedFact] = field(default_factory=list)  # facts the user changed or corrected


class MemoryWriter:
    def __init__(
        self,
        memory: MemoryClient,
        llm: LLM,
        user_id: str,
        context_messages: int = 2,
        context_tokens: int = 100,
        entity_window: int = 20,
        candidates: int = 8,
        ontology: Ontology | None = None,
        value_facts: bool | None = None,
    ) -> None:
        self.memory = memory
        # Extraction follows the ontology (ontology/personal.yaml unless another is given).
        # Value facts are experimental and off unless the memory's config turns them on.
        if value_facts is None:
            value_facts = memory.config.value_facts
        self.extractor = EntityExtractor(llm, ontology, value_facts=value_facts)
        self.user_id = user_id
        # How much context each extraction call gets (see _context):
        self.context_messages = context_messages  # earlier messages shown as text
        self.context_tokens = context_tokens  # max tokens kept from each of them
        self.entity_window = entity_window  # earlier messages whose entities are listed
        self.candidates = candidates  # entities from any session, found by word match

    def write(self, session_id: str, messages: list[Message]) -> MemoryUpdate:
        """Turn a turn's saved messages into long-term memory.

        For each message:
        1. Gather a small slice of context (never the whole graph): the last
           few messages of this session, their entities, entities from any
           session that share a word with the message, and, for the user's
           messages, their current preferences.
        2. One extraction LLM call returns entities, relations and preferences.
        3. Store them: entities first (a fact needs both ends to exist), then
           facts, then preferences (only from the user's own messages). A
           user's message can also end facts it changes or corrects, and,
           with value facts on, store values (a new one ends the old one).
        Then, once: resolve duplicate entities, using the facts just stored as
        evidence.

        Each message costs one LLM call, so a normal turn (question + reply) costs two.

        Args:
            session_id: The conversation the messages belong to, e.g. "chat".
            messages: The messages to learn from, already saved, e.g.
                [user_message, reply_message] from the agent.

        Returns:
            A MemoryUpdate: the entities linked, facts stored, preference
            changes, and duplicates merged or flagged during this call. If the
            LLM call fails for a message, that message is skipped and the
            reason is added to `errors`; the other messages still count.
        """
        update = MemoryUpdate()
        entities = self.memory.long_term.entities
        # A source's parts (a note, an email) say so to the extractor, and whose words they are.
        source = self.memory.sources.of_session(self.user_id, session_id)
        for message in messages:
            found = self._extract(session_id, message, update.errors, source)
            if found is None:  # the LLM call failed (noted in update.errors)
                continue
            update.entities += entities.add_mentions(message.id, found.entities)
            stored = entities.add_relations(message.id, found.relations, self.extractor.ontology.symmetric_types())
            update.relations += stored
            update.dropped += found.dropped
            update.unsupported += found.unsupported
            # Times, dates, amounts, numbers: a new value of the user's ends
            # the old one (the meeting moved to 4:30 PM); the assistant's never does.
            values, ended_values = entities.add_values(
                message.id, found.values, end_old=message.role == "user",
                single_valued=self.extractor.ontology.single_valued_value_types(),
            )
            update.relations += values
            update.ended_facts += ended_values
            if message.role == "user":
                # Only the user can end a fact; the assistant's words never do.
                ontology = self.extractor.ontology
                update.ended_facts += entities.end_facts(
                    message.id, found.ended, stored, ontology.single_valued_types(), ontology.symmetric_types(),
                )
                for p in found.preferences:
                    update.preference_changes.append(self.memory.long_term.preferences.add(
                        self.user_id, p.category, p.preference, context=p.context,
                        confidence=p.confidence, replaces=p.replaces, message_id=message.id,
                        evidence=p.evidence,
                    ))
        update.entity_matches = self.memory.long_term.resolver.resolve_duplicates(
            self.user_id, symmetric=self.extractor.ontology.symmetric_types()
        )
        # Endings planned for a day that has now come (or just passed while nothing was learned).
        self.memory.long_term.entities.settle_endings(self.user_id)
        return update

    # --- one extraction call ----------------------------------------------------

    def _extract(self, session_id: str, message: Message, errors: list[str], source: Source | None = None) -> Extraction | None:
        """Extract one message; None (and the reason added to `errors`) if the LLM call fails.

        The reply was already given and saved, so a failed extraction only
        means this message adds nothing to long-term memory; the turn goes on.
        The memory reads come first and are not caught: a database error is a
        bug to see, not a failed extraction.
        """
        earlier, known = self._context(session_id, message)
        candidates = self._candidates(message)
        preferences = self._current_preferences(message)
        facts = self._current_facts(message, candidates, known)
        try:
            return self.extractor.extract(
                message.content,
                role=message.role,
                earlier=earlier,
                known=known,
                preferences=preferences,
                candidates=candidates,
                facts=facts,
                written_at=message.created_at,
                source=source,
            )
        except Exception as error:  # noqa: BLE001 - any LLM client's error (LLMError or a custom client's own)
            errors.append(f"{message.role} message: {error}")
            return None

    def _current_facts(
        self, message: Message, candidates: list[EntitySearchResult], known: list[Entity]
    ) -> list[Relation]:
        """The current facts about the entities this message may be about, so
        the extractor can say which one it changes or corrects. Only the
        user's own messages can end facts, so only they need them."""
        if message.role != "user":
            return []
        # The user's own facts too: "I moved to Osaka" ends "user RESIDES_AT Tokyo"
        # without naming Tokyo, so no name in the message would find that fact.
        names = list(dict.fromkeys([c.name for c in candidates] + [e.name for e in known] + ["user"]))
        return self.memory.long_term.entities.current_facts(self.user_id, names)

    def _context(self, session_id: str, message: Message) -> tuple[list[Message], list[Entity]]:
        """Recent context from this session, in two windows of different sizes:

        - earlier: the last few messages as TEXT, to explain "it" / "there".
          Text is expensive, so few messages, and only the END of each
          (a pronoun usually points at the last thing said).
        - known: the ENTITIES of a longer window, to reuse exact names
          ("the Granvia" -> "Hotel Granvia"). A name is a few tokens, so this
          can reach much further back.
        """
        window = max(self.context_messages, self.entity_window)
        # The messages just before this one, not the session's last ones: when
        # many messages are saved at once, later ones are already there.
        before = self.memory.short_term.get_before(self.user_id, session_id, message.position, window)
        earlier = [
            replace(m, content=self.memory.tokens.keep_last(m.content, self.context_tokens))
            for m in before[-self.context_messages:]
        ] if self.context_messages > 0 else []
        known = self.memory.long_term.entities.entities_in([m.id for m in before[-self.entity_window:]])
        return earlier, known

    def _candidates(self, message: Message) -> list[EntitySearchResult]:
        """Entities from ANY conversation that share a word with this message,
        so "the Granvia" in a new session can reuse "Hotel Granvia"."""
        return self.memory.long_term.entities.search(self.user_id, message.content, limit=self.candidates)

    def _current_preferences(self, message: Message) -> list[Preference]:
        """The user's current preferences, so the extractor can say which one a
        new preference replaces. Only the user's own messages need them."""
        return self.memory.long_term.preferences.active(self.user_id) if message.role == "user" else []
