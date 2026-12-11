"""Entities and the facts between them: store, read, search.

    (:Message)-[:MENTIONS]->(:Entity {user_id, name, type})
    (:Entity)-[:SUBJECT_OF]->(:Fact {type: "RECOMMENDED"})-[:OBJECT]->(:Entity)
    (:Message)-[:STATES]->(:Fact)        which messages said it
    (:Fact)-[:SUPERSEDED_BY]->(:Fact)    what replaced it

A fact is a node so other things can link to it (see entities_cypher.py).

Entities belong to one user: each user has their own "Anna", their own
"Kyoto", their own "user". Within a user, an entity is stored once and
connects every message that mentions it, across all their sessions. No
relationship ever links two users' entities, so each user's memory is its
own island in the graph. A merged-away duplicate points -[:MERGED_INTO]->
the entity it became; lookups here follow that link.

Not here:
- finding entities in text: an LLM does that, outside the memory package (ingestion/)
- finding and merging duplicates: resolution.py
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from relate_memory.graph import Database
from relate_memory.text.words import STOPWORDS
from relate_memory.text.words import words as text_words

from . import entities_cypher as cypher
from .conversations import Message, message_from_row

# The full-text search must name a limit. It ranks only this user's entities,
# and this is far above any real count, so every match is kept, then merged
# names are folded into their entity and the best $limit are returned.
FULLTEXT_CANDIDATES = 100_000


@dataclass
class Entity:
    name: str  # as first written, e.g. "Hotel Granvia"
    type: str  # PERSON, ORGANIZATION, LOCATION, EVENT or OBJECT
    id: str | None = None  # set once it is saved in the graph
    aliases: list[str] = field(default_factory=list)  # other words for it, e.g. ["sister"] for Anna


@dataclass
class Relation:
    """A fact between two entities: source TYPE target, e.g. "Anna RECOMMENDED Hotel Granvia".

    The same class is used for a fact the extraction found (only source,
    type, target, confidence) and for a stored one (with its id, counts and
    validity).
    """

    source: str  # entity name, e.g. "sister"
    type: str  # UPPER_SNAKE, e.g. "RECOMMENDED"
    target: str  # entity name, e.g. "Hotel Granvia"
    confidence: float = 1.0  # how sure the extractor was, 0..1
    support: int = 1  # how many messages have said this (user, assistant and sources)
    user_support: int = 0  # how many of them were the user's
    assistant_support: int = 0  # how many were the assistant's
    valid_from: datetime | None = None  # when it became current
    valid_until: datetime | None = None  # when it ended; None = still current
    ended: str | None = None  # "changed" or "corrected", once it has ended
    replaced_by: str | None = None  # the fact that took its place, e.g. "Tokyo LOCATED_IN Japan"
    id: str | None = None  # the stored Fact node's id
    value_kind: str | None = None  # set for a value fact: "datetime", "date", "amount" or "number"
    unit: str | None = None  # a value fact's unit, e.g. "USD" or "engineer"
    evidence: str | None = None  # the message's words that state it, e.g. "my sister recommended the Granvia"

    def __str__(self) -> str:
        return f"{self.source} {self.type} {self.target}"


@dataclass
class ValueFact:
    """A fact whose object is a value, not an entity: "meeting SCHEDULED_AT 2024-03-22 16:30".

    `value` is typed (datetime, date or float) for comparing and computing;
    `value_text` is its normal written form, used to show it and to tell two
    values apart.
    """

    source: str  # the subject entity's name, e.g. "meeting with Professor Danielle"
    type: str  # a value type from the ontology, e.g. "SCHEDULED_AT"
    kind: str  # "datetime", "date", "amount" or "number"
    value: Any  # e.g. datetime(2024, 3, 22, 16, 30), date(2024, 4, 22), 5500.0
    value_text: str  # e.g. "2024-03-22 16:30", "2024-04-22", "5500 USD", "5 engineer"
    unit: str | None = None  # amount: currency code ("USD"); number: what is counted ("engineer")
    confidence: float = 1.0
    evidence: str | None = None  # the message's words that state it, e.g. "moved it to 4:30"


@dataclass
class EndedFact:
    """A fact a message says is no longer true, or never was.

    `correction` tells the two apart: True for "Tokyo isn't in the USA" (it
    was never true, the user misspoke), False for "Ben left Acme" (it was
    true until now).
    """

    fact: Relation  # e.g. Relation("Tokyo", "LOCATED_IN", "USA")
    correction: bool = False
    replaced_by: Relation | None = None  # the new fact, if the message gave one


@dataclass
class EntitySearchResult:
    """An entity found by EntityMemory.search(), with a few facts to tell it apart."""

    name: str
    type: str
    facts: list[str]  # its best-supported current facts, e.g. "Anna RECOMMENDED Hotel Granvia"
    score: float  # full-text relevance; only meaningful to rank results of one search
    fact_ids: list[str] = field(default_factory=list)  # the ids of those facts, same order



def normalize_relation_type(name: str) -> str:
    """'recommended', 'Located in', 'near-by' -> 'RECOMMENDED', 'LOCATED_IN', 'NEAR_BY'.

    The LLM invents relation names, so the same idea arrives spelled several
    ways. One spelling per idea keeps the graph queryable.
    """
    name = re.sub(r"[^A-Za-z0-9]+", "_", name.strip())
    return name.strip("_").upper()


def _to_entity(row: dict[str, Any]) -> Entity:
    return Entity(id=row["id"], name=row["name"], type=row["type"])


def _to_relation(row: dict[str, Any]) -> Relation:
    return Relation(
        source=row["source"],
        type=row["type"],
        target=row["target"],
        confidence=row["confidence"],
        support=row["support"],
        user_support=row.get("user_support") or 0,
        assistant_support=row.get("assistant_support") or 0,
        valid_from=row.get("valid_from"),
        valid_until=row.get("valid_until"),
        ended=row.get("ended"),
        replaced_by=row.get("replaced_by"),
        id=row.get("id"),
        value_kind=row.get("value_kind"),
        unit=row.get("unit"),
    )


class EntityMemory:
    def __init__(self, db: Database) -> None:
        self._db = db

    # --- write ----------------------------------------------------------------

    def add_mentions(self, message_id: str, entities: list[Entity]) -> list[Entity]:
        """Link a message to the entities it talks about, creating the new ones.

        Writes (:Message)-[:MENTIONS]->(:Entity). The entities belong to the
        owner of the message, found through the graph
        (User -> Conversation -> Message), so the caller can't file them
        under the wrong user. Whether an entity already exists is decided by
        the graph (MERGE on the user and the key: the name, lowercased and
        trimmed), so "Hotel Granvia" and "hotel granvia " are one node. A new
        node keeps the first spelling and type it was seen with. If the name
        was merged away ("Granvia" -[:MERGED_INTO]-> "Hotel Granvia"), the
        message is linked to the entity it was merged into.

        Args:
            message_id: The saved message, e.g. the id from short_term.add_message().
            entities: What the extractor found, e.g. [Entity("Hotel Granvia", "LOCATION")].

        Returns:
            The entities the message is now linked to, each once, with their ids
            and stored names (so "Granvia" comes back as "Hotel Granvia").
            An empty list if `entities` is empty.
        """
        if not entities:
            return []
        rows = self._db.run(
            cypher.ADD_MENTIONS,
            message_id=message_id,
            entities=[{"name": e.name, "type": e.type, "aliases": e.aliases} for e in entities],
        )
        return [_to_entity(row) for row in rows]

    def add_relations(
        self, message_id: str, relations: list[Relation], symmetric: set[str] | frozenset[str] = frozenset(),
    ) -> list[Relation]:
        """Store facts between entities, as said in this message.

        Writes (:Entity)-[:SUBJECT_OF]->(:Fact {type: "RECOMMENDED"})-[:OBJECT]->(:Entity)
        and links the message to it: (:Message)-[:STATES]->(:Fact). The
        type is cleaned first ("recommended", "Recommended by" ->
        "RECOMMENDED", "RECOMMENDED_BY"). A fact is stored once: saying it
        again in another message raises its `support` (the same message
        twice counts once), and its confidence becomes the highest seen.
        Who said it is counted too (`user_support`, `assistant_support`,
        from the message's role), so the agent's own words never pass for
        the user's. Facts follow merges, so a fact about "Granvia" lands on
        "Hotel Granvia". A fact of a symmetric type is stored once whichever
        way it is said ("Anna SIBLING_OF user" = "user SIBLING_OF Anna").

        Call add_mentions first: a fact whose two entities don't both exist is
        quietly skipped, and so is a fact from an entity to itself.

        Args:
            message_id: The message that states the facts (linked as evidence, STATES).
            relations: e.g. [Relation("sister", "RECOMMENDED", "Hotel Granvia", confidence=0.9)].
            symmetric: Relation types whose direction doesn't matter, e.g. {"SIBLING_OF"}.

        Returns:
            The facts that were stored (a symmetric one in the direction it
            was first stored), with their ids and support so far.
            Skipped facts are not in the list.
        """
        cleaned, said = [], set()
        for r in relations:
            kind = normalize_relation_type(r.type)
            if not kind:
                continue
            ends = (r.source.strip().lower(), r.target.strip().lower())
            if kind in symmetric and (kind, ends[1], ends[0]) in said:
                continue  # the same symmetric fact, said the other way round in this message
            said.add((kind, *ends))
            cleaned.append({"source": r.source, "type": kind, "target": r.target, "confidence": r.confidence,
                            "evidence": r.evidence, "symmetric": kind in symmetric,
                            "valid_from": r.valid_from.isoformat() if r.valid_from else None})
        if not cleaned:
            return []
        rows = self._db.run(cypher.ADD_FACTS, message_id=message_id, relations=cleaned)
        return [_to_relation(row) for row in rows]

    def add_values(
        self, message_id: str, values: list[ValueFact], end_old: bool, single_valued: set[str] | frozenset[str]
    ) -> tuple[list[Relation], list[EndedFact]]:
        """Store value facts stated in this message, and end the values they replace.

        Writes (:Entity)-[:SUBJECT_OF]->(:Fact {type, value, unit}) (no object
        entity) and links the message to it, counted like other facts. With
        `end_old`, a new value of a single-valued type ends the subject's
        other current value of the same type and unit, as a change: "the
        meeting moved to 4:30 PM" ends 3:00 PM and links it SUPERSEDED_BY the
        new one. Call add_mentions first: a value whose subject doesn't exist
        is quietly skipped.

        Args:
            message_id: The message that states the values.
            values: e.g. [ValueFact("meeting with Danielle", "SCHEDULED_AT", "datetime",
                datetime(2024, 3, 22, 16, 30), "2024-03-22 16:30")].
            end_old: True for the user's own messages; the assistant's words never end a value.
            single_valued: Value types with one current value at a time, e.g. {"SCHEDULED_AT"}.

        Returns:
            The value facts stored (as Relations, target = the value text), and
            the old values that ended. Both empty if nothing was stored.
        """
        if not values:
            return [], []
        rows = self._db.run(cypher.ADD_VALUE_FACTS, message_id=message_id, values=[
            {"source": v.source, "type": v.type, "kind": v.kind, "value": v.value, "value_text": v.value_text, "evidence": v.evidence,
             "unit": v.unit, "confidence": v.confidence}
            for v in values
        ])
        stored = [_to_relation(row) for row in rows]
        ids = [r.id for r in stored if r.type in single_valued and r.id]
        ended_rows = self._db.run(cypher.END_OLD_VALUES, message_id=message_id, ids=ids) if end_old and ids else []
        ended = [
            EndedFact(fact=_to_relation(r), correction=False, replaced_by=_parse_fact(r["replaced_by"]))
            for r in ended_rows
        ]
        return stored, ended

    def delete_unmentioned(self, user_id: str) -> int:
        """Remove a user's entities that no message mentions any more, with their facts.

        Deleting a conversation removes its messages but leaves its entities
        (they are long-term), so this cleans up the orphans. A merged-away
        entity is kept while it points -[:MERGED_INTO]-> another one, so its
        old name keeps redirecting. Other users' entities are never touched.

        Args:
            user_id: Whose entities, e.g. "default".

        Returns:
            How many entities were deleted.
        """
        return self._db.run(cypher.DELETE_UNMENTIONED_ENTITIES, user_id=user_id)[0]["deleted"]

    # --- read -----------------------------------------------------------------

    def entities_in(self, message_ids: list[str]) -> list[Entity]:
        """The entities a set of messages mention, each once.

        One hop from each message: (:Message)-[:MENTIONS]->(:Entity). The
        extractor uses it to list the entities of the last messages in a
        session, so "the Granvia" can reuse the exact name "Hotel Granvia".

        Args:
            message_ids: e.g. the ids of the last 20 messages of a session.

        Returns:
            The entities, sorted by name. Empty if no ids are given.
        """
        if not message_ids:
            return []
        rows = self._db.run(cypher.GET_MESSAGE_ENTITIES, message_ids=message_ids)
        return [_to_entity(row) for row in rows]

    def mentions_of(self, user_id: str, name: str) -> list[tuple[str, Message]]:
        """Every message, in any session, that mentions one entity.

        One hop backwards: (:Message)-[:MENTIONS]->(:Entity {name}). This is
        what short-term memory can't do on its own: go from a thing to every
        conversation it came up in. The name is matched like add_mentions
        does (lowercased, trimmed), and a merged-away name leads to the
        entity it was merged into.

        Args:
            user_id: Whose entity, e.g. "default". Other users' entities are never found.
            name: e.g. "Hotel Granvia" or "granvia" (both find the same entity).

        Returns:
            (session_id, message) pairs, oldest first. Empty if no entity has
            that name. Not limited: an entity mentioned very often returns a lot.
        """
        rows = self._db.run(cypher.GET_ENTITY_MENTIONS, user_id=user_id, name=name)
        return [(row["session_id"], message_from_row(row)) for row in rows]

    def relations_of(self, user_id: str, name: str, include_ended: bool = False) -> list[Relation]:
        """Every current fact involving one entity, in either direction.

        Two hops in the graph, entity -> Fact -> other entity, so both "Anna
        RECOMMENDED Hotel Granvia" and "user BOOKED Hotel Granvia" come back
        for "Hotel Granvia". Calling it again on a name from the results
        follows the chain one more hop. A merged-away name leads to the
        entity it was merged into.

        Args:
            user_id: Whose entity, e.g. "default".
            name: e.g. "Anna" or "user".
            include_ended: Also return facts that ended (changed or
                corrected), after the current ones, newest first.

        Returns:
            The facts with their real direction: current ones first, what the
            user said before what only the assistant said, then most often
            said. Empty if nothing is known. Not limited: a hub like "user"
            can return a lot.
        """
        rows = self._db.run(cypher.GET_FACTS_OF, user_id=user_id, name=name, include_ended=include_ended)
        return [_to_relation(row) for row in rows]

    def user_facts(self, user_id: str, include_ended: bool = False, limit: int = 200) -> list[Relation]:
        """Return all of one user's facts, about any entity.

        Args:
            user_id: Whose facts, e.g. "alice".
            include_ended: Also return facts that ended (changed or corrected),
                with `valid_until`, `ended` and `replaced_by` set.
            limit: The most facts to return, e.g. 200; a large memory is cut.

        Returns:
            Current facts first, then ended ones, most recently ended first.
            Empty if the user has none.
        """
        rows = self._db.run(cypher.GET_USER_FACTS, user_id=user_id, include_ended=include_ended, limit=limit)
        return [_to_relation(row) for row in rows]

    def current_facts(self, user_id: str, names: list[str], limit: int = 20) -> list[Relation]:
        """Return the current facts about some entities, each once.

        Shown to the extraction LLM, so it can say which one a new message
        changes or corrects.

        Args:
            user_id: Whose entities, e.g. "default".
            names: Entity names, e.g. ["Tokyo", "Japan"]. Unknown names are skipped.
            limit: The most facts to return, e.g. 20.

        Returns:
            The facts, what the user said first, then the most recently
            updated. Empty if none of the names has a current fact.
        """
        if not names:
            return []
        rows = self._db.run(cypher.GET_CURRENT_FACTS, user_id=user_id, names=names, limit=limit)
        return [_to_relation(row) for row in rows]

    def facts_stated_in(self, message_ids: list[str]) -> list[Relation]:
        """Return the facts some messages stated, each once (current and ended).

        Used to record which facts an answer relied on when it was built on
        found messages (search_memory, get_entity_mentions).

        Args:
            message_ids: e.g. the ids of the messages a search returned.

        Returns:
            The facts, with their ids. Empty if the messages stated none.
        """
        if not message_ids:
            return []
        return [_to_relation(row) for row in self._db.run(cypher.GET_FACTS_STATED_IN, message_ids=message_ids)]

    def ended_facts_stated_in(self, message_ids: list[str]) -> dict[str, list[Relation]]:
        """Return, per message, the facts it stated that have since ended.

        An old message keeps its words ("I live in Tokyo, which is in the
        USA") after the user corrects them. This finds such messages, so
        whoever shows them can add a note (see out_of_date_note).

        Args:
            message_ids: e.g. the ids of the messages a search returned.

        Returns:
            The ended facts (with how they ended and their replacement),
            keyed by message id. Messages with none are not in the dict.
        """
        found: dict[str, list[Relation]] = {}
        if message_ids:
            for row in self._db.run(cypher.GET_ENDED_FACTS_STATED_IN, message_ids=message_ids):
                found.setdefault(row["message_id"], []).append(_to_relation(row))
        return found

    def settle_endings(self, user_id: str) -> int:
        """End the facts whose planned ending has come, and plan the ones ended too early.

        A change whose replacement starts later ("From 9 January my address
        will be ...") doesn't end the old fact when it's said: the old fact
        stays current until the replacement starts. This ends it on that day
        (as changed, linked to its replacement), or drops the plan when the
        replacement is gone. A fact ended before this existed, by a message
        whose replacement starts later, is current again with that plan first.

        Args:
            user_id: Whose memory, e.g. "alice".

        Returns:
            How many facts ended now. 0 if none were due.
        """
        self._db.run(cypher.REPAIR_EARLY_ENDS, user_id=user_id)
        rows = self._db.run(cypher.SETTLE_ENDINGS, user_id=user_id)
        return int(rows[0]["settled"]) if rows else 0

    def end_facts(
        self,
        message_id: str,
        ended: list[EndedFact],
        new_facts: list[Relation],
        single_valued: set[str] | frozenset[str] = frozenset(),
        symmetric: set[str] | frozenset[str] = frozenset(),
    ) -> list[EndedFact]:
        """End the facts a user's message changes or corrects. Nothing is deleted.

        Two ways a fact ends:
        1. The message says so (`ended`, from the extraction): "Tokyo is not
           in the USA" ends "Tokyo LOCATED_IN USA" as a correction. If the
           message also states a new fact with the same source and type
           ("Tokyo LOCATED_IN Japan"), that is recorded as its replacement.
        2. A safety net: a new fact of a single-valued type (ontology:
           single_valued, e.g. PARTNER_OF) ends its source's other current
           facts of that type, as a change. For a symmetric type, facts
           touching either entity end ("Sam PARTNER_OF user" ends when
           "Alex PARTNER_OF user" arrives).

        An ended fact keeps everything (support, sources) plus `valid_until`
        and `ended`, and links to its replacement with SUPERSEDED_BY, so
        history questions still work. Call it only for the user's own
        messages: the assistant can't end facts.

        Args:
            message_id: The user's message that changes or corrects the facts.
            ended: The facts it says ended, e.g. [EndedFact(Relation("Tokyo",
                "LOCATED_IN", "USA"), correction=True)].
            new_facts: The facts the same message stored, as add_relations returned
                them (with ids).
            single_valued: Relation types with one current target at a time,
                e.g. {"PARTNER_OF"}.
            symmetric: Relation types whose direction doesn't matter, e.g. {"PARTNER_OF"}.

        Returns:
            The facts that were current and are now ended, each with how it
            ended and its replacement. Empty if nothing changed.
        """
        ends = []
        for end in ended:
            replacement = next((f for f in new_facts if _replaces(f, end.fact, f.type in symmetric)), None)
            ends.append({
                "source": end.fact.source, "type": end.fact.type, "target": end.fact.target,
                "correction": end.correction, "replaced_by_id": replacement.id if replacement else None,
            })
        rows = self._db.run(cypher.END_FACTS, message_id=message_id, ends=ends) if ends else []
        single = [{"id": f.id, "symmetric": f.type in symmetric} for f in new_facts if f.type in single_valued and f.id]
        if single:
            rows += self._db.run(cypher.END_OTHER_VALUES, message_id=message_id, facts=single)
        return [
            EndedFact(
                fact=Relation(r["source"], r["type"], r["target"], id=r["id"]),
                correction=r["ended"] == "corrected",
                replaced_by=_parse_fact(r["replaced_by"]),
            )
            for r in rows
        ]

    def search(self, user_id: str, text: str, limit: int = 10, facts: int = 2) -> list[EntitySearchResult]:
        """Find entities whose name shares a WORD with `text`, with a few facts each.

        Uses the full-text index on entity names, so it never loads every
        entity: the index returns only the matches. `text` can be a whole
        message: "Is the Granvia close to the museum?" finds "Hotel Granvia"
        and "Kyoto National Museum". Whole words only, so "java" doesn't find
        "JavaScript"; small words like "the" and "is" are ignored, and
        plurals match ("museums" finds "museum"). A merged-away name leads to
        the entity it was merged into, so each entity appears once.

        Args:
            user_id: Whose entities to search, e.g. "default".
            text: A word, a few words, or a whole message.
            limit: The most entities to return, e.g. 8 for the extraction prompt.
            facts: How many facts to attach to each: current ones, those the
                user said most often first.

        Returns:
            Best match first. Each result has the name, type, facts as plain
            text ("Anna RECOMMENDED Hotel Granvia") and a score that only ranks
            the results of this one search. Empty if no word matches.
        """
        words = search_words(text)
        if not words:
            return []
        rows = self._db.run(
            cypher.SEARCH_ENTITIES,
            search=" OR ".join(words), candidates=FULLTEXT_CANDIDATES, user_id=user_id, limit=limit, facts=facts,
        )
        return [EntitySearchResult(r["name"], r["type"], r["facts"], r["score"], r["fact_ids"]) for r in rows]


def _replaces(new: Relation, old: Relation, symmetric: bool) -> bool:
    """Is `new` the replacement of the ended `old`: same type, one end kept, the other changed?

    Normally the subject is kept ("user WORKS_AT Acme" -> "user WORKS_AT
    Google"). For a symmetric type either end can be the kept one, and the new
    fact may be stored the other way round ("user PARTNER_OF Alex" -> "Sam
    PARTNER_OF user", stored in the direction it was first said).
    """
    if new.type != old.type:
        return False
    ns, nt, os_, ot = new.source.lower(), new.target.lower(), old.source.lower(), old.target.lower()
    if ns == os_ and nt != ot:
        return True
    return symmetric and ((nt == os_ and ns != ot) or (ns == ot and nt != os_) or (nt == ot and ns != os_))


def search_words(text: str) -> list[str]:
    """Return the words entity search looks for in a text, at most 30.

    Lowercase words only (letters, digits, marks, in any language), so
    nothing in a message can be read as full-text query syntax (AND, OR,
    quotes, *, ~ ...). Words the index ignores ("the", "is") are dropped
    before the cap, so a long message's later names still count.

    Args:
        text: A word, a few words, or a whole message, e.g. "Is the Granvia in Zürich?".

    Returns:
        Each word once, in order, e.g. ["granvia", "zürich"]. Empty if none.
    """
    return [w for w in dict.fromkeys(text_words(text)) if w not in STOPWORDS][:30]


def _parse_fact(text: str | None) -> Relation | None:
    """Read a fact written as "source TYPE target" back into a Relation (None if empty)."""
    if not text:
        return None
    match = re.match(r"^(.*?) ([A-Z][A-Z0-9_]*) (.*)$", text)
    return Relation(match.group(1), match.group(2), match.group(3)) if match else None


def out_of_date_note(ended: list[Relation]) -> str:
    """Write a note for a message that states facts that have since ended.

    Shown next to the message, so an LLM reading the old words also sees
    that they are no longer true, and what is true now.

    Args:
        ended: The ended facts the message stated (ended_facts_stated_in).

    Returns:
        e.g. ' [out of date: "Tokyo LOCATED_IN USA" was corrected (never
        true), now "Tokyo LOCATED_IN Japan"]', or "" if there are none.
    """
    parts = []
    for fact in ended:
        how = "was corrected (never true)" if fact.ended == "corrected" else "has changed"
        parts.append(f'"{fact}" {how}' + (f', now "{fact.replaced_by}"' if fact.replaced_by else ""))
    return f" [out of date: {'; '.join(parts)}]" if parts else ""
