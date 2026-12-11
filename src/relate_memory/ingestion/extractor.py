"""Finds entities, relations and preferences, in one LLM call.

This is a separate LLM call from the chat: it only reads one message and
answers in JSON. The memory package then stores what it returns.
All three come from the same call, so there is one extra call per message, not three.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from relate_memory.providers.llm import LLM
from relate_memory.memory import (
    EndedFact, Entity, EntitySearchResult, Message, Preference, Relation, ValueFact, normalize_relation_type,
    Source,
)
from relate_memory.ontology import Ontology, load_ontology

from .prompts import (
    EXTRACT_PROMPT,
    PREFERENCE_CATEGORIES,
    context_section,
    entity_types_section,
    relation_types_section,
    VALUES_JSON,
    VALUES_SECTION,
    value_types_section,
    extraction_intro,
)


# Extraction should give the same answer every time, whatever temperature the
# chat uses (LLM_TEMPERATURE): it decides what is stored for good.
EXTRACTION_TEMPERATURE = 0.0


@dataclass
class ExtractedPreference:
    """A preference as the LLM found it, before it is stored."""

    category: str
    preference: str
    context: str | None = None
    replaces: str | None = None  # exact text of the current preference it changes
    confidence: float = 1.0
    evidence: str | None = None  # the message's words that state it, e.g. "I hate apples"


@dataclass
class Extraction:
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    preferences: list[ExtractedPreference] = field(default_factory=list)
    dropped: list[Relation] = field(default_factory=list)  # facts the ontology doesn't allow
    ended: list[EndedFact] = field(default_factory=list)  # current facts the message says ended
    values: list[ValueFact] = field(default_factory=list)  # value facts: times, dates, amounts, numbers
    # what the LLM gave without words of the message that say it: not stored
    unsupported: list[str] = field(default_factory=list)


class EmptyReplyError(RuntimeError):
    """The extraction LLM sent an empty reply (even "nothing found" is a JSON object)."""


class EntityExtractor:
    def __init__(self, llm: LLM, ontology: Ontology | None = None, value_facts: bool = False) -> None:
        self._llm = llm
        # The rulebook: which entity types and facts are allowed (ontology/personal.yaml).
        self.ontology = ontology or load_ontology()
        # Value facts (times, dates, amounts, counts) are experimental and off by
        # default: on the development questions they did not beat memory without them.
        self.value_facts = value_facts

    def extract(
        self,
        text: str,
        role: str = "user",
        earlier: list[Message] | None = None,
        known: list[Entity] | None = None,
        preferences: list[Preference] | None = None,
        candidates: list[EntitySearchResult] | None = None,
        facts: list[Relation] | None = None,
        written_at: datetime | None = None,
        source: Source | None = None,
    ) -> Extraction:
        """Extract from `text`.

        The rest is a small slice of context, never the whole graph:
        `earlier` (the previous few messages) and `known` (their entities)
        resolve "it" and short names; `candidates` (entities from any
        conversation whose name shares a word with `text`) let it reuse an
        existing name across sessions; `preferences` (the user's current ones)
        let the LLM say which one a new preference replaces; `facts` (current
        facts about the entities involved) let it say which fact ended;
        `written_at` (when the message was written) turns "next Friday" into a date.
        `source` (the note, document or email the text is a part of; None in a
        chat) says what the text is and whose words they are.

        Raises:
            LLMError: If the LLM call fails.
            EmptyReplyError: If the LLM's reply is empty twice.
        """
        prompt = EXTRACT_PROMPT.format(
            intro=extraction_intro(role, f"{written_at:%A %Y-%m-%d}" if written_at else "an unknown date", source),
            entity_types=entity_types_section(self.ontology),
            values_section=VALUES_SECTION.format(value_types=value_types_section(self.ontology))
            if self.value_facts else "",
            values_json=VALUES_JSON if self.value_facts else "",
            values_empty=' "values": [],' if self.value_facts else "",
            relation_types=relation_types_section(self.ontology),
            categories=", ".join(PREFERENCE_CATEGORIES),
            context=context_section(earlier or [], known or [], preferences, candidates, facts),
        )
        request = [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
        reply = self._llm.chat(request, temperature=EXTRACTION_TEMPERATURE)
        # Even "nothing found" is a JSON object, so an empty reply is a failed call
        # (some providers send one now and then): ask once more, then give up loudly,
        # so the caller can try again later instead of storing nothing.
        if not reply.strip():
            reply = self._llm.chat(request, temperature=EXTRACTION_TEMPERATURE)
        if not reply.strip():
            raise EmptyReplyError("the LLM sent an empty reply twice")
        # Entities memory already knows (shown to the LLM above): a fact may use
        # one without the reply listing it again.
        known_types = {e.name.lower(): e.type for e in [*(known or []), *(candidates or [])]}
        found = parse_extraction(reply, self.ontology, text=text, known=known_types)
        if not self.value_facts:
            found.values = []  # switched off: never stored, even if the LLM gives some
        return found


def parse_extraction(
    reply: str, ontology: Ontology, text: str | None = None, known: dict[str, str] | None = None,
) -> Extraction:
    """Turn the LLM's JSON into objects, skipping anything malformed or not allowed.

    LLMs sometimes wrap JSON in ```json fences or add a sentence, so we take
    the text from the first "{" to the last "}". If it still isn't valid JSON,
    we return nothing rather than crash the chat.

    Every fact is checked against the ontology: its relation must be one of
    the allowed names, between the allowed entity types (e.g. ALLERGIC_TO
    only from a PERSON to an OBJECT). Facts that fail are not kept; they are
    listed in `dropped`, so the app can show them. Facts the message says
    ended are read from "ended"; whether they exist is checked when they are
    ended (EntityMemory.end_facts).

    With `text` (the message), every relation, ended fact, value and
    preference must also quote it: its "evidence" must be words of the
    message (case, spacing and punctuation aside). What has no such quote
    was invented or guessed by the LLM: it is not kept, and is described in
    `unsupported`. This catches made-up facts, not a real quote misread.

    Args:
        reply: The LLM's answer, JSON somewhere in it.
        ontology: The allowed entity types and facts.
        text: The message the facts were extracted from; None skips the
            evidence check.
        known: Entities memory already knows, lower-case name -> type, e.g.
            {"tokyo": "LOCATION"}. A fact may use one of them (or "user")
            without the reply listing it; it is then added to the entities.

    Returns:
        The kept entities, relations, preferences, ended facts and values,
        plus what was not kept (`dropped`, `unsupported`). Empty if the
        reply has no valid JSON.
    """
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end == -1:
        return Extraction()
    try:
        data = json.loads(reply[start : end + 1])
    except json.JSONDecodeError:
        return Extraction()
    if not isinstance(data, dict):
        return Extraction()

    entities: list[Entity] = []
    for item in _dicts(data.get("entities")):
        name = _text(item.get("name"))
        kind = (_text(item.get("type")) or "").upper()
        if name and any(et.base_type == kind for et in ontology.entity_types):
            aliases = [a for a in (_text(x) for x in item.get("aliases") or [] if isinstance(x, str)) if a]
            entities.append(Entity(name=name, type=kind, aliases=[a for a in aliases if a.lower() != name.lower()]))

    # A relation may only connect entities this reply listed or memory already
    # knows (`known`, and the user: name "user", a PERSON), and must fit the
    # ontology: (source type) -[relation]-> (target type). The LLM often leaves
    # out an entity it already knows: "Tokyo is in Japan, not the USA" listed
    # only Japan, and the new fact about Tokyo was lost. A known entity a fact
    # uses is added to the entities, so the message is linked to it too.
    known_types = {"user": "PERSON", **(known or {})}
    listed = {e.name.lower() for e in entities}
    for item in [*_dicts(data.get("relations")), *_dicts(data.get("values"))]:
        for key in ("source", "target", "subject"):
            name = _text(item.get(key))
            if name and name.lower() not in listed and name.lower() in known_types:
                entities.append(Entity(name=name, type=known_types[name.lower()]))
                listed.add(name.lower())
    type_of = {e.name.lower(): e.type for e in entities}
    relations: list[Relation] = []
    dropped: list[Relation] = []
    unsupported: list[str] = []
    for item in _dicts(data.get("relations")):
        source, target = _text(item.get("source")), _text(item.get("target"))
        kind = normalize_relation_type(_text(item.get("type")) or "")
        if not (kind and source and target and source.lower() in type_of and target.lower() in type_of):
            continue
        relation = Relation(source, kind, target, confidence=_confidence(item.get("confidence")),
                            evidence=_text(item.get("evidence")), valid_from=_moment(item.get("valid_from")))
        if text is not None and not supported_by(relation.evidence, text):
            unsupported.append(f"{relation}")
            continue
        if ontology.permits(type_of[source.lower()], kind, type_of[target.lower()]):
            relations.append(relation)
        else:
            dropped.append(relation)

    preferences: list[ExtractedPreference] = []
    for item in _dicts(data.get("preferences")):
        statement = _text(item.get("preference"))
        if not statement:
            continue
        category = (_text(item.get("category")) or "other").lower()
        evidence = _text(item.get("evidence"))
        if text is not None and not supported_by(evidence, text):
            unsupported.append(f"preference: {statement}")
            continue
        preferences.append(ExtractedPreference(
            category=category if category in PREFERENCE_CATEGORIES else "other",
            preference=statement,
            context=_text(item.get("context")),
            replaces=_text(item.get("replaces")),
            confidence=_confidence(item.get("confidence")),
            evidence=evidence,
        ))
    ended: list[EndedFact] = []
    for item in _dicts(data.get("ended")):
        source, target = _text(item.get("source")), _text(item.get("target"))
        kind = normalize_relation_type(_text(item.get("type")) or "")
        if kind and source and target:
            fact = Relation(source, kind, target, evidence=_text(item.get("evidence")))
            if text is not None and not supported_by(fact.evidence, text):
                unsupported.append(f"ended: {fact}")
                continue
            ended.append(EndedFact(fact, correction=item.get("correction") is True))
    values: list[ValueFact] = []
    for item in _dicts(data.get("values")):
        subject = _text(item.get("subject"))
        kind_name = (_text(item.get("type")) or "").upper()
        definition = ontology.value_def(kind_name)
        if not (subject and definition and subject.lower() in type_of
                and ontology.permits_value(type_of[subject.lower()], kind_name)):
            continue
        normal = normalize_value(definition.kind, item.get("value"), _text(item.get("unit")))
        if normal:
            typed, value_text, unit = normal
            fact = ValueFact(subject, kind_name, definition.kind, typed, value_text, unit,
                             confidence=_confidence(item.get("confidence")), evidence=_text(item.get("evidence")))
            if text is not None and not supported_by(fact.evidence, text):
                unsupported.append(f"{subject} {kind_name} {value_text}")
                continue
            values.append(fact)
    return Extraction(entities, relations, preferences, dropped, ended, values, unsupported)


def supported_by(evidence: str | None, text: str) -> bool:
    """Say whether `evidence` is words of `text`, ignoring case, spacing and punctuation.

    Args:
        evidence: The quote the LLM gave, e.g. "I hate apples"; None or empty fails.
        text: The message, e.g. "Honestly, I HATE apples!".

    Returns:
        True if the quote's words appear in the message, in order and next
        to each other ("hate apples" in "I hate apples"), else False.
    """
    quote = _words(evidence or "")
    return bool(quote) and f" {quote} " in f" {_words(text)} "


def _words(text: str) -> str:
    # Lower-case words only; an apostrophe splits a word ("Anna's" -> "anna s"),
    # so a quote may stop at "Anna": "My sister Anna's hotel" -> "my sister anna s hotel".
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def normalize_value(kind: str, raw: Any, unit: str | None) -> tuple[Any, str, str | None] | None:
    """Turn an extracted value into (typed value, normal text, unit), or None if it can't be read.

    Args:
        kind: "datetime", "date", "amount" or "number".
        raw: The value as the LLM wrote it, e.g. "2024-03-22 16:30", "5,500", 5.
        unit: The unit as written, e.g. "usd" or "Engineers".

    Returns:
        e.g. (datetime(2024, 3, 22, 16, 30), "2024-03-22 16:30", None),
        (5500.0, "5500 USD", "USD"), (5.0, "5 engineer", "engineer"), and for
        a range (10.0, "10-12 hour", "hour"). None for an unreadable value, so
        a wrong value is skipped, not stored.
    """
    text = str(raw).strip() if raw is not None else ""
    if kind in ("datetime", "date"):
        for pattern in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                when = datetime.strptime(text[:19] if "T" in text or ":" in text else text[:10], pattern)
            except ValueError:
                continue
            if kind == "date":
                return when.date(), f"{when:%Y-%m-%d}", None
            return when, f"{when:%Y-%m-%d %H:%M}", None
        return None
    # A range stays one value, as said ("10-12 hours" is not 10, then 12):
    # the typed value is its low end, the text keeps both ends.
    clean = text.replace(",", "")
    span = re.match(r"^\D*?(-?\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(-?\d+(?:\.\d+)?)", clean)
    try:
        number = float(span.group(1)) if span else float(re.sub(r"[^0-9.\-]", "", clean))
    except ValueError:
        return None
    shown = f"{number:g}-{float(span.group(2)):g}" if span else f"{number:g}"
    if kind == "amount":
        code = (unit or "").strip().upper() or None
        return number, f"{shown} {code}" if code else shown, code
    label = _singular((unit or "").strip().lower()) or None
    return number, f"{shown} {label}" if label else shown, label


def _singular(word: str) -> str:
    """Make a unit singular, so "engineers" and "engineer" are the same unit ("ms", "class" stay)."""
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _text(value: Any) -> str | None:
    """A stripped string, or None for missing / null / "null" / empty."""
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() != "null" else None


def _moment(value: Any) -> datetime | None:
    """Return a fact's start the extraction gives ("2027-01-09", or a full ISO time), in UTC; None if none or unreadable.

    It is the start the message itself says ("From 9 January my address will be ..."), not the message's date.
    """
    text = _text(value)
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _confidence(value: Any) -> float:
    try:
        return min(max(float(value), 0.0), 1.0)
    except (TypeError, ValueError):
        return 1.0
