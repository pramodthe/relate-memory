"""Prompt text for extraction, kept apart from code so it's easy to read and tweak."""

from __future__ import annotations

from relate_memory.memory import Entity, EntitySearchResult, Message, Preference, Relation, Source
from relate_memory.ontology import Ontology

# A fixed list, so the same kind of preference always lands in the same
# category (dedupe and "replaces" compare within what the user already has).
PREFERENCE_CATEGORIES = (
    "food", "drink", "diet_health", "accommodation", "transport",
    "activities", "schedule", "budget", "communication", "other",
)

# The first lines of EXTRACT_PROMPT ({intro}): what the text is and who wrote it.
# A chat message, by the user or the assistant.
CHAT_INTRO = """Extract entities, the relations between them, and the user's preferences from one chat message.
The message was written by the {role}, on {written_on}."""

# A part of a source the user wrote (a note, their own document): the user's own words.
USER_SOURCE_INTRO = """Extract entities, the relations between them, and the user's preferences from one part of the user's {kind}{title}.
The user wrote it, on {written_on}. Read it as a message written by the user: "I", "we", "my" mean the user."""

# A part of a source someone else wrote (an email, a shared document): their words, not the user's.
OTHER_SOURCE_INTRO = """Extract entities and the relations between them from one part of the {kind}{title} by {author}.
{author} wrote it, not the user, on {written_on}. Read it as {author}'s words: "I", "we", "my" mean {author},
an entity of its own named "{author}"; "you" means the user only when it is written to the user.
Store the facts it states, about anyone. It is neither a user message nor an assistant message:
"ended" and "preferences" are always empty."""

EXTRACT_PROMPT = """{intro}

## Entities
Each entity has one of these types:
{entity_types}

The user is an entity too: name "user", type PERSON. In a user message
"I", "we", "my" mean the user; in an assistant message "you", "your" do.
Use the shortest clear name. Skip pronouns ("it", "that one") and vague words ("place", "food").
One person is one entity. "My sister Anna" is Anna, not Anna and "sister": put the
relation word in her "aliases" (["sister"]) and state the relation as a fact
(Anna SIBLING_OF user). Use the relation word as the name only when no name is
known ("my sister called"). If a known entity below is such a relation word
("sister") and the message names that person, use the name and add the word as an alias.

## Relations
- A fact the message states between two of your entities: source -> target.
- Use ONLY these relation types, and only between the entity types shown
  (source types -> target types). Never invent a new name:
{relation_types}
- Only between entities in your entities list. Only what is stated, not guesses.
- Facts about the conversation itself ("asked about", "mentioned") are not facts:
  leave them out.
- confidence: 0.0 to 1.0, how clearly the message states it.

## If the message was written by the assistant
Its words are the assistant's, not something the user told. Be strict, and
use the earlier messages to see what the user already said:
- Skip anything that repeats, confirms or rephrases what the user said: it is
  already stored from the user's own message.
- Skip general advice and tips, and skip suggestions, options, lists and
  recommendations, even when the user asked for them ("suggest three places"
  -> skip all three, and the facts about them), until the user chooses one:
  then it is stored from the user's own message.
- Skip corrections of what the user said about their life or world: the user
  decides that, even when it is fiction.
- Keep only new, specific facts about the user's own life that the user asked
  the assistant to do or settle (a booking it made: "booked you a table at
  Kikunoi for 7pm"). Entities only for what you keep.
Often nothing is left: then answer with the empty result.

{values_section}## Facts that ended (only in the user's messages)
- If the user says one of the current facts (listed below, if any) is no
  longer true, or was never true, put it in "ended", written exactly as listed.
- correction: true if it was never true (the user misspoke or was wrong:
  "Tokyo isn't in the USA"); false if it was true until now and has changed
  (moved house, new job, broke up).
- If the message also gives the new fact ("Tokyo is in Japan"), put that in
  relations as usual.
- Never put a fact the message says is false into relations.
- In an assistant message, "ended" is always empty.

## Preferences
- Only from the USER's own words about themselves: likes, dislikes, needs,
  habits, things they avoid ("I hate apples", "I'm vegetarian", "I prefer trains").
- Never from the assistant, and not one-off requests ("book a table tonight").
- preference: a short statement, e.g. "dislikes apples", "prefers window seats".
- category: one of {categories}.
- context: when or where it applies, or null.
- replaces: if it changes or contradicts one of the user's current preferences
  (listed below), that preference's exact text; otherwise null.
- If it only repeats a current preference, leave it out.

## Evidence (every relation, ended fact, value and preference)
- "evidence": the words of the message that state it, copied exactly as they
  are written: a few words, not the whole message.
- State it the way those words say it: never stronger, never the opposite
  ("I hate apples" -> "dislikes apples", evidence "I hate apples").
- If no words of the message state it, leave it out.

Answer with JSON only, no other text:
{{"entities": [{{"name": "...", "type": "PERSON", "aliases": []}}],
 "relations": [{{"source": "...", "type": "RECOMMENDED", "target": "...", "confidence": 0.9, "evidence": "..."}}],
 "ended": [{{"source": "...", "type": "LOCATED_IN", "target": "...", "correction": true, "evidence": "..."}}],
{values_json} "preferences": [{{"category": "food", "preference": "...", "context": null, "replaces": null, "confidence": 0.9, "evidence": "..."}}]}}
If there is nothing: {{"entities": [], "relations": [], "ended": [],{values_empty} "preferences": []}}{context}"""

def extraction_intro(role: str, written_on: str, source: Source | None = None) -> str:
    """Return the first lines of the extraction prompt: what the text is and who wrote it.

    Args:
        role: The message's role: "user" or "assistant" in a chat.
        written_on: When it was written, e.g. "Monday 2026-09-14" or "an unknown date".
        source: The source the text is a part of; None for a chat message.

    Returns:
        The intro for a chat message, a part of the user's own source, or a part of
        someone else's source (whose words are theirs, not the user's).
    """
    if source is None:
        return CHAT_INTRO.format(role=role, written_on=written_on)
    title = f' "{source.title}"' if source.title else ""
    if source.author is None:
        return USER_SOURCE_INTRO.format(kind=source.kind, title=title, written_on=written_on)
    return OTHER_SOURCE_INTRO.format(kind=source.kind, title=title, author=source.author, written_on=written_on)


# Context added after the instructions. It only helps understand the NEW
# message ("it", "the Granvia", "I've changed my mind"): nothing is extracted from it.
EARLIER_TEMPLATE = """

## Earlier messages (only to understand the new one; do not extract from them)
{earlier}

## Entities already in memory
{known}
If the new message refers to one of these, by a pronoun ("it", "there") or a
shorter name ("the Granvia"), use the exact name from this list."""

# Entities from ANY earlier conversation whose name shares a word with the new
# message (EntityMemory.search). Each comes with a fact or two, so the LLM can
# tell look-alikes apart. "If you are not sure" keeps it from forcing a match:
# a missed match is cheap (resolve_duplicates catches it later), a wrong one
# puts a false fact in the graph.
CANDIDATES_TEMPLATE = """

## Entities from memory that this message might mean
{candidates}
They were found by matching words, so some may be unrelated. If the message
clearly refers to one of them ("the Granvia" -> "Hotel Granvia"), use its exact
name. If you are not sure which one is meant, or it may be something new, use
the name as written in the message."""

# Value facts (times, dates, amounts, counts): added to EXTRACT_PROMPT only
# when they are switched on (MemoryWriter, `value_facts`). Off by default: on
# the LongMemEval development questions they did not beat memory without them
# (knowledge-update 16/18 vs 18/18 on LongMemEval questions).
VALUES_SECTION = """## Values
A value fact says a time, a date, an amount or a number about one of your
entities, instead of linking two entities. Use ONLY these value types, for
the subject types shown:
{value_types}
- subject: one of your entities. Make the thing it is about an entity if it
  isn't one yet (e.g. EVENT "meeting with Professor Danielle", OBJECT "attorney fees").
- value, in a normal form:
  datetime "YYYY-MM-DD HH:MM", date "YYYY-MM-DD" (work out "next Friday",
  "April 22" or "in two weeks" from the date the message was written). If no
  year is said: for a plan, appointment or deadline, the first such date on or
  after the message date; for something that already happened, the last one
  before it. Amount and number: a plain number (5500, not "$5.5k"). A range
  stays one value, as said: "10-12" (never two values).
- Every time, date, amount or count the message states about the user's
  life is a value fact, even in a short message ("I lead a team of 4 engineers"
  -> user QUANTITY 4 engineer).
- unit: for an amount the currency code (USD, EUR); for a number what is
  counted or measured, singular, lower case (engineer, night, ms, hour).
- If the value changed ("moved to 4:30 PM", "now $200"), give only the new
  value: the old one is replaced automatically.
- Not for preferences (a budget the user prefers in general is a preference).

"""
VALUES_JSON = """ "values": [{"subject": "...", "type": "SCHEDULED_AT", "value": "2024-03-22 16:30", "unit": null, "confidence": 0.9, "evidence": "..."}],\n"""

# The current facts about the entities this message may be about, so the
# LLM can say which one a new message changes or corrects ("ended").
FACTS_TEMPLATE = """

## Current facts about these entities
{facts}
If the new message says one of these is no longer true, or never was, list it in "ended"."""

PREFERENCES_TEMPLATE = """

## The user's current preferences
{preferences}"""


def context_section(
    earlier: list[Message],
    known: list[Entity],
    preferences: list[Preference] | None = None,
    candidates: list[EntitySearchResult] | None = None,
    facts: list[Relation] | None = None,
) -> str:
    """Return the context part of the extraction prompt, "" if there is none.

    In order, each only when there is any: earlier messages and their
    entities, entities from memory the message might mean, the current
    facts about them (so the LLM can say which one ended), and the user's
    current preferences.

    Args:
        earlier: The previous few messages, to understand "it" or "there".
        known: The entities of the recent messages, to reuse their exact names.
        preferences: The user's current preferences (user messages only).
        candidates: Entities from any conversation that share a word with the message.
        facts: Current facts about those entities (user messages only).

    Returns:
        The sections as text, to append to the prompt.
    """
    parts = []
    if earlier:
        parts.append(EARLIER_TEMPLATE.format(
            earlier="\n".join(f"{m.role}: {m.content}" for m in earlier),
            known="\n".join(f"- {e.name} ({e.type})" for e in known) or "(none)",
        ))
    # Skip candidates already listed above, so no name appears twice.
    shown = {e.name.lower() for e in known} if earlier else set()
    candidates = [c for c in candidates or [] if c.name.lower() not in shown]
    if candidates:
        parts.append(CANDIDATES_TEMPLATE.format(candidates="\n".join(
            f"- {c.name} ({c.type})" + (f": {'; '.join(c.facts)}" if c.facts else "") for c in candidates
        )))
    if facts:
        parts.append(FACTS_TEMPLATE.format(facts="\n".join(f"- {f}" for f in facts)))
    if preferences:
        parts.append(PREFERENCES_TEMPLATE.format(
            preferences="\n".join(f"- [{p.category}] {p.preference}" for p in preferences),
        ))
    return "".join(parts)


def entity_types_section(ontology: Ontology) -> str:
    """Write the ontology's entity types as prompt lines, e.g. "- PERSON: A human individual...".

    Args:
        ontology: The loaded ontology.

    Returns:
        One line per entity type, with its description.
    """
    return "\n".join(f"- {et.base_type}: {' '.join(et.description.split())}" for et in ontology.entity_types)


def value_types_section(ontology: Ontology) -> str:
    """Write the ontology's value types as prompt lines, e.g. "- SCHEDULED_AT: EVENT -> datetime. When ...".

    Args:
        ontology: The loaded ontology.

    Returns:
        One line per value type, with its subject types, value kind and description.
        Empty if the ontology has no value types.
    """
    return "\n".join(
        f"  - {v.type}: {' | '.join(ontology.base_type_of(s) or s for s in v.subjects)} -> {v.kind}. {v.description}"
        for v in ontology.values
    )


def relation_types_section(ontology: Ontology) -> str:
    """Write the ontology's relations as prompt lines, one per relation type.

    Rules that share a type are grouped, e.g.
    "- BOOKED: PERSON -> LOCATION | EVENT | OBJECT. Made a reservation...".

    Args:
        ontology: The loaded ontology.

    Returns:
        One line per relation type, with its allowed source and target types
        and its description.
    """
    lines = []
    for rel_type in ontology.relationship_types():
        rules = [r for r in ontology.relationships if r.type == rel_type]
        sources = " | ".join(dict.fromkeys(ontology.base_type_of(r.source) for r in rules))
        targets = " | ".join(dict.fromkeys(ontology.base_type_of(r.target) for r in rules))
        lines.append(f"  - {rel_type}: {sources} -> {targets}. {rules[0].description}")
    return "\n".join(lines)
