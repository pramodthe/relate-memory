"""Preferences: what the user likes, dislikes, needs or avoids, over time.

The design:
- one (:Preference) node per statement, linked from (:User)
- dedupe: an (almost) identical active preference is not stored twice
- a change of mind never deletes: the old preference gets valid_until and
  -[:SUPERSEDED_BY]-> the new one (temporal memory)
- read what is true now (active), at a past moment (as_of), or the full history

Who decides that a new preference REPLACES an old one? The caller, by passing
`replaces` (in our agent, the extraction LLM decides). We don't guess from
similarity: "likes apples" -> "dislikes apples" and "likes green apples" vs
"likes red apples" score the same (0.937), but only the first is a change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from relate_memory.graph import Database
from relate_memory.text import Embedder

from . import preferences_cypher as cypher

# "likes apples" vs "loves apples" scores 0.961: the same thing, said again.
DUPLICATE_SCORE = 0.95


@dataclass
class Preference:
    """Something the user told us about themselves, e.g. "dislikes apples".

    Preferences are never deleted when they change: the old one gets a
    valid_until and points to its replacement. valid_until=None means "true now".
    """

    id: str
    category: str  # food, drink, accommodation... (see ingestion/prompts.py)
    preference: str  # the statement, e.g. "dislikes apples"
    context: str | None = None  # when/where it applies, e.g. "when travelling"
    confidence: float = 1.0
    valid_from: datetime | None = None
    valid_until: datetime | None = None  # None = still true
    replaced_by: str | None = None  # the newer preference's text, if it was replaced


@dataclass
class PreferenceChange:
    """What PreferenceMemory.add() did."""

    action: str  # "added", "duplicate" (already known) or "replaced" (superseded an old one)
    preference: Preference  # the new one, or the existing one for "duplicate"
    replaced: Preference | None = None  # the old one, for "replaced"


def _numbers(*texts: str | None) -> list[str]:
    """Return the numbers in some texts, in order: ("budget $1,500 a night", None) -> ["1500"].

    Used to tell "budget $150" from "budget $200", which embeddings score as
    almost the same. Thousands separators are dropped, so "1,500" = "1500".
    """
    joined = " ".join(t for t in texts if t)
    return [n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", joined)]


def _to_preference(row: dict[str, Any]) -> Preference:
    return Preference(
        id=row["id"],
        category=row["category"],
        preference=row["preference"],
        context=row["context"],
        confidence=row["confidence"],
        valid_from=row["valid_from"],
        valid_until=row["valid_until"],
        replaced_by=row.get("replaced_by"),
    )


class PreferenceMemory:
    def __init__(self, db: Database, embedder: Embedder) -> None:
        self._db = db
        self._embedder = embedder

    # --- write ----------------------------------------------------------------

    def add(
        self,
        user_id: str,
        category: str,
        preference: str,
        context: str | None = None,
        confidence: float = 1.0,
        replaces: str | None = None,
        message_id: str | None = None,
        evidence: str | None = None,
    ) -> PreferenceChange:
        """Store a preference, or record a change of mind without forgetting the old one.

        Writes (:User)-[:HAS_PREFERENCE]->(:Preference), creating the User the
        first time. Three outcomes, checked in this order:
        - "replaced": `replaces` names one of the user's active preferences.
          The old one is closed (valid_until = now) and linked
          (old)-[:SUPERSEDED_BY]->(new). Nothing is deleted: this is temporal
          memory, so "what did I like before?" can still be answered.
          Checked first: an explicit "replaces" is a change, even when the
          two sound alike.
        - "duplicate": nothing is replaced, and the user already has an active
          preference in the same category that means almost the same
          (similarity >= DUPLICATE_SCORE, 0.95 on the 0-1 similarity scale) and has the
          same numbers. Nothing new is stored. Embeddings barely notice
          numbers ("budget $150" vs "budget $200" score 0.96), so different
          numbers always mean different preferences.
        - "added": otherwise, simply stored.

        Args:
            user_id: Whose preference, e.g. "default".
            category: e.g. "food" (see PREFERENCE_CATEGORIES in ingestion/prompts.py).
            preference: A short statement, e.g. "dislikes apples".
            context: When or where it applies, e.g. "when travelling", or None.
            confidence: How clearly it was stated, 0 to 1.
            replaces: The exact text of the active preference this one changes,
                e.g. "loves apples", or None. The extraction LLM fills this in.
            message_id: The message it came from, kept as evidence.
            evidence: The message's words that state it, e.g. "I hate apples".

        Returns:
            A PreferenceChange: the action ("added", "replaced" or "duplicate"),
            the stored preference (the existing one for "duplicate") and, for
            "replaced", the old preference.
        """
        text = f"{category}: {preference}" + (f" ({context})" if context else "")
        embedding = self._embedder.embed(text)

        # 1. Which old preference does it replace, if any? Checked before the
        #    duplicate test, so a stated change is never thrown away as a repeat.
        old = None
        if replaces:
            found = self._db.run(cypher.FIND_ACTIVE_BY_TEXT, user_id=user_id, text=replaces)
            old = _to_preference(found[0]) if found else None

        # 2. Dedupe: the same thing, said again. Only when nothing is replaced,
        #    and only when the numbers match too.
        if old is None:
            rows = self._db.run(
                cypher.FIND_DUPLICATE,
                user_id=user_id, category=category, embedding=embedding, min_score=DUPLICATE_SCORE,
            )
            if rows:
                existing = _to_preference(rows[0])
                if _numbers(existing.preference, existing.context) == _numbers(preference, context):
                    return PreferenceChange("duplicate", existing)

        # 3. Create it (and supersede the old one in the same query).
        rows = self._db.run(
            cypher.ADD_PREFERENCE,
            user_id=user_id, category=category, preference=preference, context=context,
            confidence=confidence, embedding=embedding, message_id=message_id, evidence=evidence,
            replaces_id=old.id if old else None,
        )
        return PreferenceChange("replaced" if old else "added", _to_preference(rows[0]), replaced=old)

    # --- read -----------------------------------------------------------------

    def active(self, user_id: str) -> list[Preference]:
        """The user's preferences that are true now.

        A preference is current until something replaces it, i.e. while its
        valid_until is empty. These are what go into every prompt as
        <user_preferences>.

        Args:
            user_id: e.g. "default".

        Returns:
            The current preferences, by category, then oldest first. Empty for
            a new user.
        """
        return [_to_preference(r) for r in self._db.run(cypher.GET_ACTIVE, user_id=user_id)]

    def as_of(self, user_id: str, when: datetime) -> list[Preference]:
        """Time travel: the user's preferences as they were at one moment.

        A preference was true at `when` if it had started (valid_from <= when)
        and had not been replaced yet (no valid_until, or valid_until > when).
        So after "loves apples" -> "dislikes apples", asking about a moment
        before the change returns "loves apples".

        Args:
            user_id: e.g. "default".
            when: The moment to look at. It must be timezone-aware, e.g.
                datetime(2026, 1, 1, tzinfo=timezone.utc).

        Returns:
            The preferences true at that moment, by category, then oldest first.
        """
        return [_to_preference(r) for r in self._db.run(cypher.GET_AS_OF, user_id=user_id, as_of=when)]

    def history(self, user_id: str) -> list[Preference]:
        """Every preference the user ever had, current and replaced.

        Follows (old)-[:SUPERSEDED_BY]->(new) one hop, so each replaced
        preference also says what replaced it. Used by the
        get_preference_history tool ("did I use to like apples?").

        Args:
            user_id: e.g. "default".

        Returns:
            All preferences, oldest first. Replaced ones have valid_until and
            replaced_by (the newer one's text); current ones have neither.
        """
        return [_to_preference(r) for r in self._db.run(cypher.GET_HISTORY, user_id=user_id)]


def preferences_block(preferences: list[Preference]) -> str:
    """The <user_preferences> section of the prompt, or "" if there are none."""
    if not preferences:
        return ""
    lines = [
        f"- [{p.category}] {p.preference}"
        + (f" ({p.context})" if p.context else "")
        + (f", since {p.valid_from:%Y-%m-%d}" if p.valid_from else "")
        for p in preferences
    ]
    note = "What the user has told you about themselves, in any conversation. Only current ones are shown."
    return "\n".join(["<user_preferences>", note, *lines, "</user_preferences>"])
