"""Entity resolution: are two entity nodes the same real-world thing?

Two kinds of evidence, because neither is enough alone:

1. Name (words, not characters)
     "Granvia" / "Hotel Granvia"  -> [granvia] is inside [hotel, granvia]   candidate
     "Java" / "JavaScript"        -> [java] vs [javascript]: no shared word  never a candidate
   Character matching would score both pairs 100% ("java" is inside
   "javascript"), so it can't tell them apart. Whole words can.

2. Graph (shared neighbours)
     "Kyoto" / "Kyoto Station" also passes the word test, but it's a city and
     a station. What separates it from Granvia is the graph:
       Granvia & Hotel Granvia share Anna, user, Kyoto Station   -> 3
       Kyoto & Kyoto Station share Hotel Granvia                 -> 1
   One shared neighbour happens by chance; two or more is evidence.

Decision (same type, names contain each other, not directly related):
    shared >= MERGE_MIN_SHARED  -> merge
    shared >= FLAG_MIN_SHARED   -> flag: (a)-[:SAME_AS {status: 'pending'}]->(b), both kept
    otherwise                   -> leave separate

3. Role words (a person saved as "sister" next to the named "Anna")
     Their names share no word, so rules 1-2 never pair them. But both are
     the user's sibling: "sister SIBLING_OF user" and "Anna SIBLING_OF user".
     A role-word person with exactly one named person in the same relation
     to the user is merged into them ("sister" becomes Anna's alias); with
     two or more (two sisters) it is only flagged.

This file has the rules (plain functions, no database) and EntityResolver,
which runs them against the graph. Its Cypher is in resolution_cypher.py.
"""

from __future__ import annotations

from collections.abc import Iterable

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from relate_memory.graph import Database
from relate_memory.text.words import words as text_words

from . import resolution_cypher as cypher


@dataclass
class EntityMatch:
    """Two entities that seem to be the same thing."""

    action: str  # "merged" (now one node), "flagged" (SAME_AS pending, both kept) or "different" (the user said so)
    kept: str  # for "merged", the name that remains; otherwise one of the two
    other: str  # for "merged", the name now pointing -[:MERGED_INTO]-> kept
    shared: list[str]  # the evidence: neighbours both entities had


@dataclass
class DuplicatePair:
    """Two entities memory thinks may be one thing, waiting for the user's answer.

    Attributes:
        a_id, a_name, b_id, b_name: The two entities, e.g. "sister" and "Anna".
        type: Their type, e.g. "PERSON".
        shared: Why they were flagged: shared neighbours, or the relation both
            have with the user, e.g. ["SIBLING_OF user"].
        a_facts, b_facts: Up to 3 current facts of each, to tell them apart,
            e.g. ["Anna RECOMMENDED Hotel Granvia"].
        flagged_at: When the pair was flagged.
    """

    a_id: str
    a_name: str
    b_id: str
    b_name: str
    type: str
    shared: list[str]
    a_facts: list[str]
    b_facts: list[str]
    flagged_at: datetime | None = None

# Leading words that don't change what a name refers to: "the Granvia" = "Granvia".
DETERMINERS = {"the", "a", "an"}

MERGE_MIN_SHARED = 2
FLAG_MIN_SHARED = 1


def name_words(name: str) -> list[str]:
    """Split a name into the words used to compare it with other names.

    Lowercases, drops punctuation, and drops a leading "the", "a" or "an",
    because they don't change what a name refers to ("the Granvia" =
    "Granvia"). The last word is always kept, so a name is never empty.

    Args:
        name: An entity name, e.g. "The Hotel-Granvia!".

    Returns:
        Its words, e.g. ["hotel", "granvia"].
    """
    words = text_words(name)
    while len(words) > 1 and words[0] in DETERMINERS:
        words.pop(0)
    return words


def contains_words(a: str, b: str) -> bool:
    """Is one name inside the other, as whole words? The name evidence for a duplicate.

    Compares words, not characters: character matching would call
    "Java" and "JavaScript" a perfect match, word matching never compares
    them at all. Containment alone is not proof ("Kyoto" is inside "Kyoto
    Station"); decide() also needs shared neighbours.

        Granvia / Hotel Granvia       -> True   ([granvia] inside [hotel, granvia])
        The Granvia / Granvia         -> True   (same words)
        Java / JavaScript             -> False  ("java" is not the word "javascript")
        Kyoto Station / Station Kyoto -> False  (order matters)

    Args:
        a: One entity name, e.g. "Granvia".
        b: The other, e.g. "Hotel Granvia". The order of a and b doesn't matter.

    Returns:
        True if the shorter name's words appear, in order and side by side,
        in the longer one.
    """
    short, long_ = sorted((name_words(a), name_words(b)), key=len)
    if not short:
        return False
    span = len(short)
    return any(long_[i:i + span] == short for i in range(len(long_) - span + 1))


def decide(a: str, b: str, shared: int) -> str | None:
    """The rule: combine name evidence and graph evidence into one decision.

    Neither is enough alone. "Granvia" / "Hotel Granvia" and "Kyoto" /
    "Kyoto Station" look the same as names; what separates them is how many
    neighbours they share in the graph (3 vs 1). One shared neighbour can
    happen by chance, so it only earns a flag.

    Args:
        a: One entity name (same type as b; the caller checks that).
        b: The other entity name.
        shared: How many neighbours the two have in common, e.g. 3.

    Returns:
        "merge" if the names contain each other and they share at least
        MERGE_MIN_SHARED (2) neighbours, "flag" if they share
        FLAG_MIN_SHARED (1), otherwise None (leave them separate).
    """
    if not contains_words(a, b):
        return None
    if shared >= MERGE_MIN_SHARED:
        return "merge"
    if shared >= FLAG_MIN_SHARED:
        return "flag"
    return None


def keep_first(a: str, b: str) -> bool:
    """When merging two entities, which one survives?

    The name with more words is more specific ("Hotel Granvia" over
    "Granvia"), so that node stays and the other is merged into it. On a
    tie, a is kept.

    Args:
        a: One entity name.
        b: The other entity name.

    Returns:
        True to keep a (and merge b into it), False to keep b.
    """
    return len(name_words(a)) >= len(name_words(b))


def keep_on_same(a: str, b: str) -> bool:
    """When the user says two entities are the same, which one survives?

    A real name over a role word ("Anna" over "sister": a role word has no
    capital), else the more specific name (keep_first).

    Args:
        a: One entity name, e.g. "sister".
        b: The other, e.g. "Anna".

    Returns:
        True to keep a (and merge b into it), False to keep b.
    """
    a_role, b_role = a == a.lower(), b == b.lower()
    if a_role != b_role:
        return b_role
    return keep_first(a, b)


def judge(candidate: dict[str, Any]) -> EntityMatch | None:
    """Turn one candidate pair from the graph into a decision.

    Applies decide() and keep_first() to a row of FIND_DUPLICATE_CANDIDATES.
    A pair already flagged isn't flagged again, but it can still be merged
    once more shared neighbours turn up.

    Args:
        candidate: One row, with a_id, a_name, b_id, b_name, shared (the
            names of the shared neighbours) and flagged (already SAME_AS?).

    Returns:
        An EntityMatch ("merged", with kept/other set; or "flagged"), or None
        if the pair should be left alone.
    """
    a, b, shared = candidate["a_name"], candidate["b_name"], candidate["shared"]
    action = decide(a, b, len(shared))
    if action == "merge":
        kept, other = (a, b) if keep_first(a, b) else (b, a)
        return EntityMatch("merged", kept, other, shared)
    if action == "flag" and not candidate["flagged"]:
        return EntityMatch("flagged", a, b, shared)
    return None


def judge_role(row: dict[str, Any]) -> list[EntityMatch]:
    """Decide what to do with a role-word person ("sister") and its named matches.

    A role word is merged only into a named person who already has that word
    as an alias ("my sister Anna" made "sister" Anna's alias). The same
    relation alone is not enough: "my brother" and Anna are both SIBLING_OF
    the user, and "mom" and "dad" both PARENT_OF; those pairs are only flagged.

    Args:
        row: From FIND_ROLE_WORD_MATCHES: role (e.g. "sister"), relation
            (e.g. "SIBLING_OF") and named (the named persons with the same
            relation to the user, e.g. [{"id": ..., "name": "Anna",
            "flagged": False, "aliased": True}]; flagged = already linked
            SAME_AS, aliased = has the role word as an alias).

    Returns:
        One "merged" match when exactly one named person has the role word as
        an alias; otherwise one "flagged" match per named person (two people
        with that alias, or none), skipping pairs already flagged. Empty if
        there is nothing to do.
    """
    evidence = [f"{row['relation']} user"]
    aliased = [n for n in row["named"] if n.get("aliased")]
    if len(aliased) == 1:
        return [EntityMatch("merged", kept=aliased[0]["name"], other=row["role"], shared=evidence)]
    return [
        EntityMatch("flagged", kept=n["name"], other=row["role"], shared=evidence)
        for n in row["named"] if not n["flagged"]
    ]


def judge_alias(row: dict[str, Any]) -> EntityMatch | None:
    """Decide what to do with an "another name for" fact ("Bob ALIAS_OF Robert").

    Args:
        row: From FIND_ALIAS_FACTS: alias (e.g. "Bob"), name (e.g. "Robert"),
            by_user (the user said it) and flagged (already linked SAME_AS).

    Returns:
        "merged" (Bob into Robert) when the user said it; "flagged" when only
        the assistant did; None when it is already flagged.
    """
    if row["by_user"]:
        return EntityMatch("merged", kept=row["name"], other=row["alias"], shared=["ALIAS_OF"])
    if row["flagged"]:
        return None
    return EntityMatch("flagged", kept=row["name"], other=row["alias"], shared=["ALIAS_OF"])


class EntityResolver:
    """Finds duplicate entities in the graph, merges the clear ones, flags the maybes."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def pending(self, user_id: str) -> list[DuplicatePair]:
        """Return the "maybe the same" pairs waiting for the user's answer.

        Args:
            user_id: Whose entities, e.g. "alice".

        Returns:
            The pairs, oldest first, each with a few facts of both. Empty if
            none are waiting.
        """
        return [DuplicatePair(**row) for row in self._db.run(cypher.PENDING_DUPLICATES, user_id=user_id)]

    def settle(self, user_id: str, a_id: str, b_id: str, same: bool) -> EntityMatch | None:
        """Answer a "maybe the same" question: merge the two, or keep them apart for good.

        Same merges them (a real name is kept over a role word, else the more
        specific name; the other becomes its alias). Different is remembered,
        so no automatic rule merges or flags the pair again; only the user
        saying so explicitly ("Bob is Robert") can still merge them. Works on
        any two of the user's entities, flagged or not.

        Args:
            user_id: Whose entities, e.g. "alice".
            a_id: One entity's id, e.g. DuplicatePair.a_id.
            b_id: The other's.
            same: True if they are one thing, False if two.

        Returns:
            "merged" (with the kept name) or "different". None if either
            entity isn't this user's, is merged away already, or both are one.
        """
        rows = self._db.run(cypher.GET_PAIR, user_id=user_id, a_id=a_id, b_id=b_id)
        if not rows:
            return None
        a, b = rows[0]["a_name"], rows[0]["b_name"]
        if not same:
            self._db.run(cypher.MARK_DIFFERENT, user_id=user_id, a_id=a_id, b_id=b_id)
            return EntityMatch("different", a, b, ["the user said so"])
        keep_a = keep_on_same(a, b)
        self._db.run(cypher.MERGE_ENTITIES, keep_id=a_id if keep_a else b_id, old_id=b_id if keep_a else a_id)
        return EntityMatch("merged", a if keep_a else b, b if keep_a else a, ["the user said so"])

    def resolve_duplicates(
        self, user_id: str, dry_run: bool = False, symmetric: Iterable[str] = ()
    ) -> list[EntityMatch]:
        """Find one user's duplicate entities: merge the clear ones, flag the maybes.

        0. Role words first: a person saved as "sister" is merged into the
           one named person who has the same relation to the user (Anna),
           or flagged with each if there are several.
        0b. "Another name for": when the user said "Bob is Robert" (a current
           ALIAS_OF fact), Bob is merged into Robert; flagged if only the
           assistant said it.
        1. Blocking: the graph proposes candidate pairs, so we never compare
           every pair of entities. A pair is a candidate if both belong to this
           user, have the same type, share at least one fact neighbour
           through current facts, (a)--(:Fact)--(n)--(:Fact)--(b), and are
           not directly related (a fact between them means two things).
        2. Each pair is judged by decide(): names inside each other + shared neighbours.
        3. Merges run one at a time, looking again after each, because a merge
           changes the graph. A merge moves the old node's mentions and facts
           to the kept one and leaves (old)-[:MERGED_INTO]->(kept).
        4. Flags link the maybes with (a)-[:SAME_AS {status: 'pending'}]-(b);
           both nodes stay.

        Run it after facts are saved: the evidence is shared neighbours, and
        a brand-new entity has none yet. It scans all of this user's entities
        each time.

        Args:
            user_id: Whose entities to check, e.g. "default". Other users'
                entities are never compared or merged.
            dry_run: True to only report what it would do, from the graph as
                it is now, without changing anything.
            symmetric: Relation types whose direction doesn't matter, e.g.
                {"SIBLING_OF"} (Ontology.symmetric_types()). A role word
                matches a named person only through the same relation in the
                same direction, or in either direction for these.

        Returns:
            What was merged and flagged (or would be, with dry_run), each with
            the shared neighbours as evidence. Empty if nothing was found.
        """
        if dry_run:
            roles = [m for row in self._db.run(cypher.FIND_ROLE_WORD_MATCHES, user_id=user_id, symmetric=list(symmetric))
                     for m in judge_role(row)]
            roles += [m for row in self._db.run(cypher.FIND_ALIAS_FACTS, user_id=user_id) if (m := judge_alias(row))]
            return roles + [m for c in self._db.run(cypher.FIND_DUPLICATE_CANDIDATES, user_id=user_id) if (m := judge(c))]

        # 0. Role words ("sister" next to Anna): merge each into its one named
        #    match, flag it when there are several. One merge at a time.
        matches: list[EntityMatch] = []
        merged_roles: set[str] = set()
        for row in self._db.run(cypher.FIND_ROLE_WORD_MATCHES, user_id=user_id, symmetric=list(symmetric)):
            if row["role_id"] in merged_roles:
                continue
            for match in judge_role(row):
                if match.action == "merged":
                    keep = next(n for n in row["named"] if n["name"] == match.kept)
                    self._db.run(cypher.MERGE_ENTITIES, keep_id=keep["id"], old_id=row["role_id"])
                    merged_roles.add(row["role_id"])
                else:
                    other = next(n for n in row["named"] if n["name"] == match.kept)
                    self._db.run(cypher.FLAG_SAME_AS, a_id=row["role_id"], b_id=other["id"], shared=match.shared)
                matches.append(match)

        # 0b. "Another name for" facts, one at a time (a merge can end another's pair).
        while True:
            rows = self._db.run(cypher.FIND_ALIAS_FACTS, user_id=user_id)
            row = next((r for r in rows if r["by_user"]), None)
            if row is None:
                break
            self._db.run(cypher.MERGE_ENTITIES, keep_id=row["name_id"], old_id=row["alias_id"])
            matches.append(judge_alias(row))
        for row in rows:  # what is left was only said by the assistant
            if (match := judge_alias(row)) is not None:
                self._db.run(cypher.FLAG_SAME_AS, a_id=row["alias_id"], b_id=row["name_id"], shared=match.shared)
                matches.append(match)

        # 1. Merges, one at a time: each merge changes the graph (the
        #    merged-away node is no longer a candidate), so look again after it.
        while True:
            candidates = self._db.run(cypher.FIND_DUPLICATE_CANDIDATES, user_id=user_id)
            pair = next((c for c in candidates if (m := judge(c)) and m.action == "merged"), None)
            if pair is None:
                break
            match = judge(pair)
            a_kept = match.kept == pair["a_name"]
            self._db.run(
                cypher.MERGE_ENTITIES,
                keep_id=pair["a_id"] if a_kept else pair["b_id"],
                old_id=pair["b_id"] if a_kept else pair["a_id"],
            )
            matches.append(match)

        # 2. Flags, from the last look (nothing left to merge).
        for c in candidates:
            match = judge(c)
            if match and match.action == "flagged":
                self._db.run(cypher.FLAG_SAME_AS, a_id=c["a_id"], b_id=c["b_id"], shared=c["shared"])
                matches.append(match)
        return matches
