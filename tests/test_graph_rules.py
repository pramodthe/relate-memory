"""Graph rules found in code reviews: role-word merges, combining facts, isolation, deletion.

Each test builds a small graph by hand and checks one rule, so a later change
can't quietly undo an earlier fix.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from relate_memory import MemoryClient, MemoryConfig
from relate_memory.memory import resolution_cypher as rc

from .conftest import HashEmbedder

U, OTHER = "u1", "u2"

BUILD = """
CREATE (u:User {id: $u})
CREATE (u)-[:HAS_CONVERSATION]->(c:Conversation {id: randomUUID(), session_id: 'rv-1'})
CREATE (u)-[:HAS_CONVERSATION]->(:Conversation {id: randomUUID(), session_id: 'rv-empty'})
CREATE (c)-[:HAS_MESSAGE]->(m1:Message {id: 'rv-m1', role: 'user', content: 'x', position: 0,
                                         created_at: datetime('2024-03-01T10:00:00Z')})
CREATE (m1)-[:HAS_CHUNK]->(:Chunk {text: 'x'})
WITH m1
UNWIND [['user','user'],['mom','mom'],['lily','Lily'],['sister','sister'],['anna','Anna'],
        ['hotel granvia','Hotel Granvia'],['the granvia','the granvia']] AS e
CREATE (n:Entity {id: randomUUID(), user_id: $u, key: e[0], name: e[1],
                  type: CASE WHEN e[0] CONTAINS 'granvia' THEN 'LOCATION' ELSE 'PERSON' END})
WITH m1, collect(n) AS ns
WITH m1, ns[0] AS me, ns[1] AS mom, ns[2] AS lily, ns[3] AS sis, ns[4] AS anna, ns[5] AS ha, ns[6] AS hb
CREATE (mom)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: $u, type: 'PARENT_OF'})-[:OBJECT]->(me)
CREATE (me)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: $u, type: 'PARENT_OF'})-[:OBJECT]->(lily)
CREATE (sis)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: $u, type: 'SIBLING_OF'})-[:OBJECT]->(me)
CREATE (me)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: $u, type: 'SIBLING_OF'})-[:OBJECT]->(anna)
CREATE (anna)-[:SUBJECT_OF]->(fa:Fact {id: 'rv-fa', user_id: $u, type: 'RECOMMENDED', support: 2, user_support: 2,
        assistant_support: 0, confidence: 0.8, valid_from: datetime('2024-02-01T00:00:00Z')})-[:OBJECT]->(ha)
CREATE (anna)-[:SUBJECT_OF]->(fb:Fact {id: 'rv-fb', user_id: $u, type: 'RECOMMENDED', support: 1, user_support: 1,
        assistant_support: 0, confidence: 0.9, valid_from: datetime('2024-01-01T00:00:00Z'),
        valid_until: datetime('2024-01-15T00:00:00Z'), ended: 'changed', ended_by_message: 'rv-m1'})-[:OBJECT]->(hb)
CREATE (fb)-[:SUPERSEDED_BY]->(:Fact {id: 'rv-fx', user_id: $u, type: 'RECOMMENDED'})
CREATE (m1)-[:STATES]->(fa), (m1)-[:STATES]->(fb)
CREATE (:ReasoningStep {id: 'rv-step', user_id: $u})-[:TOUCHED]->(hb)
"""
OTHER_USER = """
CREATE (:User {id: $o})-[:HAS_CONVERSATION]->(:Conversation {id: randomUUID(), session_id: 'rv-o'})
       -[:HAS_MESSAGE]->(:Message {id: 'rv-om', role: 'user', content: 'y', position: 0, created_at: datetime()})
"""


@pytest.fixture
def client():
    """A MemoryClient on an in-memory database holding the hand-built graph."""
    with MemoryClient(MemoryConfig(":memory:"), embedder=HashEmbedder()) as c:
        c.db.run(BUILD, u=U)
        c.db.run(OTHER_USER, o=OTHER)
        yield c


def count(client: MemoryClient, query: str, **params) -> int:
    return client.db.run(query, **params)[0]["c"]


def test_role_word_merges_only_in_the_same_direction(client: MemoryClient) -> None:
    found = " ".join(str(m) for m in client.long_term.resolver.resolve_duplicates(U, dry_run=True,
                                                                                  symmetric={"SIBLING_OF"}))
    assert "sister" in found and "Anna" in found        # symmetric: either direction
    assert "mom" not in found                           # PARENT_OF: mom is not Lily
    strict = client.long_term.resolver.resolve_duplicates(U, dry_run=True)
    assert not any("sister" in str(m) for m in strict)  # without symmetric types, no match


def test_merging_combines_duplicate_facts(client: MemoryClient) -> None:
    ids = {r["k"]: r["id"] for r in client.db.run("MATCH (e:Entity {user_id: $u}) RETURN e.key AS k, e.id AS id", u=U)}
    client.db.run(rc.MERGE_ENTITIES, old_id=ids["the granvia"], keep_id=ids["hotel granvia"])
    fa = client.db.run("""MATCH (f:Fact {id: 'rv-fa'}) RETURN f.support AS s, f.user_support AS us,
                          f.valid_until AS vu, f.ended AS ended, f.ended_by_message AS ebm, f.valid_from AS vf,
                          COUNT { (f)-[:SUPERSEDED_BY]->() } AS sup, COUNT { ()-[:STATES]->(f) } AS states""")[0]
    assert fa["vu"] is None and fa["ended"] is None and fa["ebm"] is None  # current, no ending left
    assert fa["sup"] == 0                                                  # no "replaced by" on a current fact
    assert (fa["s"], fa["us"]) == (2, 2)                                   # one message counts once
    assert str(fa["vf"]).startswith("2024-02-01")                          # starts with the current copy
    assert fa["states"] == 1
    assert not client.db.run("MATCH (f:Fact {id: 'rv-fb'}) RETURN f")      # old copy deleted
    touched = client.db.run("MATCH (:ReasoningStep {id: 'rv-step'})-[:TOUCHED]->(e) RETURN e.name AS n")
    assert [r["n"] for r in touched] == ["Hotel Granvia"]


def test_merge_with_nothing_to_move_still_finishes(client: MemoryClient) -> None:
    # Relate 1.3.0 (relatedb/relate#921): a block ending in a nested CALL lost
    # the row when it had nothing to move; FINISH keeps later blocks running.
    ids = {r["k"]: r["id"] for r in client.db.run("MATCH (e:Entity {user_id: $u}) RETURN e.key AS k, e.id AS id", u=U)}
    client.db.run(rc.MERGE_ENTITIES, old_id=ids["lily"], keep_id=ids["anna"])
    assert count(client, "MATCH (:Entity {key: 'lily'})-[:MERGED_INTO]->(:Entity {key: 'anna'}) RETURN count(*) AS c") == 1
    aliases = client.db.run("MATCH (e:Entity {key: 'anna'}) RETURN e.aliases AS a")[0]["a"]
    assert "Lily" in aliases


def test_a_trace_without_steps_returns_its_id(client: MemoryClient) -> None:
    # The same Relate bug once made this return nothing.
    trace = client.reasoning.record_trace(U, "rv-1", "task", "out", True, [], datetime.now(timezone.utc), "rv-m1")
    assert trace


def test_a_trace_links_only_its_own_users_message(client: MemoryClient) -> None:
    now = datetime.now(timezone.utc)
    own = client.reasoning.record_trace(U, "rv-1", "task", "out", True, [], now, "rv-m1")
    foreign = client.reasoning.record_trace(U, "rv-1", "task", "out", True, [], now, "rv-om")
    linked = "MATCH (:ReasoningTrace {id: $t})-[:INITIATED_BY]->(m) RETURN count(m) AS c"
    assert count(client, linked, t=own) == 1
    assert count(client, linked, t=foreign) == 0


def test_delete_unmentioned_keeps_other_users(client: MemoryClient) -> None:
    client.db.run("CREATE (:Entity {id: randomUUID(), user_id: $o, key: 'zed', name: 'Zed', type: 'PERSON'})", o=OTHER)
    client.long_term.entities.delete_unmentioned(U)
    assert count(client, "MATCH (e:Entity {user_id: $o, key: 'zed'}) RETURN count(e) AS c", o=OTHER) == 1


def test_delete_user_removes_everything_of_one_user(client: MemoryClient) -> None:
    client.delete_user(U)
    assert count(client, "MATCH (n {user_id: $u}) RETURN count(n) AS c", u=U) == 0
    assert count(client, "MATCH (c:Conversation) WHERE c.session_id IN ['rv-1','rv-empty'] RETURN count(c) AS c") == 0
    assert count(client, "MATCH (u:User {id: $u}) RETURN count(u) AS c", u=U) == 0
    assert count(client, "MATCH (:User {id: $o})-->(:Conversation)-->(m:Message) RETURN count(m) AS c", o=OTHER) == 1


def _add_person(client: MemoryClient, key: str, name: str, relation: str, to_user: bool = False) -> None:
    """A person with one current fact to the user: (person)-[relation]->(user), or the other way."""
    pattern = "(u)-[:SUBJECT_OF]->(f)-[:OBJECT]->(p)" if to_user else "(p)-[:SUBJECT_OF]->(f)-[:OBJECT]->(u)"
    client.db.run(f"""
        MATCH (u:Entity {{user_id: $u, key: 'user'}})
        CREATE (p:Entity {{id: randomUUID(), user_id: $u, key: $key, name: $name, type: 'PERSON'}})
        CREATE (f:Fact {{id: randomUUID(), user_id: $u, type: $relation}})
        CREATE {pattern}""", u=U, key=key, name=name, relation=relation)


def actions(matches) -> set[tuple[str, str, str]]:
    return {(m.action, m.other, m.kept) for m in matches}


def test_a_role_word_merges_only_into_the_person_with_that_alias(client: MemoryClient) -> None:
    # "my sister Anna" made "sister" Anna's alias: a later "sister" is Anna.
    client.db.run("MATCH (e:Entity {user_id: $u, key: 'anna'}) SET e.aliases = ['sister'], e.alias_keys = ['sister']", u=U)
    found = actions(client.long_term.resolver.resolve_duplicates(U, symmetric={"SIBLING_OF"}))
    assert ("merged", "sister", "Anna") in found


def test_a_different_relative_with_the_same_relation_is_never_merged(client: MemoryClient) -> None:
    # "my brother" is SIBLING_OF the user like Anna, but Anna's alias is "sister": only flagged.
    client.db.run("MATCH (e:Entity {user_id: $u, key: 'anna'}) SET e.aliases = ['sister'], e.alias_keys = ['sister']", u=U)
    _add_person(client, "brother", "brother", "SIBLING_OF")
    found = actions(client.long_term.resolver.resolve_duplicates(U, symmetric={"SIBLING_OF"}))
    assert ("merged", "brother", "Anna") not in found and ("flagged", "brother", "Anna") in found
    assert client.db.run("MATCH (e:Entity {user_id: $u, key: 'brother'}) WHERE NOT (e)-[:MERGED_INTO]->() RETURN e", u=U)


def test_mom_and_dad_are_not_merged_into_the_one_named_parent(client: MemoryClient) -> None:
    # "mom" (in the graph) and "dad" are both PARENT_OF the user, like Linda, who has no alias.
    _add_person(client, "dad", "dad", "PARENT_OF")
    _add_person(client, "linda", "Linda", "PARENT_OF")
    found = actions(client.long_term.resolver.resolve_duplicates(U))
    assert not any(a == "merged" for a, _, _ in found)
    assert {("flagged", "mom", "Linda"), ("flagged", "dad", "Linda")} <= found


def test_merging_keeps_the_quote_of_each_message(client: MemoryClient) -> None:
    # A second message stated only the copy that goes; its quote moves with it.
    client.db.run("""MATCH (c:Conversation {session_id: 'rv-1'}), (fb:Fact {id: 'rv-fb'})
                     CREATE (c)-[:HAS_MESSAGE]->(m2:Message {id: 'rv-m2', role: 'user', content: 'Anna loved the granvia',
                                                             position: 1, created_at: datetime('2024-03-02T10:00:00Z')})
                     CREATE (m2)-[:STATES {evidence: 'Anna loved the granvia'}]->(fb)""")
    ids = {r["k"]: r["id"] for r in client.db.run("MATCH (e:Entity {user_id: $u}) RETURN e.key AS k, e.id AS id", u=U)}
    client.db.run(rc.MERGE_ENTITIES, old_id=ids["the granvia"], keep_id=ids["hotel granvia"])
    quotes = client.db.run("MATCH (:Message {id: 'rv-m2'})-[s:STATES]->(:Fact {id: 'rv-fa'}) RETURN s.evidence AS e")
    assert [r["e"] for r in quotes] == ["Anna loved the granvia"]


def _brother_flagged(client: MemoryClient):
    """'brother' (SIBLING_OF the user) flagged as maybe Anna, who has the alias 'sister'."""
    client.db.run("MATCH (e:Entity {user_id: $u, key: 'anna'}) SET e.aliases = ['sister'], e.alias_keys = ['sister']", u=U)
    _add_person(client, "brother", "brother", "SIBLING_OF")
    client.long_term.resolver.resolve_duplicates(U, symmetric={"SIBLING_OF"})
    return next(p for p in client.long_term.resolver.pending(U) if {p.a_name, p.b_name} == {"brother", "Anna"})


def test_pending_pairs_are_listed_with_facts_to_tell_them_apart(client: MemoryClient) -> None:
    pair = _brother_flagged(client)
    facts = pair.a_facts + pair.b_facts
    assert pair.type == "PERSON" and "Anna RECOMMENDED Hotel Granvia" in facts
    assert client.long_term.resolver.pending(OTHER) == []


def test_different_is_remembered_and_never_merged_or_flagged_again(client: MemoryClient) -> None:
    pair = _brother_flagged(client)
    assert client.long_term.resolver.settle(U, pair.a_id, pair.b_id, same=False).action == "different"
    assert all({p.a_name, p.b_name} != {"brother", "Anna"} for p in client.long_term.resolver.pending(U))
    # Even with the evidence the role-word rule would merge on, the pair stays apart.
    client.db.run("MATCH (e:Entity {user_id: $u, key: 'anna'}) SET e.alias_keys = ['sister', 'brother']", u=U)
    found = client.long_term.resolver.resolve_duplicates(U, symmetric={"SIBLING_OF"})
    assert not any({m.kept, m.other} == {"brother", "Anna"} for m in found)


def test_same_merges_into_the_real_name(client: MemoryClient) -> None:
    pair = _brother_flagged(client)
    match = client.long_term.resolver.settle(U, pair.a_id, pair.b_id, same=True)
    assert (match.action, match.kept, match.other) == ("merged", "Anna", "brother")
    aliases = client.db.run("MATCH (e:Entity {user_id: $u, key: 'anna'}) RETURN e.aliases AS a", u=U)[0]["a"]
    assert "brother" in aliases
    assert client.long_term.resolver.settle(U, pair.a_id, pair.b_id, same=True) is None  # already merged


def test_different_also_stops_a_clear_name_merge(client: MemoryClient) -> None:
    # "the granvia" / "Hotel Granvia" would be merged once they share 2 neighbours: the user's "different" stops it.
    ids = {r["k"]: r["id"] for r in client.db.run("MATCH (e:Entity {user_id: $u}) RETURN e.key AS k, e.id AS id", u=U)}
    client.long_term.resolver.settle(U, ids["the granvia"], ids["hotel granvia"], same=False)
    client.db.run("""
        MATCH (a:Entity {user_id: $u, key: 'hotel granvia'}), (b:Entity {user_id: $u, key: 'the granvia'}),
              (n1:Entity {user_id: $u, key: 'lily'}), (n2:Entity {user_id: $u, key: 'mom'})
        CREATE (a)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: $u, type: 'NEAR'})-[:OBJECT]->(n1)
        CREATE (b)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: $u, type: 'NEAR'})-[:OBJECT]->(n1)
        CREATE (a)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: $u, type: 'NEAR'})-[:OBJECT]->(n2)
        CREATE (b)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: $u, type: 'NEAR'})-[:OBJECT]->(n2)""", u=U)
    found = client.long_term.resolver.resolve_duplicates(U)
    assert not any("granvia" in m.other.lower() for m in found if m.action == "merged")


def test_settle_refuses_another_users_entities(client: MemoryClient) -> None:
    ids = {r["k"]: r["id"] for r in client.db.run("MATCH (e:Entity {user_id: $u}) RETURN e.key AS k, e.id AS id", u=U)}
    assert client.long_term.resolver.settle(OTHER, ids["anna"], ids["sister"], same=True) is None
