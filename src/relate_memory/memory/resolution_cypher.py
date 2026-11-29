"""Cypher for entity resolution: finding and merging duplicate entities.

    (:Entity)-[:MERGED_INTO]->(:Entity)       a duplicate, merged into the kept one
    (:Entity)-[:SAME_AS {status}]-(:Entity)   maybe a duplicate, both kept for now

The rules that decide what to do with a candidate pair are in resolution.py.
"""

# Candidate pairs: one user's entities, same type, at least one shared fact neighbour.
#   (a)--(:Fact)--(n)--(:Fact)--(b)   "out through a fact to a neighbour, and back"
# This is the blocking step: instead of comparing every pair of entities
# (n*n/2 pairs), only pairs the graph already brings together are compared.
# Python then checks the names (resolution.decide).
#
# Only current facts count: a corrected fact ("Tokyo LOCATED_IN USA") was
# never true, so it can't make two entities look alike.
#
# The user's own "user" entity (the "I" in their messages) is never counted
# as a shared neighbour: it is a hub, linked to almost everything they talk
# about, so sharing it proves nothing. "I booked Kyoto" and "I visited Kyoto
# Station" must not make Kyoto and Kyoto Station look alike.
FIND_DUPLICATE_CANDIDATES = """
MATCH (a:Entity {user_id: $user_id})-[:SUBJECT_OF|OBJECT]-(fa:Fact)-[:SUBJECT_OF|OBJECT]-(n:Entity)
      -[:SUBJECT_OF|OBJECT]-(fb:Fact)-[:SUBJECT_OF|OBJECT]-(b:Entity {user_id: $user_id})
WHERE n.key <> 'user'
  AND fa <> fb AND a <> n AND b <> n
  AND fa.valid_until IS NULL AND fb.valid_until IS NULL   // ended facts are no evidence
  AND a.type = b.type
  AND elementId(a) < elementId(b)        // each pair once, not (a,b) and (b,a)
  // a fact between them means two things
  AND NOT EXISTS { (a)-[:SUBJECT_OF|OBJECT]-(:Fact)-[:SUBJECT_OF|OBJECT]-(b) }
  // the user said they are different
  AND NOT EXISTS { (a)-[:SAME_AS {status: 'different'}]-(b) }
WITH a, b, collect(DISTINCT n.name) AS shared
OPTIONAL MATCH (a)-[same:SAME_AS]-(b)
RETURN a.id AS a_id, a.name AS a_name, b.id AS b_id, b.name AS b_name,
       shared, same IS NOT NULL AS flagged
ORDER BY size(shared) DESC
"""

# "Another name for": a current ALIAS_OF fact ("Bob ALIAS_OF Robert") says the
# two are one person. Without this rule the fact would block merging, since a
# fact between two entities normally means they are two things. by_user: the
# user said it (the assistant's guess alone only flags the pair). The user's
# own entity is always the one kept: "user ALIAS_OF Bob" ("call me Bob") makes
# Bob another name of the user, never the other way round.
FIND_ALIAS_FACTS = """
MATCH (a:Entity {user_id: $user_id})-[:SUBJECT_OF]->(f:Fact {type: 'ALIAS_OF'})-[:OBJECT]->(b:Entity {user_id: $user_id})
WHERE f.valid_until IS NULL AND a <> b
  AND NOT (a)-[:MERGED_INTO]->() AND NOT (b)-[:MERGED_INTO]->()
WITH f, CASE WHEN a.key = 'user' THEN b ELSE a END AS alias, CASE WHEN a.key = 'user' THEN a ELSE b END AS name
RETURN alias.id AS alias_id, alias.name AS alias, name.id AS name_id, name.name AS name,
       coalesce(f.user_support, 0) > 0 AS by_user,
       EXISTS { (alias)-[:SAME_AS]-(name) } AS flagged
"""

# Combine duplicate Fact f into Fact same (both say the same thing), then
# delete f. Every link to f (sources, answers that used it, replacements)
# moves to same. Used by MERGE_ENTITIES (needs f and same).
# - Counts add up, but a message that stated both copies counts once.
# - If either copy is current, the combined fact is current: it starts when
#   the current copy started (the earlier one if both are), and it loses
#   the old copy's ending and "replaced by" links.
# - If both ended: from the earlier start to the later end, ended as the
#   later one ended.
COMBINE_FACTS = """CALL (f, same) {
    WITH f, same,
         f.valid_until IS NULL AS f_current, same.valid_until IS NULL AS same_current,
         coalesce(f.valid_until > same.valid_until, false) AS f_later,
         coalesce(f.valid_from < same.valid_from, same.valid_from IS NULL) AS f_earlier,
         COLLECT { MATCH (m:Message)-[:STATES]->(f) WHERE (m)-[:STATES]->(same) RETURN m.role } AS both
    WITH f, same, f_current, same_current, f_later, f_earlier, both, f_current OR same_current AS current
    SET same.support = same.support + f.support - size(both),
        same.user_support = same.user_support + f.user_support - size([r IN both WHERE r = 'user']),
        same.assistant_support = same.assistant_support + f.assistant_support
                                 - size([r IN both WHERE r = 'assistant']),
        same.confidence = CASE WHEN f.confidence > same.confidence THEN f.confidence ELSE same.confidence END,
        same.valid_from = CASE
            WHEN f_current AND NOT same_current THEN f.valid_from
            WHEN same_current AND NOT f_current THEN same.valid_from
            WHEN f_earlier THEN f.valid_from ELSE same.valid_from END,
        same.valid_until = CASE WHEN current THEN null WHEN f_later THEN f.valid_until ELSE same.valid_until END,
        same.ended = CASE WHEN current THEN null WHEN f_later THEN f.ended ELSE same.ended END,
        same.ended_by_message = CASE WHEN current THEN null
                                     WHEN f_later THEN f.ended_by_message ELSE same.ended_by_message END,
        same.updated_at = datetime()
    WITH f, same, current
    CALL (f, same) {
      MATCH (m:Message)-[r:STATES]->(f)
      MERGE (m)-[moved:STATES]->(same)
      SET moved.evidence = coalesce(moved.evidence, r.evidence)  // keep the quote
      DELETE r
    }
    CALL (f, same) { MATCH (st:ReasoningStep)-[r:USED_FACT]->(f) MERGE (st)-[:USED_FACT]->(same) DELETE r }
    // A current fact has not been replaced: its old "replaced by" links go.
    CALL (same, current) { MATCH (same)-[r:SUPERSEDED_BY]->(:Fact) WHERE current DELETE r }
    CALL (f, same, current) {
      MATCH (f)-[r:SUPERSEDED_BY]->(n:Fact) WHERE n <> same AND NOT current
      MERGE (same)-[:SUPERSEDED_BY]->(n) DELETE r
    }
    CALL (f, same) { MATCH (p:Fact)-[r:SUPERSEDED_BY]->(f) WHERE p <> same MERGE (p)-[:SUPERSEDED_BY]->(same) DELETE r }
    DETACH DELETE f
  }"""

# Merge $old_id into $keep_id. Relationships are MOVED, not copied, so the
# graph stays clean for every later query (no double counting). The old node
# stays behind as a marker: (old)-[:MERGED_INTO]->(keep).
#
# CALL (old, keep) { ... } runs a small block once per row with those two
# variables, like calling a function. Each block moves one kind of relationship.
#
# FINISH: a block that ends with another CALL must end with FINISH. Relate
# (1.3.0) otherwise passes on the inner CALL's rows instead of the one outer
# row: no facts to move -> no row -> every later block silently skipped.
MERGE_ENTITIES = """
MATCH (old:Entity {id: $old_id}), (keep:Entity {id: $keep_id})

// 1. Messages that mentioned the old name now mention the kept entity.
CALL (old, keep) {
  MATCH (m:Message)-[r:MENTIONS]->(old)
  MERGE (m)-[:MENTIONS]->(keep)
  DELETE r
}

// 1b. Reasoning steps that used old now point at keep, so "most used"
//     counts one entity, not two.
CALL (old, keep) {
  MATCH (s:ReasoningStep)-[r:TOUCHED]->(old)
  MERGE (s)-[:TOUCHED]->(keep)
  DELETE r
}

// 2. Facts where old is the subject move to keep: (keep)-[:SUBJECT_OF]->(fact).
//    If keep already has the same fact (Anna RECOMMENDED both copies), the
//    two Fact nodes are combined into keep's one (see COMBINE_FACTS).
CALL (old, keep) {
  MATCH (old)-[link:SUBJECT_OF]->(f:Fact)-[:OBJECT]->(other:Entity)
  WHERE other <> keep
  OPTIONAL MATCH (keep)-[:SUBJECT_OF]->(same:Fact {type: f.type})-[:OBJECT]->(other)
  FOREACH (_ IN CASE WHEN same IS NULL THEN [1] ELSE [] END |
    CREATE (keep)-[:SUBJECT_OF]->(f)
    DELETE link)
  WITH f, same WHERE same IS NOT NULL
  __COMBINE_FACTS__
  FINISH  // see "FINISH" above MERGE_ENTITIES
}

// 3. Facts where old is the object: the same, other end.
CALL (old, keep) {
  MATCH (other:Entity)-[:SUBJECT_OF]->(f:Fact)-[link:OBJECT]->(old)
  WHERE other <> keep
  OPTIONAL MATCH (other)-[:SUBJECT_OF]->(same:Fact {type: f.type})-[:OBJECT]->(keep)
  FOREACH (_ IN CASE WHEN same IS NULL THEN [1] ELSE [] END |
    CREATE (f)-[:OBJECT]->(keep)
    DELETE link)
  WITH f, same WHERE same IS NOT NULL
  __COMBINE_FACTS__
  FINISH  // see "FINISH" above MERGE_ENTITIES
}

// 3b. Value facts of old (no object: "meeting SCHEDULED_AT 16:30") move to
//     keep; the same value already on keep is combined with it.
CALL (old, keep) {
  MATCH (old)-[link:SUBJECT_OF]->(f:Fact)
  WHERE f.value_key IS NOT NULL
  OPTIONAL MATCH (keep)-[:SUBJECT_OF]->(same:Fact {value_key: f.value_key})
  FOREACH (_ IN CASE WHEN same IS NULL THEN [1] ELSE [] END |
    CREATE (keep)-[:SUBJECT_OF]->(f)
    DELETE link)
  WITH f, same WHERE same IS NOT NULL
  __COMBINE_FACTS__
  FINISH  // see "FINISH" above MERGE_ENTITIES
}

// 4. "Maybe the same" links: old's move to keep; one between old and keep is
//    now answered, so it goes. The user's "different" wins over "pending".
CALL (old, keep) {
  MATCH (old)-[s:SAME_AS]-(other:Entity)
  FOREACH (_ IN CASE WHEN other <> keep THEN [1] ELSE [] END |
    MERGE (keep)-[n:SAME_AS]-(other)
      ON CREATE SET n += properties(s)
      ON MATCH SET n.status = CASE WHEN s.status = 'different' THEN 'different' ELSE n.status END)
  DELETE s
}

// 5. Anything merged into old earlier now points straight at keep,
//    so a name is never more than one MERGED_INTO hop from its entity.
CALL (old, keep) {
  MATCH (earlier:Entity)-[r:MERGED_INTO]->(old)
  MERGE (earlier)-[:MERGED_INTO]->(keep)
  DELETE r
}

// 6. Remember the old name on keep, and leave the marker.
// Each alias once, ignoring case ("sister" and "Sister" are one alias).
WITH old, keep, [a IN coalesce(keep.aliases, []) + old.name + coalesce(old.aliases, [])
                 WHERE toLower(trim(a)) <> keep.key | a] AS all_aliases
SET keep.aliases = reduce(kept = [], a IN all_aliases |
        CASE WHEN toLower(trim(a)) IN [k IN kept | toLower(trim(k))] THEN kept ELSE kept + a END),
    old.merged_at = datetime()
SET keep.alias_keys = [a IN keep.aliases | toLower(trim(a))]
WITH old, keep
MERGE (old)-[:MERGED_INTO]->(keep)
RETURN old.name AS old_name, keep.name AS keep_name
""".replace("__COMBINE_FACTS__", COMBINE_FACTS)

# Role words: a person saved under a word for their relation to the user
# ("sister") instead of a name, next to a named person with the same relation
# (Anna). Both have a current fact of the same type with the user, in the
# same direction ("mom PARENT_OF user", "Linda PARENT_OF user"); for a
# symmetric relation ($symmetric) the direction doesn't matter ("sister
# SIBLING_OF user", "user SIBLING_OF Anna"). Otherwise "mom PARENT_OF user"
# would match "user PARENT_OF Lily", the user's daughter.
#
# A role word is told apart from a name by its letters: "sister" has no
# capital, "Anna" has one. Simple, and wrong for a name typed in lower case.
# For each role-word person and relation, returns every named match, and
# whether that person already has the role word as an alias ("my sister
# Anna" gave Anna the alias "sister"). Only that is proof: "my brother" has
# the same relation (SIBLING_OF) as Anna but is someone else.
FIND_ROLE_WORD_MATCHES = """
MATCH (u:Entity {user_id: $user_id, key: 'user'})
MATCH (r:Entity {user_id: $user_id, type: 'PERSON'})-[:SUBJECT_OF|OBJECT]-(fr:Fact)-[:SUBJECT_OF|OBJECT]-(u)
WHERE r <> u AND fr.valid_until IS NULL AND r.name = toLower(r.name)
  AND NOT (r)-[:MERGED_INTO]->()
MATCH (n:Entity {user_id: $user_id, type: 'PERSON'})-[:SUBJECT_OF|OBJECT]-(fn:Fact {type: fr.type})-[:SUBJECT_OF|OBJECT]-(u)
WHERE n <> r AND n <> u AND fn.valid_until IS NULL AND n.name <> toLower(n.name)
  AND NOT (n)-[:MERGED_INTO]->()
  AND NOT EXISTS { (r)-[:SAME_AS {status: 'different'}]-(n) }  // the user said: someone else
  AND (fr.type IN $symmetric
       OR EXISTS { (u)-[:SUBJECT_OF]->(fr) } = EXISTS { (u)-[:SUBJECT_OF]->(fn) })
WITH r, fr.type AS relation,
     collect(DISTINCT {id: n.id, name: n.name, flagged: EXISTS { (r)-[:SAME_AS]-(n) },
                       aliased: r.key IN coalesce(n.alias_keys, [])}) AS named
RETURN r.id AS role_id, r.name AS role, relation, named
ORDER BY role
"""

# "Maybe the same": keep both, link them for later review.
FLAG_SAME_AS = """
MATCH (a:Entity {id: $a_id}), (b:Entity {id: $b_id})
MERGE (a)-[s:SAME_AS]-(b)
  ON CREATE SET s.status = 'pending', s.shared = $shared, s.created_at = datetime()
"""

# The "maybe the same" pairs waiting for the user's answer, oldest first, each
# with a few current facts of both, so they can be told apart. A SAME_AS link
# is 'pending' until answered: "same" merges the two (the link goes),
# "different" keeps the link with status 'different', so no rule merges or
# flags the pair again.
PENDING_DUPLICATES = """
MATCH (a:Entity {user_id: $user_id})-[s:SAME_AS]->(b:Entity {user_id: $user_id})
WHERE coalesce(s.status, 'pending') = 'pending'
  AND NOT (a)-[:MERGED_INTO]->() AND NOT (b)-[:MERGED_INTO]->()
RETURN a.id AS a_id, a.name AS a_name, b.id AS b_id, b.name AS b_name, a.type AS type,
       coalesce(s.shared, []) AS shared, s.created_at AS flagged_at,
       COLLECT { MATCH (x:Entity)-[:SUBJECT_OF]->(f:Fact)-[:OBJECT]->(y:Entity)
                 WHERE (x = a OR y = a) AND f.valid_until IS NULL
                 RETURN x.name + ' ' + f.type + ' ' + y.name LIMIT 3 } AS a_facts,
       COLLECT { MATCH (x:Entity)-[:SUBJECT_OF]->(f:Fact)-[:OBJECT]->(y:Entity)
                 WHERE (x = b OR y = b) AND f.valid_until IS NULL
                 RETURN x.name + ' ' + f.type + ' ' + y.name LIMIT 3 } AS b_facts
ORDER BY flagged_at
"""

# Both entities of a pair, if both are this user's and not merged away.
GET_PAIR = """
MATCH (a:Entity {id: $a_id, user_id: $user_id}), (b:Entity {id: $b_id, user_id: $user_id})
WHERE a <> b AND NOT (a)-[:MERGED_INTO]->() AND NOT (b)-[:MERGED_INTO]->()
RETURN a.name AS a_name, b.name AS b_name
"""

# The user's answer "different": kept on the pair's SAME_AS link (made if the
# pair was never flagged), so no rule merges or flags it again.
MARK_DIFFERENT = """
MATCH (a:Entity {id: $a_id, user_id: $user_id}), (b:Entity {id: $b_id, user_id: $user_id})
MERGE (a)-[s:SAME_AS]-(b)
  ON CREATE SET s.shared = [], s.created_at = datetime()
SET s.status = 'different', s.answered_at = datetime()
RETURN count(s) AS marked
"""
