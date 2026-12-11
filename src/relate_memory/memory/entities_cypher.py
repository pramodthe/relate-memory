"""Cypher for long-term memory: entities and the facts between them.

    (:Message)-[:MENTIONS]->(:Entity)          who/what a message talks about
    (:Entity)-[:SUBJECT_OF]->(:Fact {type})-[:OBJECT]->(:Entity)
                                               a fact: "Anna RECOMMENDED Hotel Granvia"
    (:Entity)-[:SUBJECT_OF]->(:Fact {type, value, unit})
                                               a value fact: "meeting SCHEDULED_AT 2024-03-22 16:30"
    (:Message)-[:STATES]->(:Fact)              the messages that said it (provenance)
    (:Fact)-[:SUPERSEDED_BY]->(:Fact)          the fact that replaced it
    (:ReasoningStep)-[:USED_FACT]->(:Fact)     answers that relied on it (reasoning_cypher.py)

Why is a fact a NODE and not a relationship (Anna)-[:RECOMMENDED]->(Hotel)?
A relationship can only connect its two entities. A fact needs more links:
to the messages that stated it, to the fact that replaced it, to the answers
that used it. A node can have all of them. (This is called reification; the
price is one more hop: Anna -> Fact -> Hotel.)

Facts change over time. A fact is current while `valid_until` is null. When
the user changes or corrects it, it is ended, not deleted:

    valid_from    when it became current: when the message that said it was written
    valid_until   when it stopped being current (null = current): when the
                  message that changed or corrected it was written
    ended         "changed" (it was true until then: a new job)
                  or "corrected" (it was never true: the user misspoke)
    SUPERSEDED_BY the fact that took its place, if there was one
"""

from relate_memory.graph.schema import ENTITY_FULLTEXT_INDEX

from .conversations_cypher import MESSAGE_COLUMNS

# --- Long-term: entities --------------------------------------------------------
#
# Long-term memory is not tied to one conversation: the same Entity node is
# shared by every message, in every session, that mentions it.

ENTITY_COLUMNS = "e.id AS id, e.name AS name, e.type AS type"

# Link one message to the entities found in it.
#
# $entities is a list of maps: [{name: "Kyoto", type: "LOCATION"}, ...]
# UNWIND turns that list into one row per entity, so the lines after it run
# once for each entity (like a for loop).
#
# Entities are per user: an entity is identified by (user_id, key), so two
# users' "Anna" are two different nodes. The user is the owner of the
# message, found through the graph, so a caller can't file it under someone else.
ADD_MENTIONS = f"""
MATCH (u:User)-[:HAS_CONVERSATION]->(:Conversation)-[:HAS_MESSAGE]->(m:Message {{id: $message_id}})
UNWIND $entities AS entity

// MERGE = find the entity by (user, key), or create it the first time it is seen.
// ON CREATE only runs for a new node, so the first spelling and type are kept.
MERGE (e:Entity {{user_id: u.id, key: toLower(trim(entity.name))}})
  ON CREATE SET e.id = randomUUID(),
                e.name = entity.name,
                e.type = entity.type,
                e.created_at = datetime()

// If this name was merged into another entity, link to that one instead
// ("Granvia" -[:MERGED_INTO]-> "Hotel Granvia"). coalesce = the first non-null.
WITH m, e, entity
OPTIONAL MATCH (e)-[:MERGED_INTO]->(kept:Entity)
WITH m, coalesce(kept, e) AS e, entity

// Other words for it ("sister" for Anna), each once; alias_keys is the
// lower-case form that lookups by name compare against.
WITH m, e, [a IN coalesce(e.aliases, []) + coalesce(entity.aliases, [])
            WHERE toLower(trim(a)) <> e.key | a] AS all_aliases
SET e.aliases = reduce(kept = [], a IN all_aliases |
        CASE WHEN toLower(trim(a)) IN [k IN kept | toLower(trim(k))] THEN kept ELSE kept + a END)
SET e.alias_keys = [a IN e.aliases | toLower(trim(a))]

// MERGE on the relationship too, so saying "Kyoto" twice links only once.
MERGE (m)-[:MENTIONS]->(e)
RETURN DISTINCT {ENTITY_COLUMNS}
"""

# Find one user's entity by name or alias, following MERGED_INTO to the one
# that is kept. Used by every lookup by name, so "Granvia" still works after
# the merge, and "sister" finds Anna. An alias two people share ("friend")
# finds both, so the caller can see the name is ambiguous.
FIND_BY_NAME = """
CALL () {
  MATCH (n:Entity {user_id: $user_id, key: toLower(trim($name))}) RETURN n
  UNION
  MATCH (n:Entity {user_id: $user_id}) WHERE toLower(trim($name)) IN n.alias_keys RETURN n
}
OPTIONAL MATCH (n)-[:MERGED_INTO]->(kept:Entity)
WITH DISTINCT coalesce(kept, n) AS e
"""

# The entities a set of messages mention, each once.
GET_MESSAGE_ENTITIES = f"""
MATCH (m:Message)-[:MENTIONS]->(e:Entity)
WHERE m.id IN $message_ids
RETURN DISTINCT {ENTITY_COLUMNS}
ORDER BY name
"""

# Every message that mentions an entity, in any session, oldest first.
# This is the hop short-term memory can't do: entity -> messages anywhere.
GET_ENTITY_MENTIONS = f"""
{FIND_BY_NAME}
MATCH (c:Conversation)-[:HAS_MESSAGE]->(m:Message)-[:MENTIONS]->(e)
RETURN {MESSAGE_COLUMNS}, c.session_id AS session_id
ORDER BY m.created_at, m.position
"""

# Find entities by the WORDS in their name, with their best facts.
# Never loads every entity: the full-text index returns only the matches.
#
#   $search  "granvia OR museum"   (built from the message, see EntityMemory.search)
#   $limit   how many entities     $facts  how many facts each
#
# A merged-away name ("Granvia") still matches; MERGED_INTO then leads to
# the entity it became, so the result is "Hotel Granvia", once.
#
# The index holds every user's entities, so this user's own are matched first
# and SEARCH ranks only those.
SEARCH_ENTITIES = """
MATCH (node:Entity {user_id: $user_id})
SEARCH node IN (FULLTEXT INDEX __ENTITY_INDEX__ FOR $search LIMIT $candidates) SCORE AS score
OPTIONAL MATCH (node)-[:MERGED_INTO]->(kept:Entity)
WITH coalesce(kept, node) AS e, max(score) AS score
ORDER BY score DESC
LIMIT $limit

// For each entity, its $facts best-supported current facts, as plain triples
// (with their ids, so reasoning memory can record which facts an answer used).
// The user's own facts come first; one only the assistant said is marked, and
// one only someone else's source said (an email, a shared document).
CALL (e) {
  OPTIONAL MATCH (e)-[:SUBJECT_OF|OBJECT]-(f:Fact)
  WHERE f.valid_until IS NULL
  OPTIONAL MATCH (s:Entity)-[:SUBJECT_OF]->(f)
  OPTIONAL MATCH (f)-[:OBJECT]->(t:Entity)
  WITH f, s, t ORDER BY f.user_support DESC, f.support DESC, f.confidence DESC
  LIMIT $facts
  RETURN collect(s.name + ' ' + f.type + ' ' + coalesce(t.name, f.value_text)
                 + CASE WHEN f.user_support > 0 THEN ''
                        WHEN f.assistant_support = f.support THEN ' (assistant said)'
                        ELSE ' (from a source)' END) AS facts,
         collect(f.id) AS fact_ids
}
RETURN e.name AS name, e.type AS type, facts, fact_ids, score
ORDER BY score DESC
""".replace("__ENTITY_INDEX__", ENTITY_FULLTEXT_INDEX)

# --- Long-term: facts between entities ---------------------------------------
#
# Each fact node also remembers:
#   type               the relation, e.g. "RECOMMENDED" (from the ontology)
#   support            how many different messages stated it (repeat = stronger)
#   user_support       how many of those were the user's messages
#   assistant_support  how many were the assistant's (its own words must not
#                      pass for evidence from the user)
#   confidence         the highest confidence any extraction gave it
# Which messages stated it is a link, (:Message)-[:STATES]->(:Fact), so there
# is no limit and "who said it" is one hop away (the message's role).

# The columns every fact query returns. Needs f, s (subject) and t (object entity,
# null for a value fact: its target is then the value, e.g. "2024-03-22 16:30").
FACT_COLUMNS = """
s.name AS source, f.type AS type, coalesce(t.name, f.value_text) AS target, f.id AS id,
f.value_kind AS value_kind, f.unit AS unit,
f.confidence AS confidence, f.support AS support,
f.user_support AS user_support, f.assistant_support AS assistant_support,
f.valid_from AS valid_from, f.valid_until AS valid_until, f.ended AS ended
"""

# A fact's subject, and its object entity if it has one (a value fact has none). Needs f.
FACT_ENDS = """
MATCH (s:Entity)-[:SUBJECT_OF]->(f)
OPTIONAL MATCH (f)-[:OBJECT]->(t:Entity)
"""

# The fact that replaced f, written as text (needs f). One at most.
REPLACED_BY = """
CALL (f) {
  OPTIONAL MATCH (ns:Entity)-[:SUBJECT_OF]->(nf:Fact)<-[:SUPERSEDED_BY]-(f)
  OPTIONAL MATCH (nf)-[:OBJECT]->(nt:Entity)
  RETURN head(collect(ns.name + ' ' + nf.type + ' ' + coalesce(nt.name, nf.value_text))) AS replaced_by
}
"""

# Store facts stated by one message. $relations: [{source, type, target, confidence}].
ADD_FACTS = f"""
// The message's owner: facts connect only that user's entities.
// The message's role says who stated the facts: the user or the assistant.
MATCH (u:User)-[:HAS_CONVERSATION]->(:Conversation)-[:HAS_MESSAGE]->(msg:Message {{id: $message_id}})
UNWIND $relations AS rel
// Both ends must already exist (add_mentions runs first). If either is
// missing, MATCH finds nothing and this fact is quietly skipped.
MATCH (s0:Entity {{user_id: u.id, key: toLower(trim(rel.source))}})
MATCH (t0:Entity {{user_id: u.id, key: toLower(trim(rel.target))}})
// Follow merges, so a fact about "Granvia" lands on "Hotel Granvia".
OPTIONAL MATCH (s0)-[:MERGED_INTO]->(s_kept:Entity)
OPTIONAL MATCH (t0)-[:MERGED_INTO]->(t_kept:Entity)
WITH u, rel, msg, coalesce(s_kept, s0) AS s, coalesce(t_kept, t0) AS t
WHERE s <> t   // no fact from an entity to itself

// A symmetric fact is one Fact whichever way it is said ("Anna SIBLING_OF
// user" = "user SIBLING_OF Anna"): if it is stored the other way round only,
// use that direction (rel.symmetric: set by add_relations from the ontology).
WITH u, rel, msg, s, t,
     coalesce(rel.symmetric, false)
     AND NOT EXISTS {{ (s)-[:SUBJECT_OF]->(:Fact {{type: rel.type}})-[:OBJECT]->(t) }}
     AND EXISTS {{ (t)-[:SUBJECT_OF]->(:Fact {{type: rel.type}})-[:OBJECT]->(s) }} AS flip
WITH u, rel, msg, CASE WHEN flip THEN t ELSE s END AS s, CASE WHEN flip THEN s ELSE t END AS t

// One Fact node per (subject, type, object). MERGE on the whole path: s and t
// are already found, so only a missing Fact and its two links get created.
MERGE (s)-[:SUBJECT_OF]->(f:Fact {{type: rel.type}})-[:OBJECT]->(t)
  // It starts when the message says ("From 9 January my address will be ..."), else on the message's date; the
  // message that gave a start is kept (dated_by), so forgetting it takes the start back.
  ON CREATE SET f.id = randomUUID(), f.user_id = u.id,
                f.created_at = datetime(), f.valid_from = coalesce(datetime(rel.valid_from), msg.created_at),
                f.dated_by = CASE WHEN rel.valid_from IS NULL THEN null ELSE msg.id END,
                f.support = 0, f.user_support = 0, f.assistant_support = 0,
                f.confidence = rel.confidence

// Count each message once, even if it is processed twice.
WITH rel, msg, s, t, f, EXISTS {{ (msg)-[:STATES]->(f) }} AS seen
SET f.support = f.support + CASE WHEN seen THEN 0 ELSE 1 END,
    f.user_support = f.user_support + CASE WHEN NOT seen AND msg.role = 'user' THEN 1 ELSE 0 END,
    f.assistant_support = f.assistant_support + CASE WHEN NOT seen AND msg.role = 'assistant' THEN 1 ELSE 0 END,
    f.confidence = CASE WHEN rel.confidence > f.confidence THEN rel.confidence ELSE f.confidence END,
    f.updated_at = datetime()
// The words of this message that state it (checked against the message).
MERGE (msg)-[states:STATES]->(f)
SET states.evidence = coalesce(rel.evidence, states.evidence)

// An ended fact the USER states again is current again (they changed their
// mind back). The assistant repeating it doesn't count.
WITH s, t, f, msg, rel
CALL (f, msg, rel) {{
  // A statement older than the fact's start moves the start back to it (notes are not always learned in date order),
  // unless the fact came back after it ended: its start is then when it came back. A start the message itself gives
  // counts instead of its date, and only ever moves the start back: "From 9 January" doesn't make a fact true now
  // start later.
  WITH f, msg, coalesce(datetime(rel.valid_from), msg.created_at) AS start WHERE msg.role = 'user' AND start < f.valid_from
    AND NOT (f.valid_until IS NULL AND f.ended_by_message IS NOT NULL)
  SET f.valid_from = start, f.dated_by = CASE WHEN rel.valid_from IS NULL THEN null ELSE msg.id END
}}
CALL (f, msg, rel) {{
  // Only a statement made after the fact ended brings it back: one dated before (notes are not always learned in
  // date order) tells of the time it was still true, so it changes nothing.
  WITH f, msg, rel WHERE f.valid_until IS NOT NULL AND msg.role = 'user' AND msg.created_at >= f.valid_until
  SET f.valid_from = coalesce(datetime(rel.valid_from), msg.created_at), f.valid_until = null, f.ended = null,
      f.dated_by = CASE WHEN rel.valid_from IS NULL THEN null ELSE msg.id END
  WITH f
  OPTIONAL MATCH (f)-[old:SUPERSEDED_BY]->(:Fact)
  DELETE old
}}
RETURN {FACT_COLUMNS}
"""

# A fact is current from its start (which can be later than when it was said: "From 9 January ...") until it ends.
CURRENT = "f.valid_until IS NULL AND (f.valid_from IS NULL OR f.valid_from <= datetime())"

# Every fact about one entity, in either direction: current facts first (what
# the user said, then the best supported), then, if $include_ended, the ones
# that ended, newest first, each with the fact that replaced it.
# All of one user's facts (current ones first, then the most recently
# changed), each with what replaced it if it ended.
GET_USER_FACTS = f"""
MATCH (:Entity {{user_id: $user_id}})-[:SUBJECT_OF]->(f:Fact)
WHERE ({CURRENT}) OR $include_ended
WITH DISTINCT f
{FACT_ENDS}{REPLACED_BY}
RETURN {FACT_COLUMNS}, replaced_by
ORDER BY NOT ({CURRENT}), f.valid_until DESC, f.updated_at DESC
LIMIT $limit
"""

GET_FACTS_OF = f"""
{FIND_BY_NAME}
MATCH (e)-[:SUBJECT_OF|OBJECT]-(f:Fact)
WHERE ({CURRENT}) OR $include_ended
{FACT_ENDS}{REPLACED_BY}
RETURN {FACT_COLUMNS}, replaced_by
ORDER BY NOT ({CURRENT}), f.valid_until DESC, f.user_support DESC, f.support DESC, f.confidence DESC
"""

# The current facts about some entities (by name), for the extraction prompt:
# a new message may change or correct one of them.
GET_CURRENT_FACTS = f"""
UNWIND $names AS name
MATCH (named:Entity {{user_id: $user_id, key: toLower(trim(name))}})
OPTIONAL MATCH (named)-[:MERGED_INTO]->(kept:Entity)
WITH DISTINCT coalesce(kept, named) AS e
MATCH (e)-[:SUBJECT_OF|OBJECT]-(f:Fact)
// Value facts are left out: a new value ends the old one by itself, and
// "ended" can only name an entity as its target, not a value.
WHERE f.valid_until IS NULL AND f.value_key IS NULL
WITH DISTINCT f
{FACT_ENDS}RETURN {FACT_COLUMNS}
ORDER BY f.user_support DESC, f.updated_at DESC
LIMIT $limit
"""

# The facts some messages stated: what an answer built on found messages
# relied on (reasoning memory links them with USED_FACT).
GET_FACTS_STATED_IN = f"""
MATCH (m:Message)-[:STATES]->(f:Fact)
WHERE m.id IN $message_ids
WITH DISTINCT f
{FACT_ENDS}RETURN {FACT_COLUMNS}
"""

# The ENDED facts some messages stated: which old messages say something
# that is no longer true. Message -[:STATES]-> Fact (ended) -[:SUPERSEDED_BY]->
# its replacement. Used to mark out-of-date messages wherever they are shown.
GET_ENDED_FACTS_STATED_IN = f"""
MATCH (m:Message)-[:STATES]->(f:Fact)
WHERE m.id IN $message_ids AND f.valid_until IS NOT NULL
{FACT_ENDS}{REPLACED_BY}
RETURN m.id AS message_id, {FACT_COLUMNS}, replaced_by
"""

# End facts the user's message says changed or were wrong. Each $ends item:
# {source, type, target, correction, replaced_by_id}. The direction is not
# checked, since "Japan is where Tokyo is" may come back reversed. Runs after
# the message's own facts are stored, so if the extraction also listed the
# ended fact by mistake, ending it still wins.
END_FACTS = f"""
MATCH (u:User)-[:HAS_CONVERSATION]->(:Conversation)-[:HAS_MESSAGE]->(msg:Message {{id: $message_id}})
UNWIND $ends AS end
MATCH (a0:Entity {{user_id: u.id, key: toLower(trim(end.source))}})
MATCH (b0:Entity {{user_id: u.id, key: toLower(trim(end.target))}})
OPTIONAL MATCH (a0)-[:MERGED_INTO]->(a_kept:Entity)
OPTIONAL MATCH (b0)-[:MERGED_INTO]->(b_kept:Entity)
WITH msg, end, coalesce(a_kept, a0) AS a, coalesce(b_kept, b0) AS b
MATCH (a)-[:SUBJECT_OF|OBJECT]-(f:Fact {{type: end.type}})-[:SUBJECT_OF|OBJECT]-(b)
// A message dated before the fact began can't end it (notes are not always learned in date order): it would end
// before it started.
WHERE f.valid_until IS NULL AND (f.valid_from IS NULL OR f.valid_from <= msg.created_at)
// A change whose replacement starts later ("From 9 January my address will be ...") ends it then, not now: until then
// it is still true. It's planned (ends_at, ends_for, ends_by_message) and SETTLE_ENDINGS ends it on that day.
OPTIONAL MATCH (next:Fact {{id: end.replaced_by_id}})
WITH msg, end, f, CASE WHEN NOT end.correction AND next IS NOT NULL AND next <> f AND next.valid_from > msg.created_at
                       THEN next END AS later
SET f.valid_until = CASE WHEN later IS NULL THEN msg.created_at ELSE f.valid_until END,
    f.ended = CASE WHEN later IS NOT NULL THEN f.ended WHEN end.correction THEN 'corrected' ELSE 'changed' END,
    f.ended_by_message = CASE WHEN later IS NULL THEN $message_id ELSE f.ended_by_message END,
    f.ends_at = CASE WHEN later IS NULL THEN f.ends_at ELSE later.valid_from END,
    f.ends_for = CASE WHEN later IS NULL THEN f.ends_for ELSE later.id END,
    f.ends_by_message = CASE WHEN later IS NULL THEN f.ends_by_message ELSE $message_id END
WITH DISTINCT f, end, later
WHERE later IS NULL
// The new fact the same message gave, if any, replaces it.
OPTIONAL MATCH (new:Fact {{id: end.replaced_by_id}})
FOREACH (_ IN CASE WHEN new IS NULL OR new = f THEN [] ELSE [1] END | MERGE (f)-[:SUPERSEDED_BY]->(new))
WITH f
{FACT_ENDS}{REPLACED_BY}
RETURN {FACT_COLUMNS}, replaced_by
"""

# The safety net for single-valued relations (ontology: single_valued): a new
# fact "user PARTNER_OF Alex" ends the user's other current PARTNER_OF facts,
# even if the extraction didn't say so. $facts: [{id, symmetric}] for the new facts.
# - Not symmetric (HEADQUARTERS_AT): only facts with the same subject end.
# - Symmetric (PARTNER_OF): the direction means nothing, so "Sam PARTNER_OF
#   user" is also the user's partner fact: any current fact of the type that
#   touches either person ends, except one between the same two people.
END_OTHER_VALUES = f"""
MATCH (msg:Message {{id: $message_id}})
UNWIND $facts AS item
MATCH (a:Entity)-[:SUBJECT_OF]->(new:Fact {{id: item.id}})-[:OBJECT]->(b:Entity)
CALL (a, b, new, item) {{
  MATCH (a)-[:SUBJECT_OF]->(f:Fact {{type: new.type}})
  RETURN f
  UNION
  UNWIND CASE WHEN item.symmetric THEN [a, b] ELSE [] END AS person
  MATCH (person)-[:SUBJECT_OF|OBJECT]-(f:Fact {{type: new.type}})
  RETURN f
}}
WITH DISTINCT msg, a, b, new, f
MATCH (s:Entity)-[:SUBJECT_OF]->(f)-[:OBJECT]->(t:Entity)
WHERE f <> new AND f.valid_until IS NULL
  AND NOT (s IN [a, b] AND t IN [a, b])   // the same two people: the same fact
  // Two values one message states don't replace each other ("North Street, Brighton": a street and its city).
  AND NOT EXISTS {{ (msg)-[:STATES]->(f) }}
  // A message dated before the fact began can't end it: it would end before it started.
  AND (f.valid_from IS NULL OR f.valid_from <= msg.created_at)
// A new value that starts later only plans the ending (see END_FACTS).
WITH msg, new, s, f, t, new.valid_from > msg.created_at AS later
SET f.valid_until = CASE WHEN later THEN f.valid_until ELSE msg.created_at END,
    f.ended = CASE WHEN later THEN f.ended ELSE 'changed' END,
    f.ended_by_message = CASE WHEN later THEN f.ended_by_message ELSE $message_id END,
    f.ends_at = CASE WHEN later THEN new.valid_from ELSE f.ends_at END,
    f.ends_for = CASE WHEN later THEN new.id ELSE f.ends_for END,
    f.ends_by_message = CASE WHEN later THEN $message_id ELSE f.ends_by_message END
WITH s, f, t, new, later
WHERE NOT later
MERGE (f)-[:SUPERSEDED_BY]->(new)
WITH s, f, t
{REPLACED_BY}
RETURN {FACT_COLUMNS}, replaced_by
"""

# Planned endings whose day has come (END_FACTS, END_OTHER_VALUES): the fact ends on its replacement's first day, as
# changed by the message that announced it, and is linked to it. A plan whose replacement is gone or no longer current
# is dropped and the fact stays current. First, facts ended before planned endings existed by a message whose
# replacement only starts later are current again with that plan (a fact can't be replaced before its replacement
# starts). Run after each message is learned, and whenever the app likes (a day can pass with nothing learned).
REPAIR_EARLY_ENDS = """
MATCH (f:Fact {user_id: $user_id})-[r:SUPERSEDED_BY]->(next:Fact)
WHERE f.ended = 'changed' AND f.valid_until IS NOT NULL AND next.valid_from > f.valid_until
  AND EXISTS { MATCH (m:Message {id: f.ended_by_message})-[:STATES]->(next) }
SET f.ends_at = next.valid_from, f.ends_for = next.id, f.ends_by_message = f.ended_by_message,
    f.valid_until = null, f.ended = null, f.ended_by_message = null
DELETE r
RETURN count(DISTINCT f) AS repaired
"""

SETTLE_ENDINGS = """
MATCH (f:Fact {user_id: $user_id})
WHERE f.ends_at IS NOT NULL AND f.valid_until IS NULL AND f.ends_at <= datetime()
OPTIONAL MATCH (next:Fact {id: f.ends_for})
WITH f, next, next IS NOT NULL AND next.valid_until IS NULL AS due
SET f.valid_until = CASE WHEN due THEN f.ends_at ELSE f.valid_until END,
    f.ended = CASE WHEN due THEN 'changed' ELSE f.ended END,
    f.ended_by_message = CASE WHEN due THEN f.ends_by_message ELSE f.ended_by_message END
REMOVE f.ends_at, f.ends_for, f.ends_by_message
WITH f, next, due
CALL (f, next, due) {
  WITH f, next WHERE due
  MERGE (f)-[:SUPERSEDED_BY]->(next)
}
RETURN count(f) AS settled
"""

# Store value facts stated by one message: (subject) -[:SUBJECT_OF]-> (:Fact
# {type, value, value_text, value_kind, unit}), with no OBJECT. $values:
# [{source, type, kind, value, value_text, unit, confidence}]. One Fact node per
# subject and value_key (type + unit + value), so saying the same value again
# raises its support, as for other facts.
ADD_VALUE_FACTS = f"""
MATCH (u:User)-[:HAS_CONVERSATION]->(:Conversation)-[:HAS_MESSAGE]->(msg:Message {{id: $message_id}})
UNWIND $values AS v
MATCH (s0:Entity {{user_id: u.id, key: toLower(trim(v.source))}})
OPTIONAL MATCH (s0)-[:MERGED_INTO]->(s_kept:Entity)
WITH u, v, msg, coalesce(s_kept, s0) AS s
MERGE (s)-[:SUBJECT_OF]->(f:Fact {{value_key: v.type + '|' + coalesce(v.unit, '') + '|' + v.value_text}})
  ON CREATE SET f.id = randomUUID(), f.user_id = u.id, f.type = v.type,
                f.value = v.value, f.value_text = v.value_text, f.value_kind = v.kind, f.unit = v.unit,
                f.created_at = datetime(), f.valid_from = msg.created_at,
                f.support = 0, f.user_support = 0, f.assistant_support = 0, f.confidence = v.confidence
WITH v, msg, s, f, EXISTS {{ (msg)-[:STATES]->(f) }} AS seen
SET f.support = f.support + CASE WHEN seen THEN 0 ELSE 1 END,
    f.user_support = f.user_support + CASE WHEN NOT seen AND msg.role = 'user' THEN 1 ELSE 0 END,
    f.assistant_support = f.assistant_support + CASE WHEN NOT seen AND msg.role = 'assistant' THEN 1 ELSE 0 END,
    f.confidence = CASE WHEN v.confidence > f.confidence THEN v.confidence ELSE f.confidence END,
    f.updated_at = datetime()
MERGE (msg)-[states:STATES]->(f)
SET states.evidence = coalesce(v.evidence, states.evidence)
// A value the USER states again is current again ("back to 3:00 PM").
WITH s, f, msg
CALL (f, msg) {{
  // A statement older than the fact's start moves the start back to it (notes are not always learned in date order),
  // unless the fact came back after it ended: its start is then when it came back.
  WITH f, msg WHERE msg.role = 'user' AND msg.created_at < f.valid_from
    AND NOT (f.valid_until IS NULL AND f.ended_by_message IS NOT NULL)
  SET f.valid_from = msg.created_at
}}
CALL (f, msg) {{
  // Only a statement made after the fact ended brings it back: one dated before (notes are not always learned in
  // date order) tells of the time it was still true, so it changes nothing.
  WITH f, msg WHERE f.valid_until IS NOT NULL AND msg.role = 'user' AND msg.created_at >= f.valid_until
  SET f.valid_from = msg.created_at, f.valid_until = null, f.ended = null
  WITH f
  OPTIONAL MATCH (f)-[old:SUPERSEDED_BY]->(:Fact)
  DELETE old
}}
WITH s, f, null AS t
RETURN {FACT_COLUMNS}
"""

# A new value ends the subject's other current value of the same type and
# unit (the meeting has one time: 4:30 PM replaces 3:00 PM). $ids: the new
# value facts of single-valued types; only for the user's messages.
END_OLD_VALUES = f"""
MATCH (msg:Message {{id: $message_id}})
UNWIND $ids AS id
MATCH (s:Entity)-[:SUBJECT_OF]->(new:Fact {{id: id}})
MATCH (s)-[:SUBJECT_OF]->(f:Fact {{type: new.type}})
WHERE f <> new AND f.valid_until IS NULL AND f.value_key IS NOT NULL
  AND coalesce(f.unit, '') = coalesce(new.unit, '')
  // Two values one message states don't replace each other; a message dated before a value began can't end it.
  AND NOT EXISTS {{ (msg)-[:STATES]->(f) }}
  AND (f.valid_from IS NULL OR f.valid_from <= msg.created_at)
SET f.valid_until = msg.created_at, f.ended = 'changed', f.ended_by_message = $message_id
MERGE (f)-[:SUPERSEDED_BY]->(new)
WITH s, f, null AS t
{REPLACED_BY}
RETURN {FACT_COLUMNS}, replaced_by
"""

# Deleting a conversation removes its messages and their MENTIONS links, but
# the entities stay (they are long-term). This removes the ones nothing mentions.
# A merged-away entity has no mentions on purpose; it is kept while it still
# points to the entity it was merged into, so its name keeps redirecting.
DELETE_UNMENTIONED_ENTITIES = """
MATCH (e:Entity {user_id: $user_id})
WHERE NOT ()-[:MENTIONS]->(e) AND NOT (e)-[:MERGED_INTO]->()
// Their facts go too: a fact without its subject or object means nothing.
OPTIONAL MATCH (e)-[:SUBJECT_OF|OBJECT]-(f:Fact)
WITH collect(DISTINCT e) AS entities, collect(DISTINCT f) AS facts
FOREACH (f IN facts | DETACH DELETE f)
FOREACH (e IN entities | DETACH DELETE e)
RETURN size(entities) AS deleted
"""
