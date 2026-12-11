"""Cypher for sources (sources.py): notes, documents, emails... learned like messages.

A source is a Conversation that is also a :Source, with the app's own id, its
kind, title and author. Its text is saved as messages (its parts), so search,
quotes (STATES), mentions and the graph view work for it as for a chat:

    (:User)-[:HAS_CONVERSATION]->(c:Conversation:Source {source_id, kind, title, author})
           -[:HAS_MESSAGE]->(part:Message {extracted})-[:STATES]->(:Fact)

Every query starts from this user's own nodes, so no other user's memory is
read or changed.
"""

from .conversations_cypher import MESSAGE_COLUMNS

SOURCE_COLUMNS = """
c.source_id AS id, c.kind AS kind, c.title AS title, c.author AS author, c.metadata AS metadata,
c.content_hash AS content_hash, c.created_at AS created_at, c.updated_at AS updated_at
"""

# --- Write --------------------------------------------------------------------

# Make or update a source's node: a conversation of this user, marked :Source.
# Returns nothing if the session belongs to another user (sources.py turns
# that into an error), as ADD_MESSAGE does.
# Written last, once every part is saved and marked: a save stopped before it leaves no fingerprint, so the same text
# saved again counts as new and is saved whole.
SET_SOURCE_HASH = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Source {session_id: $session_id})
SET c.content_hash = $content_hash
"""

SAVE_SOURCE = """
MERGE (c:Conversation {session_id: $session_id})
  ON CREATE SET c.id = randomUUID(),
                c.created_at = coalesce($created_at, datetime())
WITH c
OPTIONAL MATCH (owner:User)-[:HAS_CONVERSATION]->(c)
WITH c, owner
WHERE owner IS NULL OR owner.id = $user_id
MERGE (u:User {id: $user_id})
  ON CREATE SET u.created_at = datetime()
MERGE (u)-[:HAS_CONVERSATION]->(c)
SET c:Source,
    c.source_id = $source_id, c.kind = $kind, c.title = $title, c.author = $author,
    c.metadata = $metadata, c.content_hash = $content_hash,
    c.created_at = coalesce($created_at, c.created_at),
    c.updated_at = datetime()
RETURN c.session_id AS session_id
"""

# Mark parts as learned from (extracted = true) or waiting (false).
MARK_PARTS = """
UNWIND $message_ids AS id
MATCH (m:Message {id: id})
SET m.extracted = $extracted
"""

# Remove a source's parts (its messages and their chunks); the source stays.
DELETE_PARTS = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Source {session_id: $session_id})-[:HAS_MESSAGE]->(m:Message)
OPTIONAL MATCH (m)-[:HAS_CHUNK]->(chunk:Chunk)
DETACH DELETE m, chunk
"""

# Number the next part from 0 again (after its parts were removed).
RESET_POSITIONS = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Source {session_id: $session_id})
SET c.next_position = 0
"""

DELETE_SOURCE = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Source {session_id: $session_id})
DETACH DELETE c
"""

# --- Forgetting what some messages taught -------------------------------------

# The facts these messages stated, each with the support it keeps from other
# messages (support counts the messages that state a fact, by who wrote them).
FACTS_STATED_BY = """
UNWIND $message_ids AS id
MATCH (:Message {id: id})-[:STATES]->(f:Fact {user_id: $user_id})
WITH DISTINCT f
OPTIONAL MATCH (other:Message)-[:STATES]->(f)
WHERE NOT other.id IN $message_ids
WITH f, collect(other.role) AS roles
RETURN f.id AS id, size(roles) AS left,
       size([r IN roles WHERE r = 'user']) AS user_left,
       size([r IN roles WHERE r = 'assistant']) AS assistant_left
"""

# Facts other messages still state: their support without the removed ones.
SET_SUPPORT = """
UNWIND $rows AS row
MATCH (f:Fact {id: row.id, user_id: $user_id})
SET f.support = row.left, f.user_support = row.user_left, f.assistant_support = row.assistant_left
"""

# A start these messages gave goes with them. For each fact they stated that other messages still state, whose start
# came from one of them (its first statement, or the one that brought it back after it ended): a fact one of them
# brought back is ended again by the message that had ended it, unless a remaining user statement after that ending
# brings it back (it then starts there); any other starts at its oldest remaining statement. (The ending's kind and its
# link to the fact that replaced it went when it came back: it ends as 'changed', unlinked.)
RESET_STARTS = """
UNWIND $fact_ids AS id
MATCH (f:Fact {id: id, user_id: $user_id})
WHERE EXISTS { MATCH (gone:Message) WHERE gone.id IN $message_ids AND gone.created_at = f.valid_from }
   OR f.dated_by IN $message_ids
OPTIONAL MATCH (ender:Message {id: f.ended_by_message})
WITH f, CASE WHEN f.valid_until IS NULL AND NOT ender.id IN $message_ids THEN ender.created_at END AS ended_at
MATCH (m:Message)-[:STATES]->(f)
WHERE NOT m.id IN $message_ids
WITH f, ended_at, collect({day: m.created_at, role: m.role}) AS left
WITH f, ended_at,
     reduce(t = null, x IN left | CASE WHEN t IS NULL OR x.day < t THEN x.day ELSE t END) AS oldest,
     reduce(t = null, x IN [y IN left WHERE ended_at IS NULL OR y.day < ended_at] |
            CASE WHEN t IS NULL OR x.day < t THEN x.day ELSE t END) AS before,
     reduce(t = null, x IN [y IN left WHERE ended_at IS NOT NULL AND y.role = 'user' AND y.day >= ended_at] |
            CASE WHEN t IS NULL OR x.day < t THEN x.day ELSE t END) AS back
SET f.valid_from = CASE
      WHEN back IS NOT NULL THEN back
      WHEN ended_at IS NOT NULL THEN coalesce(before, oldest)
      WHEN f.valid_until IS NULL OR oldest < f.valid_until THEN oldest
      ELSE f.valid_from END,
    f.valid_until = CASE WHEN ended_at IS NOT NULL AND back IS NULL THEN ended_at ELSE f.valid_until END,
    f.ended = CASE WHEN ended_at IS NOT NULL AND back IS NULL THEN 'changed' ELSE f.ended END,
    f.dated_by = CASE WHEN f.dated_by IN $message_ids THEN null ELSE f.dated_by END
RETURN f.id AS id
"""

# An ending these messages planned (a replacement that starts later) is dropped: the replacement goes with them.
CLEAR_PLANNED_ENDS = """
MATCH (f:Fact {user_id: $user_id})
WHERE f.ends_by_message IN $message_ids
REMOVE f.ends_at, f.ends_for, f.ends_by_message
RETURN count(f) AS cleared
"""

# Facts these messages ended become current again, unless a fact that replaced
# them is still stated elsewhere ($dying: the facts about to be removed).
RESTORE_ENDED_FACTS = """
MATCH (old:Fact {user_id: $user_id})
WHERE old.ended_by_message IN $message_ids
OPTIONAL MATCH (old)-[:SUPERSEDED_BY]->(newer:Fact)
WITH old, [id IN collect(newer.id) WHERE NOT id IN $dying] AS surviving
SET old.ended_by_message = null
WITH old, surviving
WHERE size(surviving) = 0
SET old.valid_until = null, old.ended = null
RETURN old.id AS id
"""

DELETE_FACTS = """
UNWIND $fact_ids AS id
MATCH (f:Fact {id: id, user_id: $user_id})
DETACH DELETE f
"""

# The preferences these messages stated; the ones they replaced become current again.
PREFERENCES_FROM = """
MATCH (:User {id: $user_id})-[:HAS_PREFERENCE]->(p:Preference)
WHERE p.source_message_id IN $message_ids
RETURN p.id AS id
"""

REMOVE_PREFERENCES = """
UNWIND $preference_ids AS id
MATCH (:User {id: $user_id})-[:HAS_PREFERENCE]->(p:Preference {id: id})
OPTIONAL MATCH (older:Preference)-[:SUPERSEDED_BY]->(p)
SET older.valid_until = null
WITH DISTINCT p
DETACH DELETE p
"""

# The entities at both ends of some facts (about to be removed).
FACT_ENDPOINTS = """
UNWIND $fact_ids AS id
MATCH (f:Fact {id: id, user_id: $user_id})
OPTIONAL MATCH (s:Entity)-[:SUBJECT_OF]->(f)
OPTIONAL MATCH (f)-[:OBJECT]->(o:Entity)
RETURN [x IN [s.id, o.id] WHERE x IS NOT NULL] AS ids
"""

ENTITIES_MENTIONED_BY = """
UNWIND $message_ids AS id
MATCH (:Message {id: id})-[:MENTIONS]->(e:Entity)
RETURN DISTINCT e.id AS id
"""

# Of those entities, the ones nothing is about or mentions any more (never the user).
REMOVE_ORPHANS = """
UNWIND $entity_ids AS id
MATCH (e:Entity {id: id, user_id: $user_id})
WHERE e.name <> 'user'
  AND NOT (e)-[:SUBJECT_OF]->() AND NOT ()-[:OBJECT]->(e) AND NOT ()-[:MENTIONS]->(e)
WITH e, e.name AS name
DETACH DELETE e
RETURN name
"""

# --- Read ---------------------------------------------------------------------

GET_SOURCE = f"""
MATCH (:User {{id: $user_id}})-[:HAS_CONVERSATION]->(c:Source {{session_id: $session_id}})
OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(m:Message)
RETURN {SOURCE_COLUMNS}, count(m) AS parts,
       sum(CASE WHEN m.extracted = false THEN 1 ELSE 0 END) AS pending
"""

LIST_SOURCES = f"""
MATCH (:User {{id: $user_id}})-[:HAS_CONVERSATION]->(c:Source)
OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(m:Message)
RETURN {SOURCE_COLUMNS}, count(m) AS parts,
       sum(CASE WHEN m.extracted = false THEN 1 ELSE 0 END) AS pending
ORDER BY updated_at DESC, id
"""

SOURCE_PART_IDS = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Source {session_id: $session_id})-[:HAS_MESSAGE]->(m:Message)
RETURN m.id AS id
ORDER BY m.position
"""

# The parts not learned from yet, in order.
PENDING_PARTS = f"""
MATCH (:User {{id: $user_id}})-[:HAS_CONVERSATION]->(c:Source {{session_id: $session_id}})-[:HAS_MESSAGE]->(m:Message)
WHERE m.extracted = false
RETURN {MESSAGE_COLUMNS}
ORDER BY m.position
LIMIT $limit
"""

# What to call the sources some messages came from ("note", "Trip plans", by whom).
SOURCE_LABELS = """
UNWIND $session_ids AS sid
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Source {session_id: sid})
RETURN c.session_id AS session_id, c.source_id AS id, c.kind AS kind, c.title AS title, c.author AS author
"""
