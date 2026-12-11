"""Cypher for drawing one user's knowledge graph (graph_view.py).

Each query returns nodes and relationships themselves (not their
properties), because the drawing needs their ids, labels and types. Every
query starts from this user's own nodes, so no other user's memory appears.
"""

# Facts: (subject)-[:SUBJECT_OF]->(:Fact)-[:OBJECT]->(object). A value fact
# ("meeting SCHEDULED_AT 16:30") has no object. Ended facts are included only
# when asked, with the newer fact that replaced them.
FACTS = """
MATCH (s:Entity {user_id: $user_id})-[subject:SUBJECT_OF]->(f:Fact)
WHERE $include_ended OR (f.valid_until IS NULL AND (f.valid_from IS NULL OR f.valid_from <= datetime()))
OPTIONAL MATCH (f)-[object:OBJECT]->(o:Entity)
OPTIONAL MATCH (f)-[replaced:SUPERSEDED_BY]->(newer:Fact)
WHERE $include_ended
RETURN s, subject, f, object, o, replaced, newer
LIMIT $limit
"""

# The user's preferences, hanging off their User node; ended ones (when
# asked) with the newer preference that replaced them.
PREFERENCES = """
MATCH (u:User {id: $user_id})-[has:HAS_PREFERENCE]->(p:Preference)
WHERE $include_ended OR p.valid_until IS NULL
OPTIONAL MATCH (p)-[replaced:SUPERSEDED_BY]->(newer:Preference)
WHERE $include_ended
RETURN u, has, p, replaced, newer
LIMIT $limit
"""

# The messages that stated the facts drawn: (:Message)-[:STATES]->(:Fact).
MESSAGES = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->()-[:HAS_MESSAGE]->(m:Message)-[states:STATES]->(f:Fact)
WHERE $include_ended OR (f.valid_until IS NULL AND (f.valid_from IS NULL OR f.valid_from <= datetime()))
RETURN m, states, f
LIMIT $limit
"""

# Answers (reasoning memory): the latest answered questions, each with the
# entities its tool calls looked up:
# (:ReasoningTrace)-[:HAS_STEP]->(:ReasoningStep)-[:TOUCHED]->(:Entity).
# Answers that used no memory tool touch nothing and are not drawn.
TRACES = """
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(t:ReasoningTrace)
WITH t ORDER BY t.completed_at DESC LIMIT 30
MATCH (t)-[has:HAS_STEP]->(s:ReasoningStep)-[touched:TOUCHED]->(e:Entity)
RETURN t, has, s, touched, e
LIMIT $limit
"""


# --- The memory viewer (relate_memory.viewer): properties only, ready to show ---------
# Same rows in Python and Kotlin, so both packages draw the same graph.

# People, places and things (not the ones merged into another).
VIEW_ENTITIES = """
MATCH (e:Entity {user_id: $user_id})
WHERE NOT (e)-[:MERGED_INTO]->()
RETURN e.id AS id, e.name AS name, e.type AS type, e.aliases AS aliases,
       e.pagerank AS importance, e.community AS topic
ORDER BY e.name
"""

# Every fact, current and ended, with what replaced it and the first message
# that stated it (its quote, the message, when and in which chat).
VIEW_FACTS = """
MATCH (s:Entity {user_id: $user_id})-[:SUBJECT_OF]->(f:Fact)
OPTIONAL MATCH (f)-[:OBJECT]->(o:Entity)
OPTIONAL MATCH (f)-[:SUPERSEDED_BY]->(newer:Fact)
OPTIONAL MATCH (c:Conversation)-[:HAS_MESSAGE]->(m:Message)-[st:STATES]->(f)
WITH s, f, o, newer, m, st, c ORDER BY m.created_at
WITH s, f, o, newer, head(collect({quote: st.evidence, message: m.content, said_at: m.created_at, chat: c.session_id})) AS first
RETURN f.id AS id, f.type AS type, s.id AS source, o.id AS target, f.value_text AS value,
       f.valid_from AS valid_from, f.valid_until AS valid_until, f.ended AS ended, f.confidence AS confidence,
       newer.id AS replaced_by, first.quote AS quote, first.message AS message, first.said_at AS said_at, first.chat AS chat
ORDER BY f.valid_from, f.id
"""

# Every preference, current and ended, with what replaced it and its message.
VIEW_PREFERENCES = """
MATCH (:User {id: $user_id})-[:HAS_PREFERENCE]->(p:Preference)
OPTIONAL MATCH (p)-[:SUPERSEDED_BY]->(newer:Preference)
OPTIONAL MATCH (c:Conversation)-[:HAS_MESSAGE]->(m:Message {id: p.source_message_id})
RETURN p.id AS id, p.category AS category, p.preference AS text, p.context AS context, p.evidence AS quote,
       p.valid_from AS valid_from, p.valid_until AS valid_until, newer.id AS replaced_by,
       m.content AS message, m.created_at AS said_at, c.session_id AS chat
ORDER BY p.valid_from, p.id
"""

# The user's chats and sources (notes, emails...), oldest first, by their first
# message; a source with its kind, title and author.
VIEW_CHATS = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Conversation)-[:HAS_MESSAGE]->(m:Message)
WITH c, min(m.created_at) AS first
RETURN c.session_id AS chat, first, c:Source AS is_source, c.kind AS kind, c.title AS title, c.author AS author
ORDER BY first, chat
"""

# The "maybe the same" pairs waiting for the user's answer.
VIEW_MAYBE_SAME = """
MATCH (a:Entity {user_id: $user_id})-[r:SAME_AS]-(b:Entity {user_id: $user_id})
WHERE a.id < b.id AND r.status = 'pending'
RETURN a.id AS a, b.id AS b
"""

# The latest 30 answers (reasoning memory): the question, the reply, the user's
# verdict, when it was asked, and the entities its tool calls looked up.
VIEW_ANSWERS = """
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(t:ReasoningTrace)
OPTIONAL MATCH (t)-[:HAS_STEP]->(:ReasoningStep)-[:TOUCHED]->(e:Entity)
WITH t, collect(DISTINCT e.id) AS touched
WITH t, touched, coalesce(head([(t)-[:INITIATED_BY]->(q:Message) | q.created_at]), t.completed_at) AS at
RETURN t.id AS id, t.task AS question, t.outcome AS answer, t.feedback AS feedback, t.session_id AS chat, at, touched
ORDER BY at DESC, id
LIMIT 30
"""
