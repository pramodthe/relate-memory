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
WHERE $include_ended OR f.valid_until IS NULL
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
WHERE $include_ended OR f.valid_until IS NULL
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
