"""Cypher for graph analytics: read one user's entity graph, save the results.

The algorithms themselves (PageRank, Louvain) run in Python (analytics.py):
Relate has no graph algorithm library, and one user's graph is small.
"""

# The user's entities, without merged-away ones (they point -[:MERGED_INTO]->
# the entity that took their place).
GET_ENTITIES = """
MATCH (e:Entity {user_id: $user_id})
WHERE NOT (e)-[:MERGED_INTO]->()
RETURN e.id AS id, e.name AS name, e.type AS type, e.key AS key
"""

# Two entities are linked by each current fact between them, in either
# direction: (a)-[:SUBJECT_OF]->(:Fact)-[:OBJECT]->(b).
GET_FACT_LINKS = """
MATCH (a:Entity {user_id: $user_id})-[:SUBJECT_OF]->(f:Fact)-[:OBJECT]->(b:Entity)
WHERE f.valid_until IS NULL AND a <> b
  AND NOT (a)-[:MERGED_INTO]->() AND NOT (b)-[:MERGED_INTO]->()
RETURN a.id AS a, b.id AS b, count(f) AS facts
"""

# Two entities are also linked by each message that mentions both: they came
# up together, even when no fact connects them yet.
GET_CO_MENTIONS = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(:Conversation)-[:HAS_MESSAGE]->(m:Message)-[:MENTIONS]->(a:Entity)
MATCH (m)-[:MENTIONS]->(b:Entity)
WHERE a.id < b.id AND NOT (a)-[:MERGED_INTO]->() AND NOT (b)-[:MERGED_INTO]->()
RETURN a.id AS a, b.id AS b, count(DISTINCT m) AS messages
"""

# Save each entity's score and topic, so queries can use them.
SAVE_RESULTS = """
UNWIND $rows AS row
MATCH (e:Entity {user_id: $user_id, id: row.id})
SET e.pagerank = row.pagerank, e.community = row.community
"""
