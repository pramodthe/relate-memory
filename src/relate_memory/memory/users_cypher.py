"""Cypher for deleting one user's whole memory.

A user's memory is an island: everything hangs off (:User {id}) or carries
its user_id, so deleting it never touches another user.
"""

# Everything reachable from the user: conversations (even empty ones) with
# their messages and chunks, reasoning traces with their steps and tool
# calls, preferences. One small block per kind, deepest first, so the rows
# never multiply (messages x traces x preferences would be millions).
DELETE_USER_TREE = """
MATCH (u:User {id: $user_id})
CALL (u) { MATCH (u)-[:HAS_CONVERSATION]->()-[:HAS_MESSAGE]->()-[:HAS_CHUNK]->(x) DETACH DELETE x }
CALL (u) { MATCH (u)-[:HAS_CONVERSATION]->()-[:HAS_MESSAGE]->(x) DETACH DELETE x }
CALL (u) { MATCH (u)-[:HAS_CONVERSATION]->(x) DETACH DELETE x }
CALL (u) { MATCH (u)-[:HAS_TRACE]->()-[:HAS_STEP]->()-[:USES_TOOL]->(x) DETACH DELETE x }
CALL (u) { MATCH (u)-[:HAS_TRACE]->()-[:HAS_STEP]->(x) DETACH DELETE x }
CALL (u) { MATCH (u)-[:HAS_TRACE]->(x) DETACH DELETE x }
CALL (u) { MATCH (u)-[:HAS_PREFERENCE]->(x) DETACH DELETE x }
DETACH DELETE u
"""

# Everything that carries the user's id: entities, facts, tools.
DELETE_USER_NODES = """
MATCH (n) WHERE n.user_id = $user_id
DETACH DELETE n
"""
