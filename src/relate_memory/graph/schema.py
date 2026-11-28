"""Creates the constraints and indexes the memory graph needs.

- Constraints stop duplicates (two conversations with the same session_id).
  A unique constraint also creates an index, so lookups by that key are fast.
- The vector indexes make search by meaning fast: messages, their chunks,
  and reasoning traces (similar past tasks).
- The full-text index makes "find entities by WORD" fast ("museum" ->
  "Kyoto National Museum"), without scanning every entity.

"IF NOT EXISTS" makes all of these safe to run every time the program starts.
"""

from __future__ import annotations

from .database import Database

MESSAGE_VECTOR_INDEX = "message_embedding"
CHUNK_VECTOR_INDEX = "chunk_embedding"
TRACE_VECTOR_INDEX = "trace_embedding"
ENTITY_FULLTEXT_INDEX = "entity_name"

CONSTRAINTS = [
    # One conversation per session_id.
    """
    CREATE CONSTRAINT conversation_session_id IF NOT EXISTS
    FOR (c:Conversation) REQUIRE c.session_id IS UNIQUE
    """,
    """
    CREATE CONSTRAINT message_id IF NOT EXISTS
    FOR (m:Message) REQUIRE m.id IS UNIQUE
    """,
    # An entity is identified by its user AND its `key` (the name in lower
    # case, trimmed). So for one user "Hotel Granvia" and "hotel granvia " are
    # the same node, while two users' "Anna" are two nodes. Like a composite
    # unique key (user_id, name) in SQL.
    """
    CREATE CONSTRAINT entity_user_key IF NOT EXISTS
    FOR (e:Entity) REQUIRE (e.user_id, e.key) IS UNIQUE
    """,
    """
    CREATE CONSTRAINT user_id IF NOT EXISTS
    FOR (u:User) REQUIRE u.id IS UNIQUE
    """,
    # Reasoning memory: traces by id; tools are per user, like entities.
    """
    CREATE CONSTRAINT reasoning_trace_id IF NOT EXISTS
    FOR (t:ReasoningTrace) REQUIRE t.id IS UNIQUE
    """,
    """
    CREATE CONSTRAINT tool_user_name IF NOT EXISTS
    FOR (t:Tool) REQUIRE (t.user_id, t.name) IS UNIQUE
    """,
    # A fact is a node with its own id (links to it are made by id).
    """
    CREATE CONSTRAINT fact_id IF NOT EXISTS
    FOR (f:Fact) REQUIRE f.id IS UNIQUE
    """,
    """
    CREATE CONSTRAINT preference_id IF NOT EXISTS
    FOR (p:Preference) REQUIRE p.id IS UNIQUE
    """,
]

# Index names and sizes can't be query parameters, so these are templates.
CREATE_MESSAGE_VECTOR_INDEX = """
CREATE VECTOR INDEX {index_name} IF NOT EXISTS
FOR (m:Message) ON (m.embedding)
OPTIONS {{ indexConfig: {{
    `vector.dimensions`: {dimensions},
    `vector.similarity_function`: 'cosine'
}} }}
"""

# Sentence-size pieces of messages: search looks these up and returns their
# messages, so a detail inside a long message can still be found.
CREATE_CHUNK_VECTOR_INDEX = """
CREATE VECTOR INDEX {index_name} IF NOT EXISTS
FOR (c:Chunk) ON (c.embedding)
OPTIONS {{ indexConfig: {{
    `vector.dimensions`: {dimensions},
    `vector.similarity_function`: 'cosine'
}} }}
"""

# Past questions the agent answered (reasoning traces), searchable by meaning:
# "have I solved something like this before?"
CREATE_TRACE_VECTOR_INDEX = """
CREATE VECTOR INDEX {index_name} IF NOT EXISTS
FOR (t:ReasoningTrace) ON (t.task_embedding)
OPTIONS {{ indexConfig: {{
    `vector.dimensions`: {dimensions},
    `vector.similarity_function`: 'cosine'
}} }}
"""

# A full-text index (the kind behind most search boxes) splits each
# name into words. The 'english' analyzer also lowercases, drops words like
# "the", "is", "to", and reduces plurals ("museums" -> "museum").
# It matches whole words: "java" never matches "JavaScript".
CREATE_ENTITY_FULLTEXT_INDEX = f"""
CREATE FULLTEXT INDEX {ENTITY_FULLTEXT_INDEX} IF NOT EXISTS
FOR (e:Entity) ON EACH [e.name]
OPTIONS {{ indexConfig: {{ `fulltext.analyzer`: 'english' }} }}
"""

WAIT_FOR_INDEXES = "CALL db.awaitIndexes(60)"

# Which embedder made this file's vectors: recorded the first time, checked
# every time after. Vectors from two models can't be compared, and the vector
# indexes have a fixed size, so a file must keep its embedder.
EMBEDDER_INFO = """
MERGE (i:MemoryInfo {key: 'embedder'})
  ON CREATE SET i.name = $name, i.dimensions = $dimensions, i.created_at = datetime()
RETURN i.name AS name, i.dimensions AS dimensions
"""


def check_embedder(db: Database, name: str, dimensions: int) -> None:
    """Record the file's embedder on first use; refuse a different one afterwards.

    Args:
        db: The memory database.
        name: The embedder's name, e.g. "local:sentence-transformers/all-MiniLM-L6-v2".
        dimensions: Its vector size, e.g. 384.

    Raises:
        ValueError: If the file was made with another embedder or vector size.
    """
    row = db.run(EMBEDDER_INFO, name=name, dimensions=dimensions)[0]
    if (row["name"], row["dimensions"]) != (name, dimensions):
        raise ValueError(
            f"This memory file was made with the embedder {row['name']} ({row['dimensions']} numbers), "
            f"but it was opened with {name} ({dimensions} numbers). Vectors from two models can't be "
            "compared: use the same embedder, or a new memory file."
        )


def setup_schema(db: Database, embedding_dimensions: int) -> None:
    """Create the constraints and indexes the memory graph needs.

    Safe to run every time the program starts: everything is IF NOT EXISTS.

    Args:
        db: The memory database.
        embedding_dimensions: Size of the message vectors, e.g. 384; must match the embedding model.
    """
    for constraint in CONSTRAINTS:
        db.run(constraint)
    db.run(CREATE_MESSAGE_VECTOR_INDEX.format(index_name=MESSAGE_VECTOR_INDEX, dimensions=embedding_dimensions))
    db.run(CREATE_TRACE_VECTOR_INDEX.format(index_name=TRACE_VECTOR_INDEX, dimensions=embedding_dimensions))
    db.run(CREATE_CHUNK_VECTOR_INDEX.format(index_name=CHUNK_VECTOR_INDEX, dimensions=embedding_dimensions))
    db.run(CREATE_ENTITY_FULLTEXT_INDEX)
    # A new index starts as POPULATING; wait until it is ONLINE.
    db.run(WAIT_FOR_INDEXES)
