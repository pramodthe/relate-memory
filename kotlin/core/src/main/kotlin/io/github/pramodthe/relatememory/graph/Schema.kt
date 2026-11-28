package io.github.pramodthe.relatememory.graph

/** The index names; literals, because Relate's SEARCH clause can't take them as parameters. */
const val MESSAGE_VECTOR_INDEX = "message_embedding"
const val CHUNK_VECTOR_INDEX = "chunk_embedding"
const val TRACE_VECTOR_INDEX = "trace_embedding"
const val ENTITY_FULLTEXT_INDEX = "entity_name"

internal val CONSTRAINTS = listOf(
    // One conversation per session_id.
    "CREATE CONSTRAINT conversation_session_id IF NOT EXISTS FOR (c:Conversation) REQUIRE c.session_id IS UNIQUE",
    "CREATE CONSTRAINT message_id IF NOT EXISTS FOR (m:Message) REQUIRE m.id IS UNIQUE",
    // An entity is identified by its user AND its `key` (the name in lower
    // case, trimmed): for one user "Hotel Granvia" and "hotel granvia " are
    // the same node, while two users' "Anna" are two nodes.
    "CREATE CONSTRAINT entity_user_key IF NOT EXISTS FOR (e:Entity) REQUIRE (e.user_id, e.key) IS UNIQUE",
    "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE",
    // Reasoning memory: traces by id; tools are per user, like entities.
    "CREATE CONSTRAINT reasoning_trace_id IF NOT EXISTS FOR (t:ReasoningTrace) REQUIRE t.id IS UNIQUE",
    "CREATE CONSTRAINT tool_user_name IF NOT EXISTS FOR (t:Tool) REQUIRE (t.user_id, t.name) IS UNIQUE",
    // A fact is a node with its own id (links to it are made by id).
    "CREATE CONSTRAINT fact_id IF NOT EXISTS FOR (f:Fact) REQUIRE f.id IS UNIQUE",
    "CREATE CONSTRAINT preference_id IF NOT EXISTS FOR (p:Preference) REQUIRE p.id IS UNIQUE",
)

private fun vectorIndex(name: String, label: String, property: String, dimensions: Int) = """
CREATE VECTOR INDEX $name IF NOT EXISTS
FOR (n:$label) ON (n.$property)
OPTIONS { indexConfig: {
    `vector.dimensions`: $dimensions,
    `vector.similarity_function`: 'cosine'
} }
"""

// A full-text index splits each name into words. The 'english' analyzer also
// lowercases, drops words like "the", and reduces plurals ("museums" -> "museum").
// It matches whole words: "java" never matches "JavaScript".
internal val CREATE_ENTITY_FULLTEXT_INDEX = """
CREATE FULLTEXT INDEX $ENTITY_FULLTEXT_INDEX IF NOT EXISTS
FOR (e:Entity) ON EACH [e.name]
OPTIONS { indexConfig: { `fulltext.analyzer`: 'english' } }
"""

internal const val WAIT_FOR_INDEXES = "CALL db.awaitIndexes(60)"

// Which embedder made this file's vectors: recorded the first time, checked
// every time after. Vectors from two models can't be compared, and the vector
// indexes have a fixed size, so a file must keep its embedder.
internal const val EMBEDDER_INFO = """
MERGE (i:MemoryInfo {key: 'embedder'})
  ON CREATE SET i.name = ${'$'}name, i.dimensions = ${'$'}dimensions, i.created_at = datetime()
RETURN i.name AS name, i.dimensions AS dimensions
"""

/**
 * Record the file's embedder on first use; refuse a different one afterwards.
 *
 * @param db The memory database.
 * @param name The embedder's name, e.g. "openai:text-embedding-3-small".
 * @param dimensions Its vector size, e.g. 1536.
 * @throws IllegalArgumentException If the file was made with another embedder or vector size.
 */
fun checkEmbedder(db: Database, name: String, dimensions: Int) {
    val row = db.run(EMBEDDER_INFO, "name" to name, "dimensions" to dimensions).first()
    val storedName = row["name"] as String?
    val storedSize = (row["dimensions"] as Number?)?.toInt()
    require(storedName == name && storedSize == dimensions) {
        "This memory file was made with the embedder $storedName ($storedSize numbers), " +
            "but it was opened with $name ($dimensions numbers). Vectors from two models can't be " +
            "compared: use the same embedder, or a new memory file."
    }
}

/**
 * Create the constraints and indexes the memory graph needs.
 *
 * Safe to run every time the program starts: everything is IF NOT EXISTS.
 *
 * @param db The memory database.
 * @param dimensions Size of the vectors, e.g. 384; must match the embedder.
 */
fun setupSchema(db: Database, dimensions: Int) {
    CONSTRAINTS.forEach { db.run(it) }
    db.run(vectorIndex(MESSAGE_VECTOR_INDEX, "Message", "embedding", dimensions))
    db.run(vectorIndex(TRACE_VECTOR_INDEX, "ReasoningTrace", "task_embedding", dimensions))
    db.run(vectorIndex(CHUNK_VECTOR_INDEX, "Chunk", "embedding", dimensions))
    db.run(CREATE_ENTITY_FULLTEXT_INDEX)
    // A new index starts as POPULATING; wait until it is ONLINE.
    db.run(WAIT_FOR_INDEXES)
}
