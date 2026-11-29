package io.github.pramodthe.relatememory.memory

import ai.relatedb.Node
import ai.relatedb.Relationship
import io.github.pramodthe.relatememory.generated.GraphViewCypher as Cypher
import io.github.pramodthe.relatememory.graph.Database

// What each kind of node is captioned with (the property shown on the node).
private val CAPTIONS = mapOf("Entity" to "name", "Fact" to "type", "Preference" to "preference", "User" to "id", "ReasoningTrace" to "task")
// Long lists of numbers, useless on screen.
private val HIDDEN_PROPERTIES = setOf("embedding", "task_embedding", "alias_keys")

/**
 * One node of the knowledge graph, as stored.
 *
 * @property id The node's element id (unique in the file).
 * @property labels e.g. ["Entity"], ["Fact"], ["Preference"], ["User"], ["Message"].
 * @property properties Its properties, without embeddings.
 */
data class GraphNode(val id: String, val labels: List<String>, val properties: Map<String, Any?>) {
    /** The text to show on it: an entity's name, a fact's type, a preference, a message's first words. */
    val caption: String
        get() {
            if ("Message" in labels) {
                val text = properties["content"]?.toString().orEmpty()
                return if (text.length > 30) "\"${text.take(30)}…\"" else "\"$text\""
            }
            val key = labels.firstNotNullOfOrNull { CAPTIONS[it] }
            return key?.let { properties[it]?.toString() } ?: labels.firstOrNull().orEmpty()
        }

    /** True for a fact or preference that is no longer true. */
    val ended: Boolean get() = ("Fact" in labels || "Preference" in labels) && properties["valid_until"] != null
}

/** One relationship: [from] -[type]-> [to], by node id. */
data class GraphEdge(val id: String, val from: String, val to: String, val type: String)

/** A user's knowledge graph: nodes and relationships, each once. */
data class KnowledgeGraph(val nodes: List<GraphNode>, val edges: List<GraphEdge>) {
    fun isEmpty() = nodes.isEmpty()
}

/**
 * Return one user's knowledge graph as nodes and relationships, for drawing.
 *
 * The same parts as the Python package's graph view: entities and their
 * facts (facts are nodes of their own, captioned with their type, e.g.
 * RECOMMENDED), optionally the user's preferences and the messages that
 * stated each fact, and the latest answers (reasoning traces) with the
 * entities their tool calls looked up. Only this user's nodes are returned.
 *
 * @param includeEnded Also facts and preferences that are no longer true, with what replaced them.
 * @param includeTraces Also the latest answers (at most 30): each question
 *     (ReasoningTrace, with its `feedback`), its tool rounds (ReasoningStep)
 *     and the entities they TOUCHED.
 * @param limit The most rows read per part (facts, preferences, messages), e.g. 300;
 *     a large memory is cut, not returned whole.
 * @return The graph; empty if this user's memory has nothing yet.
 */
fun knowledgeGraph(
    db: Database,
    userId: String,
    includeEnded: Boolean = false,
    includePreferences: Boolean = true,
    includeMessages: Boolean = false,
    limit: Int = 300,
    includeTraces: Boolean = false,
): KnowledgeGraph {
    val params = mapOf("user_id" to userId, "include_ended" to includeEnded, "limit" to limit)
    val rows = buildList {
        addAll(db.runRaw(Cypher.FACTS, params))
        if (includePreferences) addAll(db.runRaw(Cypher.PREFERENCES, params))
        if (includeMessages) addAll(db.runRaw(Cypher.MESSAGES, params))
        if (includeTraces) addAll(db.runRaw(Cypher.TRACES, params))
    }
    val nodes = linkedMapOf<String, GraphNode>()
    val edges = linkedMapOf<String, GraphEdge>()
    for (value in rows.flatMap { it.values }) {
        when (value) {
            is Node -> nodes.getOrPut(value.elementId()) {
                GraphNode(value.elementId(), value.labels(), value.properties().filterKeys { it !in HIDDEN_PROPERTIES })
            }
            is Relationship -> edges.getOrPut(value.elementId()) {
                GraphEdge(value.elementId(), value.startElementId(), value.endElementId(), value.type())
            }
        }
    }
    return KnowledgeGraph(nodes.values.toList(), edges.values.toList())
}
