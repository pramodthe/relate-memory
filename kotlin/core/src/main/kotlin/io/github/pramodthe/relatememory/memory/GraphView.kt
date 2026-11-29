package io.github.pramodthe.relatememory.memory

import ai.relatedb.Node
import ai.relatedb.Relationship
import io.github.pramodthe.relatememory.generated.GraphViewCypher as Cypher
import io.github.pramodthe.relatememory.graph.Database
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonObjectBuilder
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.time.OffsetDateTime
import java.time.ZonedDateTime
import java.time.format.DateTimeFormatter
import kotlin.math.abs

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

// --- The memory graph viewer -----------------------------------------------------------
// One web page (no network, no libraries) shared with the Python package
// (relate_memory/viewer/memory_graph.html), filled in with the same data, so it
// looks the same in an app's WebView as in a browser or a notebook.

/** The name memory gives the user's own entity. */
private const val USER_ENTITY = "user"

private val PY_TIME = DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss")

/** A time as Python's isoformat() writes it ("2026-09-02T09:10:00+00:00"), so both packages give the page the same data. */
internal fun pyIsoformat(time: OffsetDateTime): String {
    val micros = time.nano / 1000
    val seconds = time.offset.totalSeconds
    val offset = "%s%02d:%02d".format(if (seconds < 0) "-" else "+", abs(seconds) / 3600, abs(seconds) % 3600 / 60)
    return time.format(PY_TIME) + (if (micros == 0) "" else ".%06d".format(micros)) + offset
}

/** A value from the database as JSON: times as ISO 8601, lists as arrays. */
private fun viewJson(value: Any?): JsonElement = when (value) {
    null -> JsonNull
    is String -> JsonPrimitive(value)
    is Boolean -> JsonPrimitive(value)
    is Number -> JsonPrimitive(value)
    is List<*> -> JsonArray(value.map(::viewJson))
    is OffsetDateTime, is ZonedDateTime, is java.time.Instant -> JsonPrimitive(pyIsoformat(toDateTime(value)!!))
    else -> JsonPrimitive(value.toString())
}

/**
 * Return one user's memory as the graph viewer's data (what [graphPage] draws).
 *
 * Reads everything of this user: their entities, all facts (current and
 * ended), preferences, chats and the "maybe the same" pairs. Not limited, so a
 * very large memory makes a large page. The same data as Python's
 * relate_memory.viewer.graph_data.
 *
 * @param userId Whose memory, e.g. "alice".
 * @return "user"; "entities" (id, name, type, aliases, importance and topic if
 *     graph analytics ran, else null, and "you" for the user's own entity);
 *     "facts" (id, type, source and target entity ids, validFrom, validUntil,
 *     ended ("changed"/"corrected"/null), replacedBy, confidence, and the first
 *     message that stated it: quote, message, saidAt, chat); "preferences"
 *     (likewise); "chats" (id and first message time, oldest first); "answers"
 *     (the latest 30 answers: question, answer, feedback ("up"/"down"/null), chat,
 *     when asked, and the ids of the entities their tools looked up);
 *     "maybeSame" (pairs of entity ids memory is unsure about); "mentionedOnly"
 *     (names of entities without facts). Lists are empty when memory knows nothing yet.
 */
fun graphData(db: Database, userId: String): JsonObject {
    val params = mapOf("user_id" to userId)
    val entities = db.run(Cypher.VIEW_ENTITIES, params)
    val facts = db.run(Cypher.VIEW_FACTS, params)
    val withFacts = facts.map { it["source"] }.toSet() + facts.mapNotNull { it["target"] }
    fun JsonObjectBuilder.copy(row: Map<String, Any?>, vararg keys: Pair<String, String>) {
        for ((jsonKey, column) in keys) put(jsonKey, viewJson(row[column]))
    }
    return buildJsonObject {
        put("user", userId)
        put("entities", JsonArray(entities.filter { it["id"] in withFacts }.map { e ->
            buildJsonObject {
                copy(e, "id" to "id", "name" to "name", "type" to "type")
                put("aliases", viewJson((e["aliases"] as? List<*>).orEmpty()))
                copy(e, "importance" to "importance", "topic" to "topic")
                put("you", e["name"] == USER_ENTITY)
            }
        }))
        put("facts", JsonArray(facts.map { f ->
            buildJsonObject {
                copy(f, "id" to "id", "type" to "type", "source" to "source", "target" to "target", "value" to "value",
                    "validFrom" to "valid_from", "validUntil" to "valid_until", "ended" to "ended", "replacedBy" to "replaced_by",
                    "confidence" to "confidence", "quote" to "quote", "message" to "message", "saidAt" to "said_at", "chat" to "chat")
            }
        }))
        put("preferences", JsonArray(db.run(Cypher.VIEW_PREFERENCES, params).map { p ->
            buildJsonObject {
                copy(p, "id" to "id", "category" to "category", "text" to "text", "context" to "context",
                    "validFrom" to "valid_from", "validUntil" to "valid_until", "replacedBy" to "replaced_by",
                    "quote" to "quote", "message" to "message", "saidAt" to "said_at", "chat" to "chat")
            }
        }))
        put("chats", JsonArray(db.run(Cypher.VIEW_CHATS, params).map { c ->
            buildJsonObject {
                copy(c, "id" to "chat", "at" to "first")
                // A note, document or email is named, e.g. `note "Kyoto trip"`; a chat is not.
                val source = if (c["is_source"] == true) sourceLabel(c["kind"] as String, c["title"] as String?, c["author"] as String?) else null
                put("source", viewJson(source))
            }
        }))
        put("answers", JsonArray(db.run(Cypher.VIEW_ANSWERS, params).map { a ->
            buildJsonObject {
                copy(a, "id" to "id", "question" to "question", "answer" to "answer", "feedback" to "feedback", "chat" to "chat", "at" to "at")
                put("touched", viewJson((a["touched"] as? List<*>).orEmpty().map { it as String }.sorted()))
            }
        }))
        put("maybeSame", JsonArray(db.run(Cypher.VIEW_MAYBE_SAME, params).map { p -> buildJsonObject { copy(p, "a" to "a", "b" to "b") } }))
        put("mentionedOnly", JsonArray(entities.filter { it["id"] !in withFacts && it["name"] != USER_ENTITY }
            .map { it["name"] as String }.sorted().map(::JsonPrimitive)))
    }
}

/**
 * Return the viewer page for some graph data (from [graphData]).
 *
 * Show it in a WebView with JavaScript on, e.g.
 * `webView.loadDataWithBaseURL(null, html, "text/html", "utf-8", null)`, or save it as a file.
 *
 * @param data The graph data.
 * @param title Shown top left, e.g. "Alice's memory".
 * @param theme "light" or "dark"; null follows the system setting.
 * @param embedded True hides the title (when the page sits inside an app).
 * @return The page, one HTML document with the data in it.
 * @throws IllegalArgumentException If [theme] is not "light", "dark" or null.
 */
fun graphPage(data: JsonObject, title: String = "Memory graph", theme: String? = null, embedded: Boolean = false): String {
    require(theme == null || theme == "light" || theme == "dark") { "theme must be \"light\", \"dark\" or null, not '$theme'" }
    val template = KnowledgeGraph::class.java.getResourceAsStream("/io/github/pramodthe/relatememory/viewer/memory_graph.html")
        ?.use { it.readBytes().toString(Charsets.UTF_8) } ?: error("the viewer page is missing from the package")
    val options = buildJsonObject { put("title", title); put("theme", theme); put("embedded", embedded) }
    // "</" inside the data would end the page's script early.
    return template.replaceFirst("/*__DATA__*/null", data.toString().replace("</", "<\\/"))
        .replaceFirst("/*__OPTIONS__*/{}", options.toString().replace("</", "<\\/"))
}
