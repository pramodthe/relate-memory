package io.github.pramodthe.relatememory.agent

import io.github.pramodthe.relatememory.generated.SummaryPrompts
import io.github.pramodthe.relatememory.ingestion.ConversationSummarizer
import kotlin.coroutines.cancellation.CancellationException
import io.github.pramodthe.relatememory.memory.MemoryClient
import io.github.pramodthe.relatememory.memory.Message
import io.github.pramodthe.relatememory.memory.Relation
import io.github.pramodthe.relatememory.memory.outOfDateNote
import io.github.pramodthe.relatememory.providers.LLMException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.booleanOrNull
import java.time.format.DateTimeFormatter

/** The six memory tools' definitions, in the OpenAI tools format (the same file as the Python package). */
val TOOL_SPECS: List<JsonObject> by lazy {
    val text = MemoryTools::class.java.getResourceAsStream("/io/github/pramodthe/relatememory/tool_specs.json")
        ?.bufferedReader()?.use { it.readText() } ?: error("tool_specs.json is missing from the library's resources")
    Json.parseToJsonElement(text).jsonArray.map { it.jsonObject }
}

/**
 * One tool call, with what reasoning memory records about it (see [MemoryTools.call]).
 *
 * @property arguments JSON text, exactly as the LLM wrote it.
 * @property result What our code sent back.
 * @property step Which round of the tool loop (calls asked for together share a step).
 * @property touched Entity names the call used.
 * @property found False if the tool ran but found nothing.
 * @property useful True if it led to the answer (see [markUseful]).
 * @property usedFacts Ids of the facts it returned or relied on.
 */
data class ToolCall(
    val name: String,
    val arguments: String,
    val result: String,
    val step: Int = 1,
    val durationMs: Long = 0,
    val touched: List<String> = emptyList(),
    val found: Boolean = false,
    var useful: Boolean = false,
    val usedFacts: List<String> = emptyList(),
) {
    /** "error" if the tool reported an error, else "success". */
    val status: String get() = if (result.startsWith("Error:")) "error" else "success"
}

private class BadArguments(message: String) : Exception(message)

private val DAY = DateTimeFormatter.ofPattern("yyyy-MM-dd")
private val MINUTE = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm")

/**
 * Runs the memory tools for one conversation ([sessionId]) of one user ([userId]).
 *
 * @param skipIds Messages never to return, e.g. the question being answered
 *     right now (it is already saved, so a search would find it).
 * @param summarizer Summaries need an LLM; without one the tool says so.
 */
class MemoryTools(
    private val memory: MemoryClient,
    private val sessionId: String,
    private val userId: String,
    private val skipIds: Set<String> = emptySet(),
    private val summarizer: ConversationSummarizer? = null,
) {
    // What the last tool call used and whether it found anything; reasoning
    // memory records them. Reset by run() before each call.
    var lastTouched: List<String> = emptyList(); private set
    var lastFacts: List<String> = emptyList(); private set
    var lastFound: Boolean = false; private set

    /** Run a tool call from the LLM. Errors go back to the LLM as text, so it can recover. */
    suspend fun run(name: String, arguments: String): String {
        lastTouched = emptyList()
        lastFacts = emptyList()
        lastFound = false
        if (name !in TOOL_NAMES) return "Error: there is no tool called '$name'."
        return try {
            val args = parse(arguments)
            when (name) {
                "search_memory" -> args.check(name, "query", "all_sessions")
                    .let { searchMemory(args.string("query", name)!!, args.flag("all_sessions")) }
                "summarize_conversation" -> args.check(name).let { summarizeConversation() }
                "get_entity_mentions" -> args.check(name, "name").let { getEntityMentions(args.string("name", name)!!) }
                "get_entity_relations" -> args.check(name, "name").let { getEntityRelations(args.string("name", name)!!) }
                "find_entities" -> args.check(name, "query").let { findEntities(args.string("query", name)!!) }
                else -> args.check(name, "category").let { getPreferenceHistory(args.string("category", name, required = false)) }
            }
        } catch (error: BadArguments) {
            "Error: bad arguments for $name: ${error.message}"
        } catch (error: CancellationException) {
            throw error
        } catch (error: Exception) { // a wrong value or a database error: the LLM can try again
            "Error: $name failed: ${error.message}"
        }
    }

    /**
     * Run a tool call and return it with everything reasoning memory records.
     *
     * Use this instead of [run] when the turn will be recorded ([recordTurn]):
     * it times the call and keeps which entities and facts it used.
     *
     * @param name The tool, e.g. "search_memory".
     * @param arguments Its arguments as JSON text, exactly as the LLM wrote them.
     * @param step Which round of the tool loop it belongs to, 1 for the first.
     * @return The call; its [ToolCall.result] is the text to send back to the LLM.
     */
    suspend fun call(name: String, arguments: String, step: Int = 1): ToolCall {
        val start = System.nanoTime()
        val result = run(name, arguments)
        val ms = Math.round((System.nanoTime() - start) / 1e6)
        return ToolCall(name, arguments, result, step, ms, lastTouched.toList(), lastFound, usedFacts = lastFacts.toList())
    }

    /**
     * Search past messages by meaning, each with the message before and after it.
     *
     * @param query What to look for, in a few words, e.g. "sister hotel".
     * @param allSessions Search all of this user's conversations, not just this one.
     * @return One message per line, "[date | session #position] role: text",
     *     grouped by session and in order, with "[out of date: ...]" where a
     *     stated fact has ended. Or "No matching messages."
     */
    suspend fun searchMemory(query: String, allSessions: Boolean = false): String {
        val session = if (allSessions) null else sessionId
        val results = memory.shortTerm.search(userId, query, sessionId = session, limit = 5)
        val found = linkedMapOf<String, Pair<String, Message>>()
        for (r in results) {
            for (m in listOfNotNull(r.before, r.message, r.after)) {
                if (m.id !in skipIds) found[m.id] = r.sessionId to m
            }
        }
        if (found.isEmpty()) return "No matching messages."
        val entities = memory.longTerm.entities
        val ids = found.keys.toList()
        lastTouched = entities.entitiesIn(ids).map { it.name }
        lastFacts = entities.factsStatedIn(ids).mapNotNull { it.id }
        lastFound = true
        val ordered = found.values.sortedWith(compareBy({ it.first }, { it.second.position }))
        val ended = entities.endedFactsStatedIn(ids)
        val who = memory.sources.labels(userId, ordered.map { it.first })
        return ordered.joinToString("\n") { (s, m) ->
            "[${date(m)}$s #${m.position}] ${who[s] ?: m.role}: ${m.content}${outOfDateNote(ended[m.id].orEmpty())}"
        }
    }

    /**
     * Summarize this whole conversation: what was discussed, decided and left open.
     *
     * @return The summary, a note that there's nothing to summarize yet, or an error message.
     */
    suspend fun summarizeConversation(): String {
        val summarizer = summarizer ?: return "Summaries are not available."
        val summary = try {
            summarizer.summarize(userId, sessionId, excludeIds = skipIds)
        } catch (error: LLMException) {
            return "Error: could not make a summary right now (${error.message})."
        } catch (error: IllegalArgumentException) {
            return "Error: could not make a summary right now (${error.message})."
        }
        lastFound = summary != SummaryPrompts.NOTHING_YET
        return summary
    }

    /**
     * Every message, in any conversation, that mentions one entity, oldest first.
     *
     * @param name The entity's name, e.g. "Hotel Granvia" or "sister".
     */
    fun getEntityMentions(name: String): String {
        val entities = memory.longTerm.entities
        val mentions = entities.mentionsOf(userId, name).filter { it.second.id !in skipIds }
        if (mentions.isEmpty()) return "No messages mention '$name'. Try find_entities for the exact name."
        val ids = mentions.map { it.second.id }
        // The entity asked about, and every entity the returned messages name:
        // the answer may use one of those ("Hotel Granvia" in a message about Anna).
        lastTouched = (listOf(name) + entities.entitiesIn(ids).map { it.name }).distinct()
        lastFound = true
        lastFacts = entities.factsStatedIn(ids).mapNotNull { it.id }
        val ended = entities.endedFactsStatedIn(ids)
        val who = memory.sources.labels(userId, mentions.map { it.first })
        return mentions.joinToString("\n") { (s, m) ->
            "[${date(m)}$s #${m.position}] ${who[s] ?: m.role}: ${m.content}${outOfDateNote(ended[m.id].orEmpty())}"
        }
    }

    /**
     * Known facts about one entity, in either direction: one hop in the graph.
     *
     * Current facts first, each with who stated it; then "No longer true:"
     * and the ended facts with how they ended. Calling it again on a name in
     * the results follows the chain one more hop.
     *
     * @param name The entity's name, e.g. "sister" or "user".
     */
    fun getEntityRelations(name: String): String {
        val relations = memory.longTerm.entities.relationsOf(userId, name, includeEnded = true)
        if (relations.isEmpty()) return "No known facts about '$name'. Try find_entities for the exact name."
        val currentFacts = relations.filter { it.validUntil == null }
        lastTouched = (listOf(name) + currentFacts.flatMap { listOf(it.source, it.target) }).distinct()
        lastFound = true
        lastFacts = relations.mapNotNull { it.id }
        val current = currentFacts.map { "$it  (${whoSaid(it)})" }
        val ended = relations.filter { it.validUntil != null }.map { "$it  (${howItEnded(it)})" }
        val lines = current.ifEmpty { listOf("(no current facts)") }.toMutableList()
        if (ended.isNotEmpty()) lines += listOf("No longer true:") + ended
        return lines.joinToString("\n")
    }

    /**
     * Find entities by a word in their name, with their main facts.
     *
     * @param query One or a few words, e.g. "museum" or "Granvia".
     * @return Up to 10 matches, one per line, "Name (type): fact; fact", or a note that nothing matches.
     */
    fun findEntities(query: String): String {
        val found = memory.longTerm.entities.search(userId, query, limit = 10)
        if (found.isEmpty()) return "No person, place or thing in memory matches '$query'."
        lastTouched = found.map { it.name }
        lastFound = true
        lastFacts = found.flatMap { it.factIds }
        return found.joinToString("\n") { e ->
            "${e.name} (${e.type.lowercase()})" + (if (e.facts.isNotEmpty()) ": ${e.facts.joinToString("; ")}" else "")
        }
    }

    /**
     * The user's preferences over time, including ones they changed their mind about.
     *
     * @param category Optional, e.g. "food"; null for all categories.
     */
    fun getPreferenceHistory(category: String? = null): String {
        var history = memory.longTerm.preferences.history(userId)
        if (!category.isNullOrEmpty()) history = history.filter { it.category == category.lowercase() }
        if (history.isEmpty()) return "No preferences recorded" + (if (!category.isNullOrEmpty()) " in '$category'." else ".")
        lastFound = true
        return history.joinToString("\n") { p ->
            val `when` = p.validFrom?.let { "from ${it.format(MINUTE)}" } ?: ""
            if (p.validUntil != null) {
                "[${p.category}] ${p.preference}  (${`when`} to ${p.validUntil.format(MINUTE)}, replaced by: ${p.replacedBy})"
            } else {
                "[${p.category}] ${p.preference}  (${`when`}, still current)"
            }
        }
    }

    private companion object {
        val TOOL_NAMES = setOf(
            "search_memory", "summarize_conversation", "get_entity_mentions",
            "get_entity_relations", "find_entities", "get_preference_history",
        )

        fun parse(arguments: String): JsonObject {
            val element = try {
                Json.parseToJsonElement(arguments.ifEmpty { "{}" })
            } catch (error: Exception) {
                throw BadArguments(error.message ?: "not JSON")
            }
            return element as? JsonObject ?: throw BadArguments("the arguments must be a JSON object")
        }

        fun JsonObject.check(tool: String, vararg allowed: String) {
            keys.firstOrNull { it !in allowed }?.let { throw BadArguments("$tool() got an unexpected keyword argument '$it'") }
        }

        fun JsonObject.string(key: String, tool: String, required: Boolean = true): String? {
            val value = this[key]
            if (value == null || value is kotlinx.serialization.json.JsonNull) {
                if (required) throw BadArguments("$tool() missing 1 required argument: '$key'")
                return null
            }
            return if (value is JsonPrimitive) value.content else value.toString()
        }

        fun JsonObject.flag(key: String): Boolean = when (val value = this[key]) {
            is JsonPrimitive -> value.booleanOrNull ?: (value.content.isNotEmpty() && value.content != "0")
            is JsonArray -> value.isNotEmpty()
            is JsonObject -> value.isNotEmpty()
            else -> false
        }
    }
}

/** Who stated a fact, how often and since when, e.g. "you said 1x, since 2023-07-11". */
internal fun whoSaid(relation: Relation): String {
    val parts = mutableListOf<String>()
    if (relation.userSupport > 0) parts += "you said ${relation.userSupport}x"
    if (relation.assistantSupport > 0) parts += "assistant said ${relation.assistantSupport}x"
    // The rest came from sources someone else wrote (the user's own notes count as "you").
    val others = relation.support - relation.userSupport - relation.assistantSupport
    if (others != 0L) parts += "sources said ${others}x"
    val text = parts.joinToString(", ").ifEmpty { "said ${relation.support}x" }
    return text + (relation.validFrom?.let { ", since ${it.format(DAY)}" } ?: "")
}

/** How an ended fact ended, e.g. "corrected on 2026-11-27: it was never true". */
private fun howItEnded(relation: Relation): String {
    val `when` = relation.validUntil?.let { " on ${it.format(DAY)}" } ?: ""
    val since = relation.validFrom?.let { "from ${it.format(DAY)} " } ?: ""
    val text = if (relation.ended == "corrected") "corrected$`when`: it was never true" else "${since}until it changed$`when`"
    return text + (relation.replacedBy?.takeIf { it.isNotEmpty() }?.let { ", now: $it" } ?: "")
}

/** When a message was written, e.g. "2023-03-15 | " ("" if unknown). */
private fun date(message: Message): String = message.createdAt?.let { "${it.format(DAY)} | " } ?: ""
