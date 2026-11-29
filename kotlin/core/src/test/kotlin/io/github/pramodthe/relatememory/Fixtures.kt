package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.providers.AssistantReply
import io.github.pramodthe.relatememory.providers.ChatMessage
import io.github.pramodthe.relatememory.providers.ChatModel
import io.github.pramodthe.relatememory.providers.Embedder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.util.zip.CRC32
import kotlin.math.sqrt

// Test helpers, the same as the Python suite's conftest.py: a scripted LLM, a
// word-hash embedder, and in-memory Relate. No key, no download, no files.

private val EMPTY = mapOf("entities" to emptyList<Any>(), "relations" to emptyList(), "ended" to emptyList(), "preferences" to emptyList())

/** Turn plain Kotlin values (maps, lists, strings, numbers, booleans) into JSON. */
fun json(value: Any?): JsonElement = when (value) {
    null -> JsonNull
    is JsonElement -> value
    is String -> JsonPrimitive(value)
    is Number -> JsonPrimitive(value)
    is Boolean -> JsonPrimitive(value)
    is Map<*, *> -> JsonObject(value.entries.associate { (k, v) -> k.toString() to json(v) })
    is List<*> -> JsonArray(value.map(::json))
    else -> error("can't write ${value::class} as JSON")
}

/** Answers extraction prompts with fixed JSON, chosen by a phrase in the message; records every call. */
class ScriptedLLM(private val rules: List<Pair<String, Map<String, Any?>>> = emptyList()) : ChatModel {
    val calls = mutableListOf<Pair<String, Double?>>()

    /** Each extraction prompt it was sent (the system message), in order. */
    val prompts = mutableListOf<String>()

    /** How many of the next replies are empty (as a flaky provider sends now and then). */
    var emptyReplies = 0

    override suspend fun chat(messages: List<ChatMessage>, temperature: Double?): String {
        val text = messages.last().content
        synchronized(calls) {
            prompts += messages.first().content
            if (emptyReplies > 0) {
                emptyReplies--
                return ""
            }
            calls += text to temperature
        }
        val reply = rules.firstOrNull { (phrase, _) -> phrase in text }?.second ?: emptyMap()
        return json(EMPTY + reply).toString()
    }

    override suspend fun complete(messages: List<ChatMessage>, tools: List<JsonObject>?, temperature: Double?): AssistantReply =
        throw UnsupportedOperationException("ScriptedLLM only answers extraction prompts")
}

/** A tiny deterministic embedder: texts that share words get similar vectors (same as Python's). */
open class HashEmbedder(override val name: String = "test:hash-64") : Embedder {
    private val size = 64

    override suspend fun dimensions() = size

    override suspend fun embedMany(texts: List<String>) = texts.map(::vector)

    fun vector(text: String): List<Double> {
        val v = DoubleArray(size)
        for (word in Regex("[a-z0-9]+").findAll(text.lowercase())) {
            val crc = CRC32().apply { update(word.value.toByteArray()) }.value
            v[(crc % size).toInt()] += 1.0
        }
        val length = sqrt(v.sumOf { it * it })
        return if (length > 0) v.map { it / length } else List(size) { 1.0 / sqrt(size.toDouble()) }
    }
}

/** One relation as the extraction LLM writes it. */
fun fact(source: String, type: String, target: String, evidence: String) =
    mapOf("source" to source, "type" to type, "target" to target, "confidence" to 0.9, "evidence" to evidence)

/** One entity as the extraction LLM writes it. */
fun entity(name: String, type: String, aliases: List<String> = emptyList()) =
    mapOf("name" to name, "type" to type, "aliases" to aliases)

// Replies for the messages the tests use.
val SISTER = "My sister Anna recommended Hotel Granvia" to mapOf(
    "entities" to listOf(entity("user", "PERSON"), entity("Anna", "PERSON", listOf("sister")), entity("Hotel Granvia", "LOCATION")),
    "relations" to listOf(
        fact("Anna", "SIBLING_OF", "user", "My sister Anna"),
        fact("Anna", "RECOMMENDED", "Hotel Granvia", "recommended Hotel Granvia"),
    ),
)
val TOKYO_USA = "I live in Tokyo, which is in the USA" to mapOf(
    "entities" to listOf(entity("user", "PERSON"), entity("Tokyo", "LOCATION"), entity("USA", "LOCATION")),
    "relations" to listOf(
        fact("user", "RESIDES_AT", "Tokyo", "I live in Tokyo"),
        fact("Tokyo", "LOCATED_IN", "USA", "Tokyo, which is in the USA"),
    ),
)
val TOKYO_JAPAN = "Correction: Tokyo is not in the USA" to mapOf(
    // As a real LLM answered: only the NEW entity is listed; Tokyo is already known.
    "entities" to listOf(entity("Japan", "LOCATION")),
    "relations" to listOf(fact("Tokyo", "LOCATED_IN", "Japan", "it's in Japan")),
    "ended" to listOf(mapOf(
        "source" to "Tokyo", "type" to "LOCATED_IN", "target" to "USA", "correction" to true,
        "evidence" to "Tokyo is not in the USA",
    )),
)
val PEANUTS = "allergic to peanuts" to mapOf(
    "preferences" to listOf(mapOf(
        "category" to "diet_health", "preference" to "allergic to peanuts", "context" to null,
        "replaces" to null, "confidence" to 0.95, "evidence" to "I'm allergic to peanuts",
    )),
)
val INVENTED = "I like trains" to mapOf(
    "entities" to listOf(entity("user", "PERSON"), entity("Paris", "LOCATION")),
    "relations" to listOf(fact("user", "VISITED", "Paris", "I went to Paris last year")), // quote not in the message
    "preferences" to listOf(mapOf("category" to "transport", "preference" to "likes trains", "evidence" to "I like trains")),
)

/** A scripted LLM that knows the messages above. */
fun scriptedLLM() = ScriptedLLM(listOf(SISTER, TOKYO_USA, TOKYO_JAPAN, PEANUTS, INVENTED))

/** Run [block] with a throwaway in-memory Memory, the scripted LLM and the hash embedder. */
fun withMemory(llm: ScriptedLLM = scriptedLLM(), block: suspend (Memory, ScriptedLLM) -> Unit) = runBlocking {
    Memory.open(":memory:", llm = llm, embedder = HashEmbedder(), dispatcher = Dispatchers.Default).use { block(it, llm) }
}
