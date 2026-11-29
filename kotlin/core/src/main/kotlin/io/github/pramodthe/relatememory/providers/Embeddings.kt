package io.github.pramodthe.relatememory.providers

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.OkHttpClient
import kotlin.math.sqrt

/**
 * What memory needs from an embedder: text in, a vector (list of numbers) out.
 *
 * Texts with similar meaning get similar vectors; that is what lets "how much
 * money can I spend" find "My budget is about 3000 dollars". A memory file is
 * tied to the embedder that made its vectors, so it records [name] and
 * [dimensions] and refuses another embedder later.
 */
interface Embedder {
    /** Identifies the model, e.g. "openai:text-embedding-3-small" or "my-app:minilm-384". */
    val name: String

    /** Return how many numbers each vector has, e.g. 384. */
    suspend fun dimensions(): Int

    /** Return the vector of one text, scaled to length 1. */
    suspend fun embed(text: String): List<Double> = embedMany(listOf(text)).first()

    /** Return the vectors of several texts, in the same order. Empty in, empty out. */
    suspend fun embedMany(texts: List<String>): List<List<Double>>

    /**
     * True if this model embeds a question differently from the texts it should
     * find (EmbeddingGemma: "task: search result | query: ..."). Memory then
     * uses [embedQuery] for what it searches with; the cache keeps both apart.
     */
    val separateQueries: Boolean get() = false

    /** Return the vector of a question or search text; by default the same as [embed]. */
    suspend fun embedQuery(text: String): List<Double> = embed(text)
}

/**
 * Embeddings from any OpenAI-compatible API (OpenAI, Azure, Nebius, Ollama...).
 *
 * The vector size is asked from the API once (one short request) unless
 * [knownDimensions] is given.
 *
 * @property model The embedding model, e.g. "text-embedding-3-small".
 */
class OpenAIEmbedder(
    val model: String = "text-embedding-3-small",
    private val apiKey: String?,
    private val baseUrl: String = "https://api.openai.com/v1",
    knownDimensions: Int? = null,
    private val http: OkHttpClient = sharedHttp,
) : Embedder {
    override val name: String = "openai:$model"
    @Volatile private var size: Int? = knownDimensions

    override suspend fun dimensions(): Int = size ?: embed("dimension check").size.also { size = it }

    /**
     * Return the vectors of several texts in one request, in the same order.
     *
     * @throws LLMException If the server can't be reached or refuses the request.
     */
    override suspend fun embedMany(texts: List<String>): List<List<Double>> {
        if (texts.isEmpty()) return emptyList()
        val body = buildJsonObject {
            put("model", model)
            put("input", JsonArray(texts.map { JsonPrimitive(it) }))
        }
        val reply = postJson(http, baseUrl, "/embeddings", apiKey, body)
        val data = reply["data"]?.jsonArray ?: throw LLMException("No embeddings in the reply")
        return data.map { it.jsonObject }
            .sortedBy { it["index"]?.jsonPrimitive?.int ?: 0 }
            .map { item -> unit(item["embedding"]!!.jsonArray.map { it.jsonPrimitive.double }) }
    }
}

/** Scale a vector to length 1; cosine scores don't change. */
fun unit(vector: List<Double>): List<Double> {
    val length = sqrt(vector.sumOf { it * it }).takeIf { it > 0 } ?: 1.0
    return vector.map { it / length }
}
