package io.github.pramodthe.relatememory.providers

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.IOException
import java.util.concurrent.TimeUnit

/** A call to an LLM or embeddings server failed: no connection, timeout, rate limit, wrong key... */
class LLMException(message: String, cause: Throwable? = null) : RuntimeException(message, cause)

internal val JSON = Json { ignoreUnknownKeys = true; explicitNulls = false }

internal val sharedHttp: OkHttpClient by lazy {
    OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(180, TimeUnit.SECONDS)
        .build()
}

/** POST a JSON body to `baseUrl/path` and return the JSON reply; runs on the IO dispatcher. */
internal suspend fun postJson(
    http: OkHttpClient,
    baseUrl: String,
    path: String,
    apiKey: String?,
    body: JsonObject,
): JsonObject = withContext(Dispatchers.IO) {
    val request = Request.Builder()
        .url(baseUrl.trimEnd('/') + path)
        .apply { if (!apiKey.isNullOrEmpty()) header("Authorization", "Bearer $apiKey") }
        .post(body.toString().toRequestBody("application/json".toMediaType()))
        .build()
    try {
        http.newCall(request).execute().use { response ->
            val text = response.body?.string().orEmpty()
            if (!response.isSuccessful) {
                throw LLMException("HTTP ${response.code} from ${request.url.host}: ${text.take(300)}")
            }
            JSON.parseToJsonElement(text) as? JsonObject
                ?: throw LLMException("Not a JSON object from ${request.url.host}: ${text.take(300)}")
        }
    } catch (error: IOException) {
        throw LLMException("Can't reach ${request.url.host}: ${error.message}", error)
    }
}

internal fun JsonElement?.objOrNull(): JsonObject? = this as? JsonObject
