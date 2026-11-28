package io.github.pramodthe.relatememory.providers

import io.github.pramodthe.relatememory.LLMSettings
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.OkHttpClient

/** A tool the LLM asked to call: [arguments] is the JSON text it wrote, e.g. `{"query": "sister"}`. */
data class ToolCallRequest(val id: String, val name: String, val arguments: String)

/**
 * One chat message, in the OpenAI chat format.
 *
 * @property role "system", "user", "assistant" or "tool".
 * @property content The text; may be empty for an assistant message that only asks for tools.
 * @property toolCalls The tools an assistant message asked for; empty otherwise.
 * @property toolCallId For a "tool" message: which call this is the result of.
 */
data class ChatMessage(
    val role: String,
    val content: String,
    val toolCalls: List<ToolCallRequest> = emptyList(),
    val toolCallId: String? = null,
)

/** The LLM's reply: its text, and the tools it asked for (empty if it answered). */
data class AssistantReply(val content: String?, val toolCalls: List<ToolCallRequest> = emptyList())

/**
 * What memory needs from an LLM client.
 *
 * Memory uses an LLM to extract facts from messages and to write summaries;
 * the ready-made Agent also chats with it. Implement it for an on-device
 * model (only [complete] is needed) or use [OpenAICompatibleLLM].
 */
interface ChatModel {
    /** Return just the reply text; [temperature] null means the model's default. */
    suspend fun chat(messages: List<ChatMessage>, temperature: Double? = null): String =
        complete(messages, null, temperature).content.orEmpty()

    /**
     * Return the whole reply: its text, and its tool calls if it asked for tools.
     *
     * @param messages The chat so far.
     * @param tools Tool definitions the model may call (OpenAI format), or null.
     *     A model without tool calling can ignore them and just answer.
     * @param temperature Overrides the default for this one call; null = the default.
     */
    suspend fun complete(
        messages: List<ChatMessage>,
        tools: List<JsonObject>? = null,
        temperature: Double? = null,
    ): AssistantReply
}

/**
 * A chat model behind any OpenAI-compatible API (OpenAI, Nebius, Ollama, LM Studio...).
 *
 * @property settings The server, key, model and default temperature in use.
 */
class OpenAICompatibleLLM(
    val settings: LLMSettings,
    private val http: OkHttpClient = sharedHttp,
) : ChatModel {
    /** Set up a client for [model] (no request is made yet). */
    constructor(model: String, apiKey: String?, baseUrl: String = "https://api.openai.com/v1", temperature: Double = 0.3) :
        this(LLMSettings(baseUrl = baseUrl, apiKey = apiKey, model = model, temperature = temperature))

    /** The model name, e.g. "gpt-4o-mini". */
    val model: String get() = settings.model

    /**
     * Return the whole reply message.
     *
     * @throws LLMException If the server can't be reached or refuses the request.
     */
    override suspend fun complete(
        messages: List<ChatMessage>,
        tools: List<JsonObject>?,
        temperature: Double?,
    ): AssistantReply {
        val body = buildJsonObject {
            put("model", settings.model)
            put("messages", JsonArray(messages.map(::toJson)))
            put("temperature", temperature ?: settings.temperature)
            if (!tools.isNullOrEmpty()) put("tools", JsonArray(tools))
        }
        val reply = postJson(http, settings.baseUrl, "/chat/completions", settings.apiKey, body)
        val message = reply["choices"]?.jsonArray?.firstOrNull()?.jsonObject?.get("message")?.jsonObject
            ?: throw LLMException("No reply message from ${settings.baseUrl}")
        val calls = (message["tool_calls"] as? JsonArray).orEmpty().map { it.jsonObject }.map { call ->
            val function = call["function"]!!.jsonObject
            ToolCallRequest(
                id = call["id"]?.jsonPrimitive?.contentOrNull.orEmpty(),
                name = function["name"]?.jsonPrimitive?.contentOrNull.orEmpty(),
                arguments = function["arguments"]?.jsonPrimitive?.contentOrNull ?: "{}",
            )
        }
        val content = (message["content"] as? JsonPrimitive)?.contentOrNull
        return AssistantReply(content, calls)
    }

    companion object {
        /** Return a client set up from OPENAI_BASE_URL, OPENAI_API_KEY, LLM_MODEL and LLM_TEMPERATURE. */
        fun fromEnv(env: (String) -> String? = System::getenv) = OpenAICompatibleLLM(LLMSettings.fromEnv(env))

        internal fun toJson(message: ChatMessage): JsonObject = buildJsonObject {
            put("role", message.role)
            put("content", message.content)
            if (message.toolCalls.isNotEmpty()) {
                put("tool_calls", JsonArray(message.toolCalls.map { call ->
                    buildJsonObject {
                        put("id", call.id)
                        put("type", "function")
                        put("function", buildJsonObject {
                            put("name", call.name)
                            put("arguments", call.arguments)
                        })
                    }
                }))
            }
            message.toolCallId?.let { put("tool_call_id", it) } ?: Unit
        }
    }
}

private fun JsonArray?.orEmpty(): List<kotlinx.serialization.json.JsonElement> =
    if (this == null || this == JsonNull) emptyList() else this
