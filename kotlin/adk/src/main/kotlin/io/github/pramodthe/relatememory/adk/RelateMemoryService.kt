/*
 * Google ADK (Agent Development Kit) for Kotlin: relate-memory as an ADK memory service.
 *
 * An ADK agent gets this memory in three ways, from one object:
 *
 *     val memoryService = RelateMemoryService(Memory.open("memory.rl", llm = myLlm, embedder = myEmbedder))
 *     val agent = memoryService.agent(
 *         model = ChatCompletions(name = "my-model", apiKey = key, httpOptions = HttpOptions(baseUrl = url)),
 *         instruction = "You are a helpful assistant.",
 *     )
 *     val runner = InMemoryRunner(agent = agent, appName = "my_app", memoryService = memoryService)
 *
 * agent() is a plain LlmAgent with three things added; to build your own, add them yourself:
 *
 *     LlmAgent(..., instruction = memoryService.agentInstruction("You are a helpful assistant."),
 *         tools = listOf(PreloadMemoryTool()) + memoryService.tools(),   // recall
 *         afterAgentCallbacks = listOf(memoryService.rememberTurn))      // learning
 *
 * - Recall: ADK's PreloadMemoryTool (and LoadMemoryTool) ask the memory service;
 *   it answers with the current facts and preferences that match, how similar
 *   past questions were answered, and the matching messages from earlier
 *   conversations (dated, and marked when what they said has since changed).
 * - Tools: tools() gives the agent memory's own tools (facts about an entity,
 *   mentions, preference history, message search...) as ADK tools.
 * - Learning: rememberTurn (an after-agent callback) saves each turn's messages,
 *   learns facts and preferences from them (one LLM call per message, with the
 *   Memory's own LLM), and records how the turn was answered (reasoning memory),
 *   so similar later questions reuse what worked.
 *
 * The same integration as the Python package's relate_memory.integrations.adk.
 */
package io.github.pramodthe.relatememory.adk

import com.google.adk.kt.agents.CallbackContext
import com.google.adk.kt.agents.Instruction
import com.google.adk.kt.agents.LlmAgent
import com.google.adk.kt.callbacks.AfterAgentCallback
import com.google.adk.kt.callbacks.CallbackChoice
import com.google.adk.kt.events.Event
import com.google.adk.kt.memory.MemoryEntry
import com.google.adk.kt.memory.MemoryService
import com.google.adk.kt.memory.SearchMemoryResponse
import com.google.adk.kt.models.Model
import com.google.adk.kt.sessions.Session
import com.google.adk.kt.sessions.SessionKey
import com.google.adk.kt.sessions.SessionService
import com.google.adk.kt.tools.BaseTool
import com.google.adk.kt.tools.PreloadMemoryTool
import com.google.adk.kt.tools.ToolContext
import com.google.adk.kt.types.Content
import com.google.adk.kt.types.FunctionDeclaration
import com.google.adk.kt.types.Part
import com.google.adk.kt.types.Schema
import com.google.adk.kt.types.Type
import io.github.pramodthe.relatememory.AddResult
import io.github.pramodthe.relatememory.ChatTurn
import io.github.pramodthe.relatememory.Memory
import io.github.pramodthe.relatememory.agent.TOOL_SPECS
import io.github.pramodthe.relatememory.agent.ToolCall
import io.github.pramodthe.relatememory.agent.memoryGuidance
import io.github.pramodthe.relatememory.memory.outOfDateNote
import io.github.pramodthe.relatememory.memory.pastTasksBlock
import io.github.pramodthe.relatememory.memory.preferencesBlock
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.ZoneOffset
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.abs

/** Session id for events added without one (addEventsToMemory with no sessionId). */
const val LOOSE_EVENTS = "adk-events"

/** Session id for explicit memories (addMemory). */
const val EXPLICIT_MEMORIES = "adk-memories"

// Invocation id of the earlier messages openSession puts in a new ADK session:
// not a turn of this run, so rememberTurn never saves them again.
private const val EARLIER = "relate-memory-earlier"

/**
 * What [RelateMemoryService.remember] saved for one turn.
 *
 * @property saved The turn's saved messages and what memory learned from them.
 * @property traceId The turn's reasoning trace, for Memory.setFeedback (👍/👎);
 *     null if the turn had no question and answer to record.
 * @property calls The turn's tool calls, round by round, as recorded. Empty if none.
 */
data class RememberedTurn(val saved: AddResult, val traceId: String?, val calls: List<ToolCall>)

/**
 * An ADK memory service backed by relate-memory, with its tools and a learning callback.
 *
 * Pass it to ADK's runner as `memoryService`; add [tools] and ADK's
 * PreloadMemoryTool to the agent's tools, and [rememberTurn] to its
 * `afterAgentCallbacks` (see the file's example).
 *
 * Saving is the app's choice, as in ADK: [rememberTurn] saves every turn (and
 * records reasoning memory); [addSessionToMemory] saves a whole session (only
 * its messages not saved yet, so calling it again is safe). Both save the same
 * messages: every user and agent message with text, in order.
 *
 * Each ADK user has their own memory. By default memory is also kept apart per
 * ADK app (the memory user id is "<appName>:<userId>", see [memoryUserId]).
 *
 * @property memory The relate-memory Memory (its file, LLM and embedder).
 * @property learn Learn facts and preferences from saved messages (an LLM call
 *     per message); false only saves and searches messages.
 * @param shareAcrossApps One memory per ADK user for all apps (true), or one per
 *     app and user (false, ADK's own scoping).
 * @param searchLimit The most entities and messages a search returns, e.g. 5.
 * @param dispatcher Where memory's database reads run, e.g. Dispatchers.IO (the default).
 */
class RelateMemoryService(
    val memory: Memory,
    private val shareAcrossApps: Boolean = false,
    val learn: Boolean = true,
    private val searchLimit: Int = 5,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
) : MemoryService {
    // Saves run one at a time, so a session's messages stay in order.
    private val saving = Mutex()

    // Memory-tool calls of the turns in progress, by (invocation id, function call id),
    // for rememberTurn to record with the turn.
    internal val calls = ConcurrentHashMap<Pair<String, String>, ToolCall>()

    // Turns already saved (with sub-agents, each agent's callback fires for the same
    // turn); only the latest 1000 are kept.
    private val remembered = object : LinkedHashMap<String, Unit>() {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Unit>?) = size > 1000
    }

    /**
     * Return guidance to add to the agent's instruction: how to read memory and use its tools.
     *
     * Today's date (memory shows the date of each message, so the model can
     * judge what is current), how to treat what memory shows, and when memory's
     * tools are worth calling: the same guidance as relate-memory's own agent.
     * Has no curly braces, so it is safe in ADK's instruction templates.
     *
     * @param now The date to give as today; the default is the real now.
     * @return The guidance text.
     */
    fun instruction(now: OffsetDateTime = OffsetDateTime.now()): String = memoryGuidance(now)

    /**
     * Return an ADK instruction: your own text, then memory's guidance (dated each turn).
     *
     * @param base The agent's own instruction, e.g. "You are a friendly travel assistant.".
     * @return The instruction for LlmAgent's `instruction`.
     */
    fun agentInstruction(base: String): Instruction =
        Instruction { _ -> Content(role = "user", parts = listOf(Part(text = base.trimEnd() + "\n\n" + instruction()))) }

    /**
     * Return an ADK agent with this memory: what memory knows in its prompt, memory's tools, and learning.
     *
     * The agent gets ADK's PreloadMemoryTool (each turn, what memory knows about
     * the message goes in the prompt), memory's own tools, your [otherTools], and
     * memory's learning callback (each turn is saved and learned from). Its
     * instruction is yours followed by memory's guidance, dated each turn. For
     * other LlmAgent options (sub-agents, more callbacks), build the LlmAgent
     * yourself with [tools], [agentInstruction] and [rememberTurn].
     *
     * @param model Any ADK model, e.g. ChatCompletions(name = "my-model", apiKey = key,
     *     httpOptions = HttpOptions(baseUrl = url)) for an OpenAI-compatible API.
     * @param name The agent's name, e.g. "assistant".
     * @param instruction The agent's own instruction, e.g. "You are a friendly travel assistant.".
     * @param otherTools The agent's other tools, given after memory's. Empty by default.
     * @param onRemembered Called after each turn is saved, with what was saved and
     *     learned and the trace id (e.g. to show what memory learned, or for
     *     Memory.setFeedback); null for none.
     * @return The agent, for ADK's runner (with this service as its memoryService).
     */
    fun agent(
        model: Model,
        name: String = "assistant",
        instruction: String = "You are a helpful assistant.",
        otherTools: List<BaseTool> = emptyList(),
        onRemembered: (suspend (RememberedTurn) -> Unit)? = null,
    ): LlmAgent = LlmAgent(
        name = name,
        model = model,
        instruction = agentInstruction(instruction),
        tools = listOf(PreloadMemoryTool()) + tools() + otherTools,
        afterAgentCallbacks = listOf(
            if (onRemembered == null) {
                rememberTurn
            } else {
                AfterAgentCallback { context ->
                    remember(context)?.let { onRemembered(it) }
                    CallbackChoice.Continue(Unit)
                }
            },
        ),
    )

    /**
     * Return the ADK session for one of memory's chats, started with the chat's earlier messages.
     *
     * ADK's session service may not have a chat that memory has (its
     * InMemorySessionService forgets everything on a restart). Then the session
     * is created with memory's copy of the chat's messages, so the model sees
     * the conversation so far; they are not saved to memory again. A session
     * ADK already has is returned as it is.
     *
     * @param sessions ADK's session service, e.g. runner.sessionService.
     * @param appName The ADK app, e.g. "my_app".
     * @param userId The ADK user, e.g. "alice".
     * @param sessionId The chat, e.g. "chat-1".
     * @param agentName The name of the agent the earlier answers are from, e.g. "assistant".
     * @return The session, with memory's messages of the chat if it was new (none for a new chat).
     */
    suspend fun openSession(
        sessions: SessionService,
        appName: String,
        userId: String,
        sessionId: String,
        agentName: String = "assistant",
    ): Session {
        val key = SessionKey(appName, userId, sessionId)
        sessions.getSession(key)?.let { return it }
        val session = sessions.createSession(key)
        for (m in memory.conversation(memoryUserId(appName, userId), sessionId)) {
            val byUser = m.role == "user"
            sessions.appendEvent(session, Event(
                invocationId = EARLIER,
                author = if (byUser) "user" else agentName,
                content = Content(role = if (byUser) "user" else "model", parts = listOf(Part(text = m.content))),
                timestamp = m.createdAt?.toInstant()?.toEpochMilli() ?: System.currentTimeMillis(),
            ))
        }
        return sessions.getSession(key) ?: session
    }

    /** Return the memory user id for an ADK app and user, e.g. "my_app:alice". */
    fun memoryUserId(appName: String, userId: String): String = if (shareAcrossApps) userId else "$appName:$userId"

    // --- saving -----------------------------------------------------------------

    /**
     * Save a session's messages not saved yet, and learn from them.
     *
     * A session may be added many times: the messages already in memory for it
     * are skipped (by count, in order), so only new ones are saved.
     *
     * @param session The ADK session.
     * @throws IllegalArgumentException If the session has no id.
     */
    override suspend fun addSessionToMemory(session: Session) {
        val user = memoryUserId(session.key.appName, session.key.userId)
        val sessionId = requireNotNull(session.key.id) { "the session has no id" }
        val messages = messagesOf(session.events.toList())
        saving.withLock {
            val new = messages.drop(memory.conversation(user, sessionId).size)
            if (new.isNotEmpty()) memory.add(new, user, sessionId, extract = learn)
        }
    }

    /**
     * Save some events' messages (a delta, e.g. the latest turn), and learn from them.
     *
     * @param appName The ADK app.
     * @param userId The ADK user.
     * @param events The events to save; those without text are skipped.
     * @param sessionId The session they belong to; null saves them in a session of
     *     their own ([LOOSE_EVENTS]).
     * @param customMetadata Ignored.
     */
    override suspend fun addEventsToMemory(
        appName: String,
        userId: String,
        events: List<Event>,
        sessionId: String?,
        customMetadata: Map<String, Any?>?,
    ) {
        val messages = messagesOf(events)
        if (messages.isEmpty()) return
        saving.withLock { memory.add(messages, memoryUserId(appName, userId), sessionId ?: LOOSE_EVENTS, extract = learn) }
    }

    /**
     * Save explicit memory items, and learn from them.
     *
     * Each item is saved as a message: as the user's when its author is "user"
     * or missing (so facts in it count as the user's), else as the assistant's.
     * They go in a session of their own ([EXPLICIT_MEMORIES]).
     *
     * @param appName The ADK app.
     * @param userId The ADK user.
     * @param memories e.g. listOf(MemoryEntry(Content(parts = listOf(Part(text = "I'm vegetarian."))))).
     * @param customMetadata Ignored.
     */
    override suspend fun addMemory(
        appName: String,
        userId: String,
        memories: List<MemoryEntry>,
        customMetadata: Map<String, Any?>?,
    ) {
        val messages = memories.mapNotNull { entry ->
            val text = textOf(entry.content)
            val role = if (entry.author == null || entry.author == "user") "user" else "assistant"
            text.takeIf { it.isNotEmpty() }?.let { ChatTurn(role, it, parseTime(entry.timestamp)) }
        }
        if (messages.isEmpty()) return
        saving.withLock { memory.add(messages, memoryUserId(appName, userId), EXPLICIT_MEMORIES, extract = learn) }
    }

    // --- recall -----------------------------------------------------------------

    /**
     * Find what memory knows that is relevant to a query (no LLM call).
     *
     * @param appName The ADK app.
     * @param userId The ADK user.
     * @param query Usually the user's message, e.g. "Which hotel did my sister recommend?".
     * @return First, if there is any, one entry by "memory" with the current facts
     *     about the entities the query names, the user's preferences, and how
     *     similar past questions were answered. Then the matching messages from
     *     all the user's conversations, best first, each with its author ("user"
     *     or "assistant"), time, id (for [deleteMemory]) and a note when what it
     *     said, or what an answer relied on, has since changed. An answer the user
     *     marked right (👍) says so; one they marked wrong (👎) is left out.
     *     Empty if memory knows nothing relevant.
     */
    override suspend fun searchMemory(appName: String, userId: String, query: String): SearchMemoryResponse {
        val user = memoryUserId(appName, userId)
        val client = memory.client
        val found = memory.search(query, user, limit = searchLimit)
        return withContext(dispatcher) {
            val sections = mutableListOf<String>()
            val facts = found.entities.flatMap { it.facts }.distinct()
            if (facts.isNotEmpty()) sections += "<known_facts>\n" + facts.joinToString("\n") { "- $it" } + "\n</known_facts>"
            preferencesBlock(client.longTerm.preferences.active(user)).takeIf { it.isNotEmpty() }?.let { sections += it }
            pastTasksBlock(client.reasoning.pastTasks(user, query)).takeIf { it.isNotEmpty() }?.let { sections += it }
            val entries = mutableListOf<MemoryEntry>()
            if (sections.isNotEmpty()) entries += MemoryEntry(content = contentOf(sections.joinToString("\n\n")), author = "memory")
            val ids = found.messages.map { it.message.id }
            val ended = client.longTerm.entities.endedFactsStatedIn(ids)
            val answers = client.reasoning.answerStatus(user, ids)
            // A note's or an email's words are by their source, e.g. `email "Moving!" from Anna`.
            val sources = client.sources.labels(user, found.messages.map { it.sessionId })
            for (hit in found.messages) {
                val m = hit.message
                val answer = answers[m.id]
                if (answer?.feedback == "down") continue // the user said this answer was wrong: don't show it again
                var note = outOfDateNote(ended[m.id].orEmpty() + answer?.endedFacts.orEmpty())
                if (answer?.feedback == "up") note += " [the user confirmed this answer]"
                entries += MemoryEntry(
                    content = contentOf(m.content + note),
                    id = m.id,
                    author = sources[hit.sessionId] ?: if (m.role == "user") "user" else "assistant",
                    timestamp = m.createdAt?.toString(),
                    customMetadata = mapOf("session_id" to hit.sessionId),
                )
            }
            SearchMemoryResponse(entries)
        }
    }

    /**
     * Delete one saved message, by the id [searchMemory] gave it.
     *
     * Facts learned from it stay in memory (as when deleting a message
     * directly). Does nothing if this user has no message with that id. (ADK
     * for Kotlin's MemoryService has no delete; this is relate-memory's own.)
     *
     * @param appName The ADK app.
     * @param userId The ADK user.
     * @param memoryId A MemoryEntry.id from searchMemory; null does nothing.
     */
    suspend fun deleteMemory(appName: String, userId: String, memoryId: String?) {
        if (memoryId == null) return
        withContext(dispatcher) { memory.client.shortTerm.deleteMessage(memoryUserId(appName, userId), memoryId) }
    }

    // --- tools and the learning callback ------------------------------------------

    /**
     * Return memory's tools as ADK tools, for the agent's `tools`.
     *
     * The same tools as relate-memory's own agent: search_memory,
     * get_entity_mentions, get_entity_relations, find_entities,
     * get_preference_history and (if the Memory has an LLM)
     * summarize_conversation. They only read memory, for the user and session of
     * the call; [rememberTurn] records how they were used.
     *
     * @param includeSummary Also give summarize_conversation (needs the Memory's LLM).
     * @return The tools, in that order.
     */
    fun tools(includeSummary: Boolean = true): List<BaseTool> {
        val summary = includeSummary && runCatching { memory.llm }.isSuccess
        return TOOL_SPECS.map { it["function"]!!.jsonObject }
            .filter { summary || it.string("name") != "summarize_conversation" }
            .map { MemoryTool(this, it) }
    }

    /**
     * The after-agent callback: save the turn, learn from it, and record how it was answered.
     *
     * Use it in the agent's `afterAgentCallbacks`. It never changes the agent's
     * answer. See [remember].
     */
    val rememberTurn: AfterAgentCallback = AfterAgentCallback { context ->
        remember(context)
        CallbackChoice.Continue(Unit)
    }

    /**
     * Save the turn's messages, learn from them, and record the turn in reasoning memory.
     *
     * Saves the turn's messages (the user's and the agent's, with text) to memory
     * and learns from them, then records the question, the answer, and the tools
     * called (memory's own, with what they found and whether they led to the
     * answer, and any other tool). With sub-agents, each turn is saved once.
     * Call it from your own after-agent callback to get what was saved (e.g. to
     * show what memory learned, or the trace id for 👍/👎).
     *
     * @param context ADK's callback context for the turn.
     * @return What was saved; null if the turn was already saved or has no
     *     message with text.
     */
    suspend fun remember(context: CallbackContext): RememberedTurn? {
        val session = context.session
        val sessionId = session.key.id ?: return null
        val user = memoryUserId(session.key.appName, session.key.userId)
        val invocation = context.invocationId
        synchronized(remembered) { if (remembered.put(invocation, Unit) != null) return null }
        try {
            val events = session.events.toList().filter { it.invocationId == invocation }
            val messages = messagesOf(events)
            if (messages.isEmpty()) return null
            val saved = saving.withLock { memory.add(messages, user, sessionId, extract = learn) }
            val question = saved.messages.firstOrNull { it.role == "user" }
            val reply = messages.lastOrNull { it.role == "assistant" }?.content
            if (question == null || reply == null) return RememberedTurn(saved, null, emptyList())
            val calls = turnCalls(invocation, events)
            val started = OffsetDateTime.ofInstant(Instant.ofEpochMilli(events.first().timestamp), ZoneOffset.UTC)
            return RememberedTurn(saved, memory.recordTurn(user, sessionId, question, reply, calls, started), calls)
        } finally {
            calls.keys.removeIf { it.first == invocation } // what is left of this turn
        }
    }

    /** The turn's tool calls, round by round (one model reply = one round). */
    private fun turnCalls(invocation: String, events: List<Event>): List<ToolCall> {
        val results = events.flatMap { it.functionResponses() }.associate { it.id to it.response }
        val out = mutableListOf<ToolCall>()
        var step = 0
        for (event in events) {
            val requested = event.functionCalls()
            if (requested.isEmpty()) continue
            step++
            for (fc in requested) {
                val call = calls.remove(invocation to (fc.id ?: "")) ?: run {
                    // Another tool (LoadMemoryTool, a search tool...): what it returned.
                    val result = results[fc.id]
                    ToolCall(fc.name, toJson(fc.args).toString(), toJson(result).toString().take(2000), found = !result.isNullOrEmpty())
                }
                out += call.copy(step = step)
            }
        }
        return out
    }
}

/** One of memory's tools as an ADK tool (declared with its JSON schema). */
private class MemoryTool(private val service: RelateMemoryService, spec: JsonObject) :
    BaseTool(name = spec.string("name"), description = spec.string("description")) {

    private val parameters = schemaOf(spec["parameters"]!!.jsonObject)

    override fun declaration() = FunctionDeclaration(name = name, description = description, parameters = parameters)

    override suspend fun run(context: ToolContext, args: Map<String, Any?>): Any {
        val session = context.session
        val user = service.memoryUserId(session.key.appName, session.key.userId)
        val call = service.memory.tools(user, session.key.id ?: "").run(name, toJson(args).toString())
        context.functionCallId?.let { service.calls[context.invocationId to it] = call }
        return call.result
    }
}

/** A JSON schema (as in memory's tool specs) as ADK's Schema. */
private fun schemaOf(json: JsonObject): Schema = Schema(
    type = (json["type"] as? JsonPrimitive)?.content?.let { Type.valueOf(it.uppercase()) },
    properties = (json["properties"] as? JsonObject)?.mapValues { schemaOf(it.value.jsonObject) },
    items = (json["items"] as? JsonObject)?.let(::schemaOf),
    required = (json["required"] as? JsonArray)?.map { it.jsonPrimitive.content },
    description = (json["description"] as? JsonPrimitive)?.content,
    enum = (json["enum"] as? JsonArray)?.map { it.jsonPrimitive.content },
)

private fun JsonObject.string(key: String) = this[key]!!.jsonPrimitive.content

/** The text of a message: its text parts (not the model's thoughts), joined. */
private fun textOf(content: Content?): String =
    content?.parts.orEmpty().filter { !it.text.isNullOrEmpty() && it.thought != true }.joinToString(" ") { it.text!! }.trim()

/** The events that are messages: text from the user or an agent, in order (tool calls left out). */
private fun messagesOf(events: List<Event>): List<ChatTurn> = events.filter { !it.partial }.mapNotNull { event ->
    val text = textOf(event.content)
    if (text.isEmpty()) return@mapNotNull null
    val at = event.timestamp.takeIf { it > 0 }?.let { OffsetDateTime.ofInstant(Instant.ofEpochMilli(it), ZoneOffset.UTC) }
    ChatTurn(if (event.author == "user") "user" else "assistant", text, at)
}

private fun contentOf(text: String) = Content(role = "user", parts = listOf(Part(text = text)))

/** An ISO 8601 time (UTC if it has no zone); null if missing or unreadable. */
private fun parseTime(value: String?): OffsetDateTime? {
    if (value.isNullOrBlank()) return null
    return runCatching { OffsetDateTime.parse(value) }
        .recoverCatching { LocalDateTime.parse(value).atOffset(ZoneOffset.UTC) }
        .recoverCatching { LocalDate.parse(value).atStartOfDay().atOffset(ZoneOffset.UTC) }
        .getOrNull()
}

/** Plain values from ADK (maps, lists, strings, numbers) as JSON; whole numbers stay whole. */
internal fun toJson(value: Any?): JsonElement = when (value) {
    null -> JsonNull
    is JsonElement -> value
    is String -> JsonPrimitive(value)
    is Boolean -> JsonPrimitive(value)
    is Double -> if (value % 1.0 == 0.0 && abs(value) < 1e15) JsonPrimitive(value.toLong()) else JsonPrimitive(value)
    is Float -> if (value % 1f == 0f && abs(value) < 1e7f) JsonPrimitive(value.toLong()) else JsonPrimitive(value)
    is Number -> JsonPrimitive(value)
    is Map<*, *> -> JsonObject(value.entries.associate { (k, v) -> k.toString() to toJson(v) })
    is Iterable<*> -> JsonArray(value.map(::toJson))
    is Array<*> -> JsonArray(value.map(::toJson))
    else -> JsonPrimitive(value.toString())
}
