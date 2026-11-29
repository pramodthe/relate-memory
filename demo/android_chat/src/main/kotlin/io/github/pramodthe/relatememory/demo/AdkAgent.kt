package io.github.pramodthe.relatememory.demo

import com.google.adk.kt.models.LlmRequest
import com.google.adk.kt.models.LlmResponse
import com.google.adk.kt.models.Model
import com.google.adk.kt.models.openai.ChatCompletions
import com.google.adk.kt.runners.InMemoryRunner
import com.google.adk.kt.sessions.InMemorySessionService
import com.google.adk.kt.types.Content
import com.google.adk.kt.types.HttpOptions
import com.google.adk.kt.types.Part
import io.github.pramodthe.relatememory.Memory
import io.github.pramodthe.relatememory.adk.RelateMemoryService
import io.github.pramodthe.relatememory.adk.RememberedTurn
import io.github.pramodthe.relatememory.agent.Turn
import io.github.pramodthe.relatememory.ingestion.MemoryUpdate
import io.github.pramodthe.relatememory.providers.ChatMessage
import kotlinx.coroutines.flow.Flow

/*
 * The chat agent built with Google's ADK for Kotlin instead of relate-memory's own
 * agent, as any app would add it (relate-memory-adk's public API): ADK's
 * OpenAI-compatible model in memoryService.agent(...), and memoryService.openSession
 * for chats ADK hasn't seen. It reads and writes the same memory, so the Chat,
 * Graph and Memory tabs show what it learned, as with the app's own agent. The
 * rest is for this app's screens: the prompt and the Turn its trace view shows.
 */

/** ADK's app name for the demo; memory users are the app's own (shared across apps). */
private const val APP = "relate_memory_demo"

/** The app's chat agent on Google ADK, over the open [memory]. */
class AdkAgent(private val memory: Memory) {
    private val sessions = InMemorySessionService()
    private val model = RecordingModel(ChatCompletions(
        name = BuildConfig.LLM_MODEL, apiKey = BuildConfig.LLM_API_KEY, httpOptions = HttpOptions(baseUrl = BuildConfig.LLM_BASE_URL),
    ))
    // What the turn being answered saved (one turn at a time: the app waits for each).
    @Volatile private var remembered: RememberedTurn? = null
    // One agent that learns from what it saves (the chat, a scenario's story) and one
    // that only saves (the evaluation's questions): memory is the same.
    private val learner = RelateMemoryService(memory, shareAcrossApps = true)
    private val learning = runner(learner)
    private val reading = runner(RelateMemoryService(memory, shareAcrossApps = true, learn = false))

    private fun runner(service: RelateMemoryService) = InMemoryRunner(
        agent = service.agent(model, instruction = "You are a helpful assistant in an ongoing conversation with the user.",
            onRemembered = { remembered = it }),
        appName = APP, sessionService = sessions, memoryService = service,
    )

    /**
     * Answer one message, then save the turn (and with [learn], learn from it).
     *
     * A chat ADK hasn't seen in this run (e.g. after a restart) starts with
     * memory's copy of its messages, so the model sees the conversation so far.
     *
     * @param onReply Called with the answer as soon as the model gives it, before
     *     memory saves the turn and learns from it.
     * @return The turn as the app's own agent gives it: answer, prompt (what
     *     memory showed the model), tool calls, what was learned and the trace id.
     */
    suspend fun handleTurn(userId: String, sessionId: String, text: String, learn: Boolean, onReply: (String) -> Unit = {}): Turn {
        learner.openSession(sessions, APP, userId, sessionId)
        synchronized(model.requests) { model.requests.clear() }
        remembered = null
        var reply = ""
        val runner = if (learn) learning else reading
        runner.runAsync(userId = userId, sessionId = sessionId, newMessage = Content(role = "user", parts = listOf(Part(text = text))))
            .collect { event ->
                val texts = event.content?.parts.orEmpty().filter { !it.text.isNullOrEmpty() && it.thought != true }.map { it.text!! }
                if (!event.partial && event.author != "user" && texts.isNotEmpty()) {
                    reply = texts.joinToString(" ").trim()
                    onReply(reply)
                }
            }
        val turn = remembered
        val requests = synchronized(model.requests) { model.requests.toList() }
        // As the app's own agent reports it: the prompt first, then one assistant message per LLM call.
        val sent = listOf(ChatMessage("system", requests.firstOrNull()?.let(::promptText).orEmpty()), ChatMessage("user", text)) +
            requests.map { ChatMessage("assistant", "") }
        return Turn(reply, sent, turn?.calls.orEmpty(), turn?.saved?.update ?: MemoryUpdate(), turn?.traceId)
    }
}

/** ADK's model, keeping each request so the app can show what the model was shown. */
private class RecordingModel(private val inner: Model) : Model {
    override val name: String get() = inner.name
    val requests = mutableListOf<LlmRequest>()

    override fun generateContent(request: LlmRequest, stream: Boolean): Flow<LlmResponse> {
        synchronized(requests) { requests += request }
        return inner.generateContent(request, stream)
    }
}

/** What the model was shown: the instruction (with memory's block) and the messages. */
private fun promptText(request: LlmRequest): String =
    (request.config.systemInstruction?.parts.orEmpty() + request.contents.flatMap { it.parts }).mapNotNull { it.text }.joinToString("\n")
