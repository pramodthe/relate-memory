package io.github.pramodthe.relatememory.adkexample

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.google.adk.kt.models.openai.ChatCompletions
import com.google.adk.kt.runners.InMemoryRunner
import com.google.adk.kt.types.Content
import com.google.adk.kt.types.HttpOptions
import com.google.adk.kt.types.Part
import io.github.pramodthe.relatememory.Memory
import io.github.pramodthe.relatememory.adk.RelateMemoryService
import io.github.pramodthe.relatememory.adk.RememberedTurn
import io.github.pramodthe.relatememory.memory.newSessionId
import io.github.pramodthe.relatememory.providers.OpenAICompatibleLLM
import io.github.pramodthe.relatememory.providers.OpenAIEmbedder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File

/*
 * Everything this app needs to give a Google ADK agent long-term memory:
 * open a Memory, wrap it in a RelateMemoryService, build the agent with
 * memoryService.agent(...), and run it with the service as ADK's memory service.
 */

private const val APP = "adk_example"
private const val USER = "me"

/** One message on screen. */
data class Line(val fromUser: Boolean, val text: String)

/**
 * What the screen shows.
 *
 * @property learned What memory learned from the last turn, e.g. "Anna RECOMMENDED Hotel Granvia".
 * @property facts Everything memory knows now (shown on request); null when hidden.
 */
data class ChatState(
    val ready: Boolean = false,
    val busy: Boolean = false,
    val lines: List<Line> = emptyList(),
    val learned: List<String> = emptyList(),
    val facts: List<String>? = null,
    val chat: Int = 1,
    val error: String? = null,
)

/** Holds the memory and the ADK agent, and runs each turn off the main thread. */
class ChatViewModel(app: Application) : AndroidViewModel(app) {
    private val _state = MutableStateFlow(ChatState())
    val state: StateFlow<ChatState> = _state

    private var memory: Memory? = null
    private var memoryService: RelateMemoryService? = null
    private var runner: InMemoryRunner? = null
    private var sessionId = newSessionId()

    init {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                // The memory file lives in the app's own storage; the LLM learns facts from each turn.
                val opened = Memory.open(
                    path = File(app.filesDir, "memory.rl").path,
                    llm = OpenAICompatibleLLM(BuildConfig.LLM_MODEL, BuildConfig.LLM_API_KEY, BuildConfig.LLM_BASE_URL),
                    embedder = OpenAIEmbedder(BuildConfig.EMBEDDING_MODEL, BuildConfig.EMBEDDING_API_KEY, BuildConfig.EMBEDDING_BASE_URL),
                )
                val service = RelateMemoryService(opened)
                // An ADK LlmAgent with memory in its prompt, memory's tools, and learning after each turn.
                val agent = service.agent(
                    model = ChatCompletions(
                        name = BuildConfig.LLM_MODEL, apiKey = BuildConfig.LLM_API_KEY,
                        httpOptions = HttpOptions(baseUrl = BuildConfig.LLM_BASE_URL),
                    ),
                    instruction = "You are a friendly travel assistant.",
                    onRemembered = ::showLearned,
                )
                memory = opened
                memoryService = service
                runner = InMemoryRunner(agent = agent, appName = APP, memoryService = service)
                _state.update { it.copy(ready = true) }
            } catch (error: Exception) {
                _state.update { it.copy(error = "Could not open memory: ${error.message}") }
            }
        }
    }

    /** Send a message; the answer shows as soon as the model gives it, then what memory learned. */
    fun send(text: String) {
        val runner = runner ?: return
        val service = memoryService ?: return
        if (text.isBlank() || _state.value.busy) return
        _state.update { it.copy(busy = true, error = null, learned = emptyList(), lines = it.lines + Line(true, text.trim())) }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                // A chat ADK hasn't seen in this run starts with memory's copy of its messages.
                service.openSession(runner.sessionService, APP, USER, sessionId)
                val message = Content(role = "user", parts = listOf(Part(text = text.trim())))
                runner.runAsync(userId = USER, sessionId = sessionId, newMessage = message).collect { event ->
                    val reply = event.content?.parts.orEmpty().filter { it.thought != true }.mapNotNull { it.text }.joinToString(" ").trim()
                    if (event.author != "user" && !event.partial && reply.isNotEmpty()) {
                        _state.update { it.copy(lines = it.lines + Line(false, reply)) }
                    }
                }
            } catch (error: Exception) {
                _state.update { it.copy(error = "The model failed: ${error.message}") }
            } finally {
                _state.update { it.copy(busy = false) }
            }
        }
    }

    /** Start a new conversation: the agent no longer sees this one, but memory still knows what was said. */
    fun newChat() {
        if (_state.value.busy) return
        sessionId = newSessionId()
        _state.update { it.copy(lines = emptyList(), learned = emptyList(), chat = it.chat + 1) }
    }

    /** Show (or hide) every fact memory holds now. */
    fun toggleFacts() {
        if (_state.value.facts != null) {
            _state.update { it.copy(facts = null) }
            return
        }
        val memory = memory ?: return
        val service = memoryService ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val user = service.memoryUserId(APP, USER)
            val facts = memory.facts(user).map { it.toString() } +
                memory.preferences(user).map { "prefers: ${it.preference}" }
            _state.update { it.copy(facts = facts) }
        }
    }

    // Called by the agent's learning callback after each turn is saved.
    private fun showLearned(turn: RememberedTurn) {
        val update = turn.saved.update
        val learned = update.relations.map { it.toString() } + update.preferenceChanges.map { "prefers: ${it.preference.preference}" }
        _state.update { it.copy(learned = learned) }
    }

    override fun onCleared() {
        memory?.close()
    }
}
