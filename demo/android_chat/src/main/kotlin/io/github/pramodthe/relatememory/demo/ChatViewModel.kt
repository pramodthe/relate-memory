package io.github.pramodthe.relatememory.demo

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.github.pramodthe.relatememory.Memory
import io.github.pramodthe.relatememory.agent.Agent
import io.github.pramodthe.relatememory.ingestion.MemoryUpdate
import io.github.pramodthe.relatememory.ingestion.MemoryWriter
import io.github.pramodthe.relatememory.memory.ConversationInfo
import io.github.pramodthe.relatememory.memory.KnowledgeGraph
import io.github.pramodthe.relatememory.memory.Message
import io.github.pramodthe.relatememory.memory.Preference
import io.github.pramodthe.relatememory.memory.Relation
import io.github.pramodthe.relatememory.memory.StepRecord
import io.github.pramodthe.relatememory.memory.ToolStats
import io.github.pramodthe.relatememory.memory.newSessionId
import io.github.pramodthe.relatememory.providers.OpenAICompatibleLLM
import io.github.pramodthe.relatememory.providers.OpenAIEmbedder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import java.io.File

/** Everything memory knows about this user, for the Memory tab. */
data class Overview(
    val facts: List<Relation> = emptyList(),
    val ended: List<Relation> = emptyList(),
    val preferences: List<Preference> = emptyList(),
    val tools: List<ToolStats> = emptyList(),
    val verdicts: Pair<Long, Long> = 0L to 0L,
    val mostTouched: List<String> = emptyList(),
)

/**
 * One message on screen; an answer also carries how it was answered.
 *
 * @property steps The tool rounds that produced this answer (empty: answered from the prompt).
 * @property update What long-term memory learned from this turn (only for turns of this run).
 * @property factsUsed The stored facts its tools relied on, shown after a 👎.
 */
data class ChatItem(
    val message: Message,
    val steps: List<StepRecord> = emptyList(),
    val traceId: String? = null,
    val feedback: String? = null,
    val update: MemoryUpdate? = null,
    val factsUsed: List<Pair<String, Boolean>>? = null,
    /** How long the answer took, in seconds (only for turns of this run). */
    val seconds: Double? = null,
    /** True while memory is still learning from this turn, in the background. */
    val learning: Boolean = false,
)

data class UiState(
    val ready: Boolean = false,
    val busy: Boolean = false,
    val error: String? = null,
    val sessionId: String = "",
    val items: List<ChatItem> = emptyList(),
    val chats: List<ConversationInfo> = emptyList(),
    val model: String = BuildConfig.LLM_MODEL,
    /** Grows after every change to memory, so the Graph and Memory tabs know to reload. */
    val version: Int = 0,
)

/** The demo's one user; each user's memory is separate. */
const val USER = "default"

/** Holds the memory file and the agent, and runs every turn off the main thread. */
class ChatViewModel(app: Application) : AndroidViewModel(app) {
    private val prefs = app.getSharedPreferences("chat", Application.MODE_PRIVATE)
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state

    private var memory: Memory? = null
    private var agent: Agent? = null
    private var writer: MemoryWriter? = null

    init {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                check(BuildConfig.LLM_API_KEY.isNotEmpty() && BuildConfig.LLM_MODEL.isNotEmpty()) {
                    "No LLM settings: put OPENAI_API_KEY and LLM_MODEL in the repo's .env and build again."
                }
                val llm = OpenAICompatibleLLM(BuildConfig.LLM_MODEL, BuildConfig.LLM_API_KEY, BuildConfig.LLM_BASE_URL)
                // A known vector size saves a slow "how big are your vectors?" call at every start.
                val embedder = OpenAIEmbedder(
                    BuildConfig.EMBEDDING_MODEL, BuildConfig.EMBEDDING_API_KEY, BuildConfig.EMBEDDING_BASE_URL,
                    knownDimensions = BuildConfig.EMBEDDING_DIMENSIONS.takeIf { it > 0 },
                )
                val opened = Memory.open(File(app.filesDir, "memory.rl").path, llm = llm, embedder = embedder)
                memory = opened
                // The agent answers; the writer learns from the turn afterwards, in
                // the background, so the answer shows as soon as it is ready.
                agent = Agent(opened.client, llm, USER, writeMemory = false)
                writer = MemoryWriter(opened.client, llm, USER)
                val session = prefs.getString("session", null) ?: newSessionId().also(::rememberSession)
                load(session)
            } catch (error: Exception) {
                _state.update { it.copy(error = "Could not open memory: ${error.message}") }
            }
        }
    }

    private fun rememberSession(id: String) = prefs.edit().putString("session", id).apply()

    // Rebuild the chat from the graph (like the Streamlit app after a reload):
    // messages, and for each answer its tool rounds and verdict.
    private suspend fun load(sessionId: String) {
        val m = memory ?: return
        val messages = m.conversation(USER, sessionId)
        val steps = m.client.reasoning.sessionSteps(USER, sessionId)
        val verdicts = m.client.reasoning.sessionFeedback(USER, sessionId)
        var question: Message? = null
        val items = messages.map { message ->
            if (message.role == "user") {
                question = message
                ChatItem(message)
            } else {
                val q = question
                ChatItem(message, steps[q?.id].orEmpty(), verdicts[q?.id]?.traceId, verdicts[q?.id]?.feedback)
            }
        }
        _state.update {
            it.copy(ready = true, sessionId = sessionId, items = items, chats = m.client.shortTerm.listConversations(USER),
                version = it.version + 1)
        }
    }

    /** Answer one message (shown as soon as it is ready), then learn from the turn in the background. */
    fun send(text: String) {
        val a = agent ?: return
        if (text.isBlank() || _state.value.busy) return
        val session = _state.value.sessionId
        val pending = Message("pending", "user", text, -1)
        _state.update { it.copy(busy = true, error = null, items = it.items + ChatItem(pending)) }
        viewModelScope.launch(Dispatchers.IO) {
            val started = System.nanoTime()
            val turn = try {
                a.handleTurn(session, text)
            } catch (error: Exception) {
                load(session)
                _state.update { it.copy(busy = false, error = "The LLM failed: ${error.message}") }
                return@launch
            }
            val seconds = (System.nanoTime() - started) / 1e9
            load(session)
            var question: Message? = null
            var answer: Message? = null
            _state.update { s ->
                val items = s.items.toMutableList()
                val last = items.indexOfLast { it.message.role == "assistant" }
                if (last >= 0) {
                    answer = items[last].message
                    question = items.getOrNull(last - 1)?.message?.takeIf { it.role == "user" }
                    items[last] = items[last].copy(steps = turn.steps, traceId = turn.traceId, seconds = seconds, learning = true)
                }
                s.copy(items = items, busy = false)
            }
            // Learn facts and preferences from both messages (two LLM calls), then show what was learned.
            val update = try {
                writer?.write(session, listOfNotNull(question, answer)) ?: MemoryUpdate()
            } catch (error: Exception) {
                MemoryUpdate(errors = listOf(error.message ?: "learning failed"))
            }
            _state.update { s ->
                s.copy(
                    items = s.items.map { if (it.message.id == answer?.id) it.copy(update = update, learning = false) else it },
                    version = s.version + 1,
                )
            }
        }
    }

    /** Mark an answer right ("up") or wrong ("down"); pressing the same one again clears it. */
    fun feedback(item: ChatItem, verdict: String) {
        val m = memory ?: return
        val traceId = item.traceId ?: return
        val next = if (item.feedback == verdict) null else verdict
        viewModelScope.launch(Dispatchers.IO) {
            m.setFeedback(USER, traceId, next)
            val used = if (next == "down") m.client.reasoning.factsUsed(USER, traceId) else null
            _state.update { s ->
                s.copy(items = s.items.map { if (it.traceId == traceId) it.copy(feedback = next, factsUsed = used) else it },
                    version = s.version + 1)
            }
        }
    }

    fun newChat() = switchTo(newSessionId())

    fun openChat(sessionId: String) = switchTo(sessionId)

    private fun switchTo(sessionId: String) {
        rememberSession(sessionId)
        viewModelScope.launch(Dispatchers.IO) { load(sessionId) }
    }

    /** Delete this chat's messages and traces (facts stay), then start a new one. */
    fun deleteChat() {
        val m = memory ?: return
        val session = _state.value.sessionId
        viewModelScope.launch(Dispatchers.IO) {
            m.deleteSession(USER, session)
            switchTo(newSessionId())
        }
    }

    /** Delete everything memory knows about the user. */
    fun forgetEverything() {
        val m = memory ?: return
        viewModelScope.launch(Dispatchers.IO) {
            m.forget(USER)
            switchTo(newSessionId())
        }
    }

    suspend fun graph(includeEnded: Boolean, includePreferences: Boolean): KnowledgeGraph =
        memory?.knowledgeGraph(USER, includeEnded = includeEnded, includePreferences = includePreferences)
            ?: KnowledgeGraph(emptyList(), emptyList())

    suspend fun overview(): Overview = withContext(Dispatchers.IO) {
        val m = memory ?: return@withContext Overview()
        val all = m.facts(USER, includeEnded = true)
        Overview(
            facts = all.filter { it.ended == null },
            ended = all.filter { it.ended != null },
            preferences = m.preferences(USER, includeHistory = true),
            tools = m.client.reasoning.toolStats(USER),
            verdicts = m.client.reasoning.feedbackCounts(USER),
            mostTouched = m.client.reasoning.mostTouched(USER, 5).map { "${it["name"]} (${it["times"]})" },
        )
    }

    override fun onCleared() {
        // Close the file, so nothing is left half-written.
        runBlocking(Dispatchers.IO) { memory?.close() }
    }
}
