package io.github.pramodthe.relatememory.demo

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.github.pramodthe.relatememory.ChatTurn
import io.github.pramodthe.relatememory.MemoryConfig
import io.github.pramodthe.relatememory.Memory
import io.github.pramodthe.relatememory.agent.ToolCall
import io.github.pramodthe.relatememory.agent.Agent
import io.github.pramodthe.relatememory.agent.Turn
import io.github.pramodthe.relatememory.ingestion.MemoryUpdate
import io.github.pramodthe.relatememory.ingestion.MemoryWriter
import io.github.pramodthe.relatememory.memory.ConversationInfo
import io.github.pramodthe.relatememory.memory.DuplicatePair
import io.github.pramodthe.relatememory.memory.Message
import io.github.pramodthe.relatememory.memory.Preference
import io.github.pramodthe.relatememory.memory.Relation
import io.github.pramodthe.relatememory.memory.StepRecord
import io.github.pramodthe.relatememory.memory.ToolCallRecord
import io.github.pramodthe.relatememory.memory.ToolStats
import io.github.pramodthe.relatememory.memory.Trace
import io.github.pramodthe.relatememory.memory.newSessionId
import io.github.pramodthe.relatememory.providers.ChatModel
import io.github.pramodthe.relatememory.providers.Embedder
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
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
    /** The latest answers' reasoning traces, newest first. */
    val traces: List<Trace> = emptyList(),
    /** "Maybe the same" pairs waiting for the user's answer. */
    val duplicates: List<DuplicatePair> = emptyList(),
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
    /** For an answer: the question it answers. */
    val question: String? = null,
    /** For an answer given since the app started: its full trace, prompt included. */
    val trace: TurnTrace? = null,
    /** For an evaluation question's answer: whether it was right, and what was wrong. */
    val check: QuestionResult? = null,
) {
    /** The trace to inspect: the full one if known, else what the graph keeps (no prompt). */
    fun inspect(): TurnTrace = trace?.copy(update = update ?: trace.update) ?: TurnTrace(
        question = question.orEmpty(), reply = message.content, steps = steps, traceId = traceId, update = update,
    )
}

data class UiState(
    val ready: Boolean = false,
    val busy: Boolean = false,
    val error: String? = null,
    val sessionId: String = "",
    val items: List<ChatItem> = emptyList(),
    val chats: List<ConversationInfo> = emptyList(),
    val model: String = BuildConfig.LLM_MODEL,
    /** The embedding model memory searches with, e.g. "EmbeddingGemma on this phone". */
    val embedder: String = "",
    /** True when the embeddings run on the phone (EmbeddingGemma), false for the cloud model. */
    val onDevice: Boolean = false,
    /** True once the EmbeddingGemma model is on the phone. */
    val onDeviceReady: Boolean = false,
    /** The model download's progress, 0..1; null when not downloading. */
    val download: Float? = null,
    /** Average time of one on-device embedding, in ms (null before the first). */
    val embedMs: Double? = null,
    /** Where the on-device model runs: "GPU" or "CPU" (null before it loads). */
    val embedWhere: String? = null,
    /** Grows after every change to memory, so the Graph and Memory tabs know to reload. */
    val version: Int = 0,
    /** Whose memory is shown: [USER], or an evaluation scenario's user ("eval_correction"). */
    val userId: String = USER,
    /** True when the chat agent is built with Google ADK for Kotlin, false for relate-memory's own agent. */
    val adk: Boolean = false,
    val eval: EvalState = EvalState(),
)

/** The demo's own user; each user's memory is separate (each evaluation scenario has its own). */
const val USER = "default"

/** Holds the memory file and the agent, and runs every turn off the main thread. */
class ChatViewModel(app: Application) : AndroidViewModel(app) {
    private val prefs = app.getSharedPreferences("chat", Application.MODE_PRIVATE)
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state

    private var memory: Memory? = null
    private var llm: ChatModel? = null
    // Per user: the agent answers (memory read-only); the writer learns from the
    // turn afterwards, so the answer shows as soon as it is ready.
    private val agents = mutableMapOf<String, Agent>()
    private val writers = mutableMapOf<String, MemoryWriter>()
    private var resultsFile = File(app.filesDir, "eval_results.json")
    private var evalJob: Job? = null
    private var gemma: GemmaEmbedder? = null
    private var adkAgent: AdkAgent? = null

    init {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                llm = AppModels.llm()
                // On the phone if its model is there (and not switched off), else the cloud.
                openMemory(onDevice = EmbeddingModel.isReady(app) && prefs.getBoolean("on_device", true))
            } catch (error: Exception) {
                _state.update { it.copy(error = "Could not open memory: ${error.message}") }
            }
        }
    }

    /**
     * Open the memory for one embedder. Each has its own memory file (a file
     * stays tied to the model that made its vectors), its own search floor and
     * its own evaluation results.
     */
    private suspend fun openMemory(onDevice: Boolean) {
        val app = getApplication<Application>()
        evalJob?.cancel()
        memory?.close()
        memory = null
        gemma?.close()
        synchronized(agents) { agents.clear() }
        synchronized(writers) { writers.clear() }
        adkAgent = null
        val embedder = if (onDevice) GemmaEmbedder(app).also { gemma = it } else AppModels.embedder()
        val suffix = if (onDevice) "-gemma" else ""
        val adk = prefs.getBoolean("adk", false)
        resultsFile = resultsFileFor(onDevice, adk)
        val config = MemoryConfig(File(app.filesDir, "memory$suffix.rl").path,
            searchMinScore = if (onDevice) AppModels.GEMMA_MIN_SCORE else AppModels.CLOUD_MIN_SCORE)
        memory = openWithRetry(config, embedder)
        _state.update {
            it.copy(
                embedder = if (onDevice) "EmbeddingGemma on this phone" else "${BuildConfig.EMBEDDING_MODEL.substringAfterLast('/')} (cloud)",
                onDevice = onDevice, onDeviceReady = EmbeddingModel.isReady(app), error = null, adk = adk,
                eval = EvalState(loadScenarios(app), loadResults(resultsFile)),
            )
        }
        val session = prefs.getString("session$suffix", null) ?: newSessionId().also(::rememberSession)
        load(USER, session)
    }

    // Right after the app is updated or restarted, the old process may still
    // hold the file for a moment (Relate then fails with "internal error"), so
    // try a few times before giving up.
    private suspend fun openWithRetry(config: MemoryConfig, embedder: Embedder): Memory {
        repeat(4) {
            try {
                return Memory.open(llm = llm, embedder = embedder, config = config)
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                delay(1_000)
            }
        }
        return Memory.open(llm = llm, embedder = embedder, config = config)
    }

    /** Download EmbeddingGemma (184 MB) onto the phone, then search with it. */
    fun downloadOnDeviceModel() {
        if (_state.value.download != null) return
        val app = getApplication<Application>()
        _state.update { it.copy(download = 0f, error = null) }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                EmbeddingModel.download(app) { p -> _state.update { it.copy(download = p) } }
                _state.update { it.copy(download = null) }
                useOnDevice(true)
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                _state.update { it.copy(download = null, error = "The download failed: ${error.message}") }
            }
        }
    }

    /** Search with EmbeddingGemma on the phone ([on]) or the cloud model; each has its own memory. */
    fun useOnDevice(on: Boolean) {
        if (_state.value.eval.running != null) return
        prefs.edit().putBoolean("on_device", on).apply()
        viewModelScope.launch(Dispatchers.IO) {
            try {
                openMemory(onDevice = on && EmbeddingModel.isReady(getApplication()))
            } catch (error: Exception) {
                _state.update { it.copy(error = "Could not open memory: ${error.message}") }
            }
        }
    }

    // Each embedder and each agent has its own evaluation results.
    private fun resultsFileFor(onDevice: Boolean, adk: Boolean) =
        File(getApplication<Application>().filesDir, "eval_results${if (onDevice) "-gemma" else ""}${if (adk) "-adk" else ""}.json")

    /** Answer with an agent built with Google ADK for Kotlin ([on]) or relate-memory's own agent; memory is the same. */
    fun useAdk(on: Boolean) {
        val s = _state.value
        if (s.eval.running != null || s.busy || s.adk == on) return
        prefs.edit().putBoolean("adk", on).apply()
        resultsFile = resultsFileFor(s.onDevice, on)
        _state.update { it.copy(adk = on, eval = it.eval.copy(results = loadResults(resultsFile))) }
    }

    private fun adk(): AdkAgent = synchronized(agents) { adkAgent ?: AdkAgent(memory!!).also { adkAgent = it } }

    // The last chat, per memory file (on-device and cloud memories have their own chats).
    private fun rememberSession(id: String) =
        prefs.edit().putString(if (_state.value.onDevice) "session-gemma" else "session", id).apply()

    private fun agentFor(userId: String): Agent =
        synchronized(agents) { agents.getOrPut(userId) { Agent(memory!!.client, llm!!, userId, writeMemory = false) } }

    private fun writerFor(userId: String): MemoryWriter =
        synchronized(writers) { writers.getOrPut(userId) { MemoryWriter(memory!!.client, llm!!, userId) } }

    private val user: String get() = _state.value.userId

    // Rebuild the chat from the graph (like the Streamlit app after a reload):
    // messages, and for each answer its tool rounds, verdict and evaluation mark.
    private suspend fun load(userId: String, sessionId: String) {
        val m = memory ?: return
        val messages = m.conversation(userId, sessionId)
        val steps = m.client.reasoning.sessionSteps(userId, sessionId)
        val verdicts = m.client.reasoning.sessionFeedback(userId, sessionId)
        val eval = _state.value.eval
        var question: Message? = null
        val items = messages.map { message ->
            if (message.role == "user") {
                question = message
                ChatItem(message)
            } else {
                val q = question
                ChatItem(message, steps[q?.id].orEmpty(), verdicts[q?.id]?.traceId, verdicts[q?.id]?.feedback, question = q?.content,
                    check = eval.resultFor(sessionId, q?.content))
            }
        }
        _state.update {
            it.copy(ready = true, userId = userId, sessionId = sessionId, items = items,
                chats = m.client.shortTerm.listConversations(userId), version = it.version + 1)
        }
    }

    /** Answer one message (shown as soon as it is ready), then learn from the turn in the background. */
    fun send(text: String) {
        val s = _state.value
        if (text.isBlank() || s.busy || s.eval.running != null || memory == null) return
        viewModelScope.launch(Dispatchers.IO) { turn(s.userId, s.sessionId, text, learn = true) }
    }

    /**
     * One turn, as on screen: the question shows at once, then the answer and how
     * it was made, then (with [learn]) what memory learned from it.
     *
     * @param onAnswer Called with the answer before the chat is redrawn (the
     *     evaluation marks it right or wrong there).
     * @return The turn; null if the LLM failed (the error is shown).
     */
    private suspend fun turn(
        userId: String, session: String, text: String, learn: Boolean, onAnswer: (Turn, Double) -> Unit = { _, _ -> },
    ): Turn? {
        val pending = Message("pending", "user", text, -1)
        _state.update { it.copy(busy = true, error = null, items = it.items + ChatItem(pending)) }
        val started = System.nanoTime()
        val turn = try {
            if (_state.value.adk) {
                // ADK saves the turn and learns from it before it is done: show the answer at once.
                adk().handleTurn(userId, session, text, learn) { reply ->
                    _state.update { it.copy(items = it.items + ChatItem(Message("pending-reply", "assistant", reply, -1), learning = learn)) }
                }
            } else {
                agentFor(userId).handleTurn(session, text)
            }
        } catch (error: CancellationException) {
            _state.update { it.copy(busy = false) }
            throw error
        } catch (error: Exception) {
            load(userId, session)
            _state.update { it.copy(busy = false, error = "The LLM failed: ${error.message}") }
            return null
        }
        val seconds = (System.nanoTime() - started) / 1e9
        onAnswer(turn, seconds)
        load(userId, session)
        var question: Message? = null
        var answer: Message? = null
        _state.update { s ->
            val items = s.items.toMutableList()
            val last = items.indexOfLast { it.message.role == "assistant" }
            if (last >= 0 && s.sessionId == session) {
                answer = items[last].message
                question = items.getOrNull(last - 1)?.message?.takeIf { it.role == "user" }
                items[last] = items[last].copy(
                    steps = turn.steps, traceId = turn.traceId, seconds = seconds, learning = learn,
                    trace = traceOf(text, turn, seconds),
                )
            }
            s.copy(items = items, busy = false)
        }
        if (!learn) return turn
        // Learn facts and preferences from both messages (two LLM calls), then show what was learned.
        // (The ADK agent's learning callback has done it already.)
        val update = if (_state.value.adk) turn.memoryUpdate else try {
            writerFor(userId).write(session, listOfNotNull(question, answer))
        } catch (error: CancellationException) {
            throw error
        } catch (error: Exception) {
            MemoryUpdate(errors = listOf(error.message ?: "learning failed"))
        }
        _state.update { s ->
            s.copy(
                items = s.items.map { if (it.message.id == answer?.id) it.copy(update = update, learning = false) else it },
                version = s.version + 1,
            )
        }
        return turn
    }

    // --- the evaluation -------------------------------------------------------

    /**
     * Run the evaluation scenarios ([only] one, or all) as real chats.
     *
     * Each scenario starts from an empty memory of its own user. Its setup
     * messages are answered and learned from, as when you type them; its
     * questions are asked with memory read-only and their answers checked;
     * then the graph checks run on what was stored. The app follows along, so
     * the Chat, Graph and Memory tabs show the scenario as it is built.
     */
    fun runEvaluation(only: String? = null) {
        if (memory == null || _state.value.eval.running != null || _state.value.busy) return
        val scenarios = _state.value.eval.scenarios.filter { only == null || it.name == only }
        evalJob = viewModelScope.launch(Dispatchers.IO) {
            try {
                for (s in scenarios) runScenario(s)
            } finally {
                _state.update { it.copy(busy = false, eval = it.eval.copy(running = null)) }
            }
        }
    }

    /** Stop the evaluation after the current step (the scenario being run is marked stopped). */
    fun stopEvaluation() {
        val name = _state.value.eval.running ?: return
        evalJob?.cancel()
        setResult(name) { it.copy(status = "stopped") }
    }

    private fun setResult(name: String, change: (ScenarioResult) -> ScenarioResult) {
        _state.update { s ->
            val results = s.eval.results + (name to change(s.eval.results[name] ?: ScenarioResult()))
            s.copy(eval = s.eval.copy(results = results))
        }
    }

    private suspend fun runScenario(s: Scenario) {
        val m = memory ?: return
        val started = System.nanoTime()
        _state.update { it.copy(eval = it.eval.copy(running = s.name)) }
        setResult(s.name) { ScenarioResult(status = "learning the conversation…") }
        m.forget(s.userId) // a fresh start: this scenario's memory only

        // 1. Setup: the story, answered and learned from, as in the app; then
        //    the user's 👍/👎 on an answer, as if tapped. An earlier answer is
        //    saved as it was (both messages and its trace), not asked again.
        for (step in s.setup) {
            val session = s.sessionId(step.session)
            load(s.userId, session)
            val traceId = step.earlier?.let { saveEarlierAnswer(m, s.userId, session, step.text, it) }
                ?: turn(s.userId, session, step.text, learn = true)?.traceId
            if (step.feedback != null && traceId != null) m.setFeedback(s.userId, traceId, step.feedback)
            if (step.earlier != null || step.feedback != null) load(s.userId, session)
        }

        // 2. Questions: memory is read, not written; each answer is checked.
        setResult(s.name) { it.copy(status = "asking…") }
        s.questions.forEachIndexed { i, q ->
            val session = s.questionSession(i)
            load(s.userId, session)
            val turn = turn(s.userId, session, q.text, learn = false) { turn, seconds ->
                // With ADK, PreloadMemoryTool puts the facts in the prompt, so answers rarely need
                // tools: no tool path to reuse as a past task, so that check doesn't apply.
                val checked = if (_state.value.adk) q.copy(expectPastTask = false) else q
                val result = QuestionResult(
                    q.text, session, turn.reply, problemsIn(checked, turn), turn.traceId, seconds,
                    toolCalls = turn.toolCalls.size, trace = traceOf(q.text, turn, seconds),
                )
                setResult(s.name) { it.copy(questions = it.questions + result) }
            }
            if (turn == null) {
                val error = _state.value.error ?: "the LLM failed"
                setResult(s.name) { it.copy(questions = it.questions + QuestionResult(q.text, session, "", listOf(error))) }
            }
        }

        // 3. Graph checks: what was stored (skipped when they need value facts, which are off).
        val checks = s.checks.map { c ->
            val passed = if (s.checksNeedValueFacts) null
            else m.client.db.run(c.cypher, "user_id" to s.userId).firstOrNull()?.get("ok") == true
            CheckResult(c.description, passed)
        }
        val minutes = (System.nanoTime() - started) / 6e10
        setResult(s.name) {
            it.copy(status = "${it.questions.count { q -> q.passed }}/${it.questions.size} answers right", checks = checks, minutes = minutes)
        }
        saveResults(resultsFile, _state.value.eval.results)
        _state.update { it.copy(version = it.version + 1) }
    }

    // An answer the agent gave earlier, saved as it was: both messages (not
    // learned from) and its trace, with the one tool call that led to it.
    private suspend fun saveEarlierAnswer(m: Memory, userId: String, session: String, text: String, earlier: EarlierAnswer): String {
        val saved = m.add(listOf(ChatTurn("user", text), ChatTurn("assistant", earlier.reply)), userId, session, extract = false)
        val used = earlier.usedFact?.let { (source, target) ->
            m.client.db.run(FIND_FACT, "user_id" to userId, "source" to source, "target" to target).map { it["id"] as String }
        }.orEmpty()
        val call = ToolCall(earlier.tool, earlier.arguments.toString(), earlier.result, touched = earlier.touched, found = true, usedFacts = used)
        return m.recordTurn(userId, session, saved.messages[0], earlier.reply, listOf(call))
    }

    /** Show one scenario's memory: its first chat, its graph and its Memory tab. */
    fun openScenario(name: String) {
        val s = _state.value.eval.scenarios.firstOrNull { it.name == name } ?: return
        val first = s.setup.firstOrNull()?.session ?: "q0"
        viewModelScope.launch(Dispatchers.IO) { load(s.userId, s.sessionId(first)) }
    }

    /** Back to the app's own user and its last chat. */
    fun openMyMemory() {
        val key = if (_state.value.onDevice) "session-gemma" else "session"
        val session = prefs.getString(key, null) ?: newSessionId().also(::rememberSession)
        viewModelScope.launch(Dispatchers.IO) { load(USER, session) }
    }

    /** Answer a "maybe the same" pair: [same] merges the two, otherwise they stay apart for good. */
    fun settleDuplicate(pair: DuplicatePair, same: Boolean) {
        val m = memory ?: return
        viewModelScope.launch(Dispatchers.IO) {
            m.settleDuplicate(user, pair, same)
            _state.update { it.copy(version = it.version + 1) } // the Memory and Graph tabs reload
        }
    }

    /** Mark an answer right ("up") or wrong ("down"); pressing the same one again clears it. */
    fun feedback(item: ChatItem, verdict: String) {
        val m = memory ?: return
        val traceId = item.traceId ?: return
        val next = if (item.feedback == verdict) null else verdict
        viewModelScope.launch(Dispatchers.IO) {
            m.setFeedback(user, traceId, next)
            val used = if (next == "down") m.client.reasoning.factsUsed(user, traceId) else null
            _state.update { s ->
                s.copy(items = s.items.map { if (it.traceId == traceId) it.copy(feedback = next, factsUsed = used) else it },
                    version = s.version + 1)
            }
        }
    }

    fun newChat() {
        if (_state.value.eval.running == null) switchTo(newSessionId())
    }

    fun openChat(sessionId: String) = switchTo(sessionId)

    private fun switchTo(sessionId: String) {
        val userId = user
        if (userId == USER) rememberSession(sessionId)
        viewModelScope.launch(Dispatchers.IO) { load(userId, sessionId) }
    }

    /** Delete this chat's messages and traces (facts stay), then start a new one. */
    fun deleteChat() {
        val m = memory ?: return
        if (_state.value.eval.running != null) return
        val session = _state.value.sessionId
        viewModelScope.launch(Dispatchers.IO) {
            m.deleteSession(user, session)
            switchTo(newSessionId())
        }
    }

    /** Delete everything memory knows about the user. */
    fun forgetEverything() {
        val m = memory ?: return
        if (_state.value.eval.running != null) return
        viewModelScope.launch(Dispatchers.IO) {
            m.forget(user)
            switchTo(newSessionId())
        }
    }

    /** The memory graph viewer's page for the memory shown (yours or an evaluation scenario's), in the app's theme. */
    suspend fun graphHtml(dark: Boolean): String {
        val m = memory ?: return ""
        val title = scenarioOf(user)?.let { "eval · $it" } ?: "Your memory"
        return m.graphHtml(user, title = title, theme = if (dark) "dark" else "light", embedded = true)
    }

    suspend fun overview(): Overview = withContext(Dispatchers.IO) {
        val m = memory ?: return@withContext Overview()
        val all = m.facts(user, includeEnded = true)
        Overview(
            facts = all.filter { it.ended == null },
            ended = all.filter { it.ended != null },
            preferences = m.preferences(user, includeHistory = true),
            tools = m.client.reasoning.toolStats(user),
            verdicts = m.client.reasoning.feedbackCounts(user),
            mostTouched = m.client.reasoning.mostTouched(user, 5).map { "${it["name"]} (${it["times"]})" },
            traces = m.client.reasoning.recentTraces(user, 10),
            duplicates = m.duplicates(user),
        ).also { _state.update { s -> s.copy(embedMs = gemma?.averageMs, embedWhere = gemma?.accelerator) } }
    }

    /** One stored trace as the Inspect view shows it: its steps as the graph keeps them (no prompt). */
    @Suppress("UNCHECKED_CAST")
    suspend fun traceDetails(trace: Trace): TurnTrace = withContext(Dispatchers.IO) {
        val m = memory ?: return@withContext TurnTrace(trace.task, trace.outcome, emptyList())
        val steps = m.client.reasoning.traceSteps(user, trace.id).map { row ->
            val touched = (row["touched"] as List<Any?>?).orEmpty().map { it.toString() }
            StepRecord(
                (row["step_number"] as Number).toInt(),
                (row["calls"] as List<Map<String, Any?>>).map { c ->
                    ToolCallRecord(
                        name = c["tool_name"].toString(),
                        arguments = runCatching { Json.parseToJsonElement(c["arguments"]?.toString() ?: "{}") as JsonObject }
                            .getOrElse { JsonObject(emptyMap()) },
                        result = c["result"]?.toString().orEmpty(),
                        status = c["status"]?.toString() ?: "success",
                        durationMs = (c["duration_ms"] as Number?)?.toLong() ?: 0,
                        touched = touched,
                    )
                }.toMutableList(),
            )
        }
        TurnTrace(trace.task, trace.outcome, steps, traceId = trace.id, marksKnown = false)
    }

    override fun onCleared() {
        // Close the file, so nothing is left half-written.
        runBlocking(Dispatchers.IO) { memory?.close() }
        gemma?.close()
    }
}
