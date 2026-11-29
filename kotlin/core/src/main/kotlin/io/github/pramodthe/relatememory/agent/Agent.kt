package io.github.pramodthe.relatememory.agent

import io.github.pramodthe.relatememory.generated.AgentPrompts
import io.github.pramodthe.relatememory.ingestion.ConversationSummarizer
import io.github.pramodthe.relatememory.ontology.Ontology
import io.github.pramodthe.relatememory.text.hasWord
import io.github.pramodthe.relatememory.ingestion.MemoryUpdate
import io.github.pramodthe.relatememory.ingestion.MemoryWriter
import io.github.pramodthe.relatememory.ingestion.pyFormat
import io.github.pramodthe.relatememory.memory.MemoryClient
import io.github.pramodthe.relatememory.memory.Message
import io.github.pramodthe.relatememory.memory.StepRecord
import io.github.pramodthe.relatememory.memory.ToolCallRecord
import io.github.pramodthe.relatememory.providers.ChatMessage
import io.github.pramodthe.relatememory.providers.ChatModel
import io.github.pramodthe.relatememory.providers.ToolCallRequest
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.time.OffsetDateTime
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlin.coroutines.cancellation.CancellationException

/**
 * One answered turn.
 *
 * @property messagesSent The whole exchange with the LLM, tool calls included.
 * @property memoryUpdate What long-term memory stored from the turn.
 * @property traceId The reasoning trace recorded for it; null if not recorded.
 */
data class Turn(
    val reply: String,
    val messagesSent: List<ChatMessage>,
    val toolCalls: List<ToolCall> = emptyList(),
    val memoryUpdate: MemoryUpdate = MemoryUpdate(),
    val traceId: String? = null,
) {
    /** The tool calls grouped into rounds, as reasoning memory stores them. */
    val steps: List<StepRecord> get() = stepsOf(toolCalls)
}

/**
 * Mark the calls that led to the answer, setting [ToolCall.useful] on each.
 *
 * A call counts as useful if it brought in an entity whose name appears in
 * the answer but not in the question: new information the answer used. A
 * cheap rule, no LLM call. Its limits: a call that only confirms a fact, or
 * one without entities (preference history), never counts as useful.
 *
 * @param question The user's message, e.g. "Which hotel did my sister suggest?".
 * @param answer The reply, e.g. "Hotel Granvia Kyoto, Anna's recommendation."
 */
fun markUseful(calls: List<ToolCall>, question: String, answer: String) {
    val q = question.lowercase()
    val a = answer.lowercase()
    fun said(name: String, text: String) = hasWord(text, name) // whole words; also "C++" and "C#"
    for (call in calls) {
        val names = call.touched.map { it.lowercase() }.toSet() - "user"
        call.useful = call.found && names.any { said(it, a) && !said(it, q) }
    }
}

/**
 * Group tool calls into rounds (StepRecords), in order.
 *
 * @return One StepRecord per round of the tool loop. Empty if no tools were used.
 */
fun stepsOf(calls: List<ToolCall>): List<StepRecord> {
    val steps = linkedMapOf<Int, StepRecord>()
    for (call in calls) {
        val arguments = runCatching {
            kotlinx.serialization.json.Json.parseToJsonElement(call.arguments.ifEmpty { "{}" }) as JsonObject
        }.getOrElse { JsonObject(mapOf("raw" to JsonPrimitive(call.arguments))) }
        steps.getOrPut(call.step) { StepRecord(call.step) }.calls += ToolCallRecord(
            name = call.name, arguments = arguments, result = call.result, status = call.status,
            durationMs = call.durationMs, touched = call.touched, found = call.found, useful = call.useful,
            usedFacts = call.usedFacts,
        )
    }
    return steps.values.toList()
}

/**
 * Record how one turn was answered (reasoning memory), from your own agent loop.
 *
 * The ready-made [Agent] does this itself. In your own loop, run tools with
 * [MemoryTools.call], collect the ToolCalls, and call this after the reply:
 * similar questions later are then shown the calls that worked.
 *
 * @param question The saved question (from addMessage).
 * @param reply The answer that was given, or the error if the turn failed.
 * @param calls The turn's tool calls; empty if none.
 * @param startedAt When the turn began.
 * @param success False if the turn failed (no answer was given).
 * @return The new trace's id.
 */
suspend fun recordTurn(
    memory: MemoryClient,
    userId: String,
    sessionId: String,
    question: Message,
    reply: String,
    calls: List<ToolCall>,
    startedAt: OffsetDateTime,
    success: Boolean = true,
): String {
    if (success) markUseful(calls, question.content, reply)
    return memory.reasoning.recordTrace(userId, sessionId, question.content, reply, success, stepsOf(calls), startedAt, question.id)
}

private val TODAY = DateTimeFormatter.ofPattern("EEEE yyyy-MM-dd HH:mm", Locale.ENGLISH)

/**
 * A ready-made chat agent with memory: one call to [handleTurn] per user message.
 *
 * Each turn: pick what the LLM should know from memory, save the question,
 * let the LLM answer (calling memory tools if it wants to look further),
 * save the reply, record how it answered, and update long-term memory.
 *
 * @param useTools Give the LLM the memory tools; false for a model without tool calling.
 * @param maxToolRounds The most tool rounds before it must answer, e.g. 3.
 * @param writeMemory Learn facts and preferences from each turn (one LLM call per message).
 * @param recordReasoning Record how each turn was answered (graph writes only).
 * @param usePastTasks Show similar past tasks in the prompt.
 */
class Agent(
    val memory: MemoryClient,
    private val llm: ChatModel,
    val userId: String = "default",
    private val windowTokens: Int = 1000,
    private val useTools: Boolean = true,
    private val maxToolRounds: Int = 3,
    writeMemory: Boolean = true,
    private val recordReasoning: Boolean = true,
    private val usePastTasks: Boolean = true,
    summarizer: ConversationSummarizer? = null,
    ontology: Ontology? = null,
) {
    // [ontology] (null = the built-in one) decides which facts the writer may store.
    val writer: MemoryWriter? = if (writeMemory) MemoryWriter(memory, llm, userId, ontology = ontology) else null
    private val summarizer = summarizer ?: ConversationSummarizer(memory, llm)

    /**
     * Answer one user message, using and updating memory.
     *
     * @param sessionId Which conversation, e.g. from newSessionId().
     * @param userText What the user wrote.
     * @param now When the message is written; null means the real now. Set it
     *     to replay a conversation from the past: the agent is told that date as "today".
     * @return The reply, what was sent to the LLM, the tool calls, the trace id
     *     and what long-term memory stored.
     * @throws io.github.pramodthe.relatememory.providers.LLMException If the chat
     *     LLM can't be reached. The question stays saved, and the failed attempt
     *     is recorded with success = false.
     */
    suspend fun handleTurn(sessionId: String, userText: String, now: OffsetDateTime? = null): Turn {
        val startedAt = OffsetDateTime.now(ZoneOffset.UTC)
        val today = now ?: startedAt

        // 1. What the LLM should know, picked BEFORE saving the new message.
        val context = memory.getContext(userId, sessionId, userText, windowTokens, usePastTasks, today)
        // 2. Save the question.
        val userMessage = memory.shortTerm.addMessage(userId, sessionId, "user", userText, createdAt = now)
        // 3. The LLM answers, calling memory tools if it wants to look further.
        val messages = mutableListOf(
            ChatMessage("system", systemPrompt(today, context)),
            ChatMessage("user", userText),
        )
        val tools = MemoryTools(memory, sessionId, userId, skipIds = setOf(userMessage.id), summarizer = summarizer)
        val calls = mutableListOf<ToolCall>()
        val reply = try {
            answer(messages, tools, calls)
        } catch (error: CancellationException) {
            throw error
        } catch (error: Exception) {
            if (recordReasoning) {
                recordTurn(memory, userId, sessionId, userMessage, "Error: ${error.message}", calls, startedAt, success = false)
            }
            throw error
        }
        // 4. Save the answer, so the next turn remembers it too.
        val replyMessage = memory.shortTerm.addMessage(userId, sessionId, "assistant", reply, createdAt = now)
        // 5. Record how it answered, marking the calls that led to the answer.
        val traceId = if (recordReasoning) {
            recordTurn(memory, userId, sessionId, userMessage, reply, calls, startedAt)
        } else {
            markUseful(calls, userText, reply)
            null
        }
        // 6. Update long-term memory from both messages.
        val update = writer?.write(sessionId, listOf(userMessage, replyMessage)) ?: MemoryUpdate()
        return Turn(reply, messages, calls, update, traceId)
    }

    /** The system prompt for one turn, exactly as the Python package writes it. */
    fun systemPrompt(today: OffsetDateTime, context: String): String = systemPrompt(today, context, useTools)

    // The tool loop: ask the LLM; if it asks for tools, run them, add the
    // results, ask again; stop after maxToolRounds so a confused model can't
    // loop forever. Each round is one step.
    private suspend fun answer(messages: MutableList<ChatMessage>, tools: MemoryTools, calls: MutableList<ToolCall>): String {
        for (step in 1..(if (useTools) maxToolRounds else 0)) {
            val response = llm.complete(messages, tools = TOOL_SPECS)
            if (response.toolCalls.isEmpty()) {
                messages += ChatMessage("assistant", response.content.orEmpty())
                return response.content.orEmpty()
            }
            messages += ChatMessage("assistant", response.content.orEmpty(), toolCalls = response.toolCalls)
            for (c: ToolCallRequest in response.toolCalls) {
                calls += tools.call(c.name, c.arguments, step = step)
                messages += ChatMessage("tool", calls.last().result, toolCallId = c.id)
            }
        }
        // Out of rounds (or tools off): answer with what it has, no more tools.
        if (calls.isNotEmpty()) messages += ChatMessage("system", AgentPrompts.OUT_OF_ROUNDS_NOTE)
        val reply = llm.chat(messages).trim().ifEmpty { AgentPrompts.NO_ANSWER }
        messages += ChatMessage("assistant", reply)
        return reply
    }
}

/**
 * Return guidance for an agent built with another framework: how to read memory and use its tools.
 *
 * Today's date (memory shows the date of each message, so the model can judge
 * what is current), how to treat what memory shows (preferences, similar past
 * tasks, who said a fact, facts that changed or were corrected, out-of-date
 * messages), and when memory's tools are worth calling. The same guidance as
 * this library's own agent, without its memory block. Has no curly braces, so
 * it is safe in instruction templates (such as Google ADK's).
 *
 * @param now The date to give as today, e.g. OffsetDateTime.now() (the default).
 * @return The guidance, to add to the agent's instruction.
 */
fun memoryGuidance(now: OffsetDateTime = OffsetDateTime.now()): String {
    val guide = "How to use this memory:" +
        AgentPrompts.SYSTEM_PROMPT.substringAfter("How to use this memory:").substringBefore("{tools_guide}")
    return "Today is ${now.format(TODAY)}. Messages from memory show the date they were written.\n\n${guide.trim()}\n${AgentPrompts.TOOLS_GUIDE}"
}

/** The agent's system prompt: today's date, the memory block, and the tools guide if it has tools. */
internal fun systemPrompt(today: OffsetDateTime, context: String, useTools: Boolean): String =
    pyFormat(AgentPrompts.SYSTEM_PROMPT, mapOf(
        "today" to today.format(TODAY),
        "context" to context,
        "tools_guide" to if (useTools) AgentPrompts.TOOLS_GUIDE else "",
    ))
