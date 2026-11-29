package io.github.pramodthe.relatememory.memory

import io.github.pramodthe.relatememory.generated.ReasoningCypher as Cypher
import io.github.pramodthe.relatememory.generated.ReasoningNotes
import io.github.pramodthe.relatememory.graph.Database
import io.github.pramodthe.relatememory.providers.Embedder
import io.github.pramodthe.relatememory.pyJsonDumps
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import java.time.OffsetDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale

// Tool results can be long; a trace keeps the start, enough to see what came back.
internal const val MAX_RESULT_CHARS = 2000

/**
 * One tool call, as the agent made it.
 *
 * @property name e.g. "find_entities".
 * @property arguments e.g. {"query": "museum"}.
 * @property result What the tool sent back to the LLM.
 * @property status "success" or "error".
 * @property touched Entity names the call used.
 * @property found False if it ran fine but found nothing.
 * @property useful True if it led to the answer (new names the answer used).
 * @property usedFacts Ids of the facts it returned or relied on.
 */
data class ToolCallRecord(
    val name: String,
    val arguments: JsonObject,
    val result: String,
    val status: String = "success",
    val durationMs: Long = 0,
    val touched: List<String> = emptyList(),
    val found: Boolean = false,
    val useful: Boolean = false,
    val usedFacts: List<String> = emptyList(),
)

/** One round of the tool loop: the tools the LLM asked for together; [stepNumber] is 1, 2, ... */
data class StepRecord(val stepNumber: Int, val calls: MutableList<ToolCallRecord> = mutableListOf())

/**
 * A saved trace, as read back.
 *
 * @property task The user's question.
 * @property outcome The reply, or the error.
 * @property score Similarity, when found by a similarity search.
 * @property completedAt When the trace was saved.
 * @property feedback The user's verdict: "up" (right), "down" (wrong) or null.
 * @property askedAt When the question was asked (its message's time); differs from
 *     [completedAt] for imported or replayed conversations.
 */
data class Trace(
    val id: String,
    val sessionId: String,
    val task: String,
    val outcome: String,
    val success: Boolean,
    val stepCount: Long,
    val completedAt: OffsetDateTime? = null,
    val score: Double? = null,
    val feedback: String? = null,
    val askedAt: OffsetDateTime? = null,
)

/** Running counts for one of a user's tools. */
data class ToolStats(
    val name: String,
    val totalCalls: Long,
    val successfulCalls: Long,
    val failedCalls: Long,
    val emptyCalls: Long,
    val avgDurationMs: Double,
    val lastUsedAt: OffsetDateTime? = null,
) {
    /** The share of calls that ran without an error, 0 to 1. */
    val successRate: Double get() = if (totalCalls > 0) successfulCalls.toDouble() / totalCalls else 0.0

    /** The share of calls that found something, 0 to 1. */
    val foundRate: Double get() = if (totalCalls > 0) (successfulCalls - emptyCalls).toDouble() / totalCalls else 0.0
}

/** An earlier question like a new one, with the tool calls that found its answer (never empty). */
data class PastTask(val trace: Trace, val usefulCalls: List<ToolCallRecord>)

/**
 * What is known about an answer the agent gave: the user's verdict, and whether it is still current.
 *
 * @property feedback "up" (the user said it was right), "down" (wrong) or null.
 * @property endedFacts Facts the answer relied on (its tool calls used them) that have since
 *     changed or been corrected. Empty if none.
 */
data class AnswerStatus(val feedback: String? = null, val endedFacts: List<Relation> = emptyList())

/** One answer's trace and the user's verdict on it: "up", "down" or null. */
data class AnswerFeedback(val traceId: String, val feedback: String? = null)

private fun Any?.long(): Long = (this as Number?)?.toLong() ?: 0

private fun toTrace(row: Map<String, Any?>) = Trace(
    id = row["id"] as String,
    sessionId = row["session_id"] as String,
    task = row["task"] as String,
    outcome = row["outcome"] as String? ?: "",
    success = row["success"] == true,
    stepCount = row["step_count"].long(),
    completedAt = toDateTime(row["completed_at"]),
    askedAt = toDateTime(row["asked_at"]),
    score = (row["score"] as Number?)?.toDouble(),
    feedback = row["feedback"] as String?,
)

internal fun parseArguments(text: String?): JsonObject =
    runCatching { Json.parseToJsonElement(text ?: "{}") as? JsonObject }.getOrNull() ?: JsonObject(emptyMap())

/**
 * Reasoning memory: how the agent answered each question (tool rounds, calls,
 * the entities they touched, the facts they used, and the user's verdict).
 */
class ReasoningMemory(private val db: Database, private val embedder: Embedder) {
    /**
     * Save how one question was answered, in a single write.
     *
     * @param task The user's question, e.g. "Which hotel did my sister recommend?".
     * @param outcome The reply, or the error message if the turn failed.
     * @param success True if the turn finished without an error.
     * @param steps The rounds of the tool loop, in order; empty if no tools were used.
     * @param startedAt When the turn began.
     * @param messageId The saved question message, to link INITIATED_BY; null to skip.
     * @return The new trace's id.
     */
    suspend fun recordTrace(
        userId: String,
        sessionId: String,
        task: String,
        outcome: String,
        success: Boolean,
        steps: List<StepRecord>,
        startedAt: OffsetDateTime,
        messageId: String? = null,
    ): String {
        val embedding = embedder.embedQuery(task)
        val stepMaps = steps.map { step ->
            mapOf(
                "step_number" to step.stepNumber,
                "action" to "called " + step.calls.joinToString(", ") { it.name },
                "touched" to step.calls.flatMap { it.touched }.toSortedSet().toList(),
                "used_facts" to step.calls.flatMap { it.usedFacts }.toSortedSet().toList(),
                "calls" to step.calls.map {
                    mapOf(
                        "name" to it.name, "arguments" to pyJsonDumps(it.arguments),
                        "result" to it.result.take(MAX_RESULT_CHARS), "status" to it.status,
                        "found" to it.found, "useful" to it.useful, "duration_ms" to it.durationMs,
                    )
                },
            )
        }
        val rows = db.run(
            Cypher.RECORD_TRACE,
            "user_id" to userId, "session_id" to sessionId, "task" to task, "outcome" to outcome,
            "success" to success, "task_embedding" to embedding, "started_at" to startedAt,
            "message_id" to messageId, "steps" to stepMaps,
        )
        return rows[0]["id"] as String
    }

    /** Delete the traces of one conversation, with their steps and tool calls; tool counts are kept. */
    fun deleteSessionTraces(userId: String, sessionId: String) {
        db.run(Cypher.DELETE_SESSION_TRACES, "user_id" to userId, "session_id" to sessionId)
    }

    /** Return a user's most recent traces, newest first, without their steps. Empty if none. */
    fun recentTraces(userId: String, limit: Int = 10): List<Trace> =
        db.run(Cypher.RECENT_TRACES, "user_id" to userId, "limit" to limit).map(::toTrace)

    /**
     * Return the steps of one trace: "why did the agent say that?".
     *
     * @return One map per step, in order: step_number, calls (tool_name,
     *     arguments as JSON text, result, status, duration_ms) and touched.
     *     Empty for a trace with no tool use, or another user's trace.
     */
    fun traceSteps(userId: String, traceId: String): List<Map<String, Any?>> =
        db.run(Cypher.TRACE_STEPS, "user_id" to userId, "trace_id" to traceId)

    /**
     * Find a user's past traces whose question means something similar.
     *
     * @param minScore The similarity floor, 0 to 1 ((1 + cosine) / 2).
     * @return Most similar first, each with its score. Empty if none clears [minScore].
     */
    suspend fun similarTraces(
        userId: String,
        task: String,
        limit: Int = 3,
        minScore: Double = 0.8,
        successOnly: Boolean = true,
    ): List<Trace> {
        val embedding = embedder.embedQuery(task)
        return db.run(
            Cypher.SIMILAR_TRACES,
            "candidates" to limit * 10, "task_embedding" to embedding, "user_id" to userId,
            "min_score" to minScore, "success_only" to successOnly, "limit" to limit,
        ).map(::toTrace)
    }

    /**
     * Find earlier questions like this one, each with the calls that found its answer.
     *
     * Only turns that succeeded, and of each only the calls marked useful.
     * Left out: turns with no useful call, turns whose answer is out of date
     * (a fact they used ended later), turns the user marked wrong. Turns
     * marked right come first.
     *
     * @param task The new question, e.g. "What hotel did Anna suggest?".
     * @param excludeSessionId Leave out this conversation's traces, e.g. the one being answered.
     * @param limit The most past tasks to return, e.g. 2.
     * @return Confirmed ones first, then the most similar. Empty if none clears [minScore].
     */
    @Suppress("UNCHECKED_CAST")
    /**
     * Return what is known about the answers among some messages (e.g. search hits).
     *
     * An answer is an assistant message right after a question the agent answered (with a
     * recorded trace). For each: the user's verdict, and the facts it relied on that have since
     * ended, so whoever shows the message can leave out a disliked answer or mark an out-of-date
     * one. Only this user's answers are looked at; the answer is taken to be the message right
     * after the question.
     *
     * @param messageIds e.g. the ids of the messages a search returned.
     * @return The status of each message that is an answer, keyed by its id. Messages that are not
     *     answers are not in the map.
     */
    fun answerStatus(userId: String, messageIds: List<String>): Map<String, AnswerStatus> {
        if (messageIds.isEmpty()) return emptyMap()
        val found = linkedMapOf<String, AnswerStatus>()
        for (row in db.run(Cypher.ANSWER_VERDICTS, "user_id" to userId, "message_ids" to messageIds)) {
            found[row["message_id"] as String] = AnswerStatus(feedback = row["feedback"] as String?)
        }
        for (row in db.run(Cypher.ANSWER_ENDED_FACTS, "user_id" to userId, "message_ids" to messageIds)) {
            val id = row["message_id"] as String
            val status = found[id] ?: AnswerStatus()
            found[id] = status.copy(endedFacts = status.endedFacts + toRelation(row))
        }
        return found
    }

    suspend fun pastTasks(
        userId: String,
        task: String,
        excludeSessionId: String? = null,
        limit: Int = 2,
        minScore: Double = 0.8,
    ): List<PastTask> {
        val embedding = embedder.embedQuery(task)
        val rows = db.run(
            Cypher.PAST_TASKS,
            "candidates" to limit * 10, "task_embedding" to embedding, "user_id" to userId,
            "min_score" to minScore, "exclude_session_id" to excludeSessionId, "limit" to limit,
        )
        return rows.map { r ->
            PastTask(
                trace = toTrace(r),
                usefulCalls = (r["useful_calls"] as List<Map<String, Any?>>).map { c ->
                    ToolCallRecord(
                        name = c["tool_name"] as String, arguments = parseArguments(c["arguments"] as String?),
                        result = c["result"] as String? ?: "", found = true, useful = true,
                    )
                },
            )
        }
    }

    /**
     * Record the user's verdict on one answer: right, wrong, or no verdict.
     *
     * An answer marked wrong is never shown again as a past task; one marked
     * right is preferred. Facts and preferences are not changed.
     *
     * @param feedback "up" (right), "down" (wrong), or null to clear it.
     * @return True if the trace was found and marked; false if not (another user's, or deleted).
     * @throws IllegalArgumentException If [feedback] is not "up", "down" or null.
     */
    fun setFeedback(userId: String, traceId: String, feedback: String?): Boolean {
        require(feedback in setOf("up", "down", null)) { "feedback must be \"up\", \"down\" or null, not '$feedback'" }
        val rows = db.run(Cypher.SET_FEEDBACK, "user_id" to userId, "trace_id" to traceId, "feedback" to feedback)
        return rows.isNotEmpty() && rows[0]["marked"].long() > 0
    }

    /** Each answered question's trace and verdict in one conversation, keyed by the question's message id. */
    fun sessionFeedback(userId: String, sessionId: String): Map<String, AnswerFeedback> =
        db.run(Cypher.SESSION_FEEDBACK, "user_id" to userId, "session_id" to sessionId).associate {
            it["message_id"] as String to AnswerFeedback(it["trace_id"] as String, it["feedback"] as String?)
        }

    /**
     * Return the stored facts one answer's tool calls relied on.
     *
     * @return (fact, still current) pairs, e.g. ("Tokyo LOCATED_IN USA", false),
     *     alphabetically. Empty if its tools used no stored fact.
     */
    fun factsUsed(userId: String, traceId: String): List<Pair<String, Boolean>> =
        db.run(Cypher.FACTS_USED, "user_id" to userId, "trace_id" to traceId)
            .map { it["fact"] as String to (it["current"] == true) }

    /** Return how many of a user's answers they marked (right, wrong), e.g. (12, 1). */
    fun feedbackCounts(userId: String): Pair<Long, Long> {
        val row = db.run(Cypher.FEEDBACK_COUNTS, "user_id" to userId)[0]
        return row["up"].long() to row["down"].long()
    }

    /**
     * Return how each question in one conversation was answered, read from the graph.
     *
     * @return The rounds of tool calls, keyed by the question's message id.
     *     Questions answered without tools are not in the map.
     */
    @Suppress("UNCHECKED_CAST")
    fun sessionSteps(userId: String, sessionId: String): Map<String, List<StepRecord>> {
        val steps = linkedMapOf<String, MutableList<StepRecord>>()
        for (r in db.run(Cypher.SESSION_STEPS, "user_id" to userId, "session_id" to sessionId)) {
            val calls = (r["calls"] as List<Map<String, Any?>>).map { c ->
                ToolCallRecord(
                    name = c["tool_name"] as String, arguments = parseArguments(c["arguments"] as String?),
                    result = c["result"] as String? ?: "", status = c["status"] as String? ?: "success",
                    durationMs = c["duration_ms"].long(), found = c["found"] == true, useful = c["useful"] == true,
                )
            }
            steps.getOrPut(r["message_id"] as String) { mutableListOf() }
                .add(StepRecord(r["step_number"].long().toInt(), calls.toMutableList()))
        }
        return steps
    }

    /** Return how a user's tools have been used, most used first. */
    fun toolStats(userId: String): List<ToolStats> =
        db.run(Cypher.TOOL_STATS, "user_id" to userId).map {
            val total = it["total_calls"].long()
            ToolStats(
                name = it["name"] as String, totalCalls = total, successfulCalls = it["successful_calls"].long(),
                failedCalls = it["failed_calls"].long(), emptyCalls = it["empty_calls"].long(),
                avgDurationMs = if (total > 0) it["total_duration_ms"].long().toDouble() / total else 0.0,
                lastUsedAt = toDateTime(it["last_used_at"]),
            )
        }

    /** Return the entities a user's answers relied on most: maps with name, type and times. */
    fun mostTouched(userId: String, limit: Int = 10): List<Map<String, Any?>> =
        db.run(Cypher.MOST_TOUCHED, "user_id" to userId, "limit" to limit)
}

// How much of an old answer and of each tool result the prompt shows.
private const val PAST_ANSWER_CHARS = 200
private const val PAST_RESULT_CHARS = 120
private val DAY = DateTimeFormatter.ofPattern("yyyy-MM-dd")

/** Write a tool call as it would look in code, e.g. 'find_entities(query="hotel")'. */
fun formatCall(call: ToolCallRecord): String =
    call.name + call.arguments.entries.joinToString(", ", "(", ")") { (k, v) -> "$k=${pyJsonDumps(v)}" }

/**
 * Return the `<similar_past_tasks>` section of the prompt, or "" if there are none.
 *
 * @param past From [ReasoningMemory.pastTasks], most similar first.
 */
fun pastTasksBlock(past: List<PastTask>): String {
    if (past.isEmpty()) return ""
    val lines = mutableListOf<String>()
    for (p in past) {
        val t = p.trace
        val `when` = (t.askedAt ?: t.completedAt)?.let { it.format(DAY) + ", " } ?: ""
        val confirmed = if (t.feedback == "up") ", the user confirmed this answer" else ""
        lines += "- \"${t.task.trim()}\" (${`when`}similarity ${String.format(Locale.ROOT, "%.2f", t.score ?: 0.0)}$confirmed)"
        for (c in p.usefulCalls) lines += "  found by: ${formatCall(c)} -> ${shorten(c.result, PAST_RESULT_CHARS)}"
        lines += "  answered: ${shorten(t.outcome, PAST_ANSWER_CHARS)}"
    }
    return (listOf("<similar_past_tasks>", ReasoningNotes.PAST_TASKS_NOTE) + lines + "</similar_past_tasks>")
        .joinToString("\n")
}

private val SPACES = Regex("""\s+""")

/** Put text on one line and cut it to [limit] characters, marking a cut with "...". */
internal fun shorten(text: String, limit: Int): String {
    val flat = text.trim().split(SPACES).filter { it.isNotEmpty() }.joinToString(" ")
    return if (flat.length <= limit) flat else flat.take(limit - 3) + "..."
}
