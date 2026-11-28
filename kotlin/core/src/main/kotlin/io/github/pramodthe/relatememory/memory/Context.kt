package io.github.pramodthe.relatememory.memory

import io.github.pramodthe.relatememory.generated.ContextNotes
import java.time.Duration
import java.time.OffsetDateTime
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter

private val MINUTE_FORMAT = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm")

/**
 * Build the conversation part of the prompt: relevant older turns + the recent ones.
 *
 * @param memory The user's short-term memory.
 * @param query The user's new message; older turns are picked by meaning against it.
 * @param maxTokens The budget for the recent window, e.g. 1000.
 * @param entities Long-term memory, to mark messages whose facts have since
 *     ended ("[out of date: ...]"); null leaves messages unmarked.
 * @param now The current time, for "3 days ago"; null means the real now.
 * @return Up to two tagged sections, `<earlier_excerpts>` then
 *     `<recent_conversation>`, or a note that this is the start of the conversation.
 */
suspend fun buildContext(
    memory: ShortTermMemory,
    userId: String,
    sessionId: String,
    query: String,
    maxTokens: Int = 1000,
    entities: EntityMemory? = null,
    now: OffsetDateTime? = null,
): String {
    val recent = memory.getWindow(userId, sessionId, maxTokens = maxTokens)
    val recentIds = recent.map { it.id }.toSet()
    val results = memory.search(userId, query, sessionId = sessionId)

    // One lookup for every message that may be shown: which of them stated
    // facts that have ended since.
    val shown = recentIds + results.flatMap { listOfNotNull(it.before, it.message, it.after) }.map { it.id }
    val ended = entities?.endedFactsStatedIn(shown.toList()) ?: emptyMap()
    val at = now ?: OffsetDateTime.now(ZoneOffset.UTC)

    fun line(message: Message) = messageLine(message, at) + outOfDateNote(ended[message.id].orEmpty())

    val excerpts = excerptLines(memory, results, recentIds, ::line)
    if (recent.isEmpty() && excerpts.isEmpty()) return ContextNotes.EMPTY

    val sections = mutableListOf<String>()
    if (excerpts.isNotEmpty()) sections += section("earlier_excerpts", ContextNotes.EXCERPTS_NOTE, excerpts)
    if (recent.isNotEmpty()) sections += section("recent_conversation", ContextNotes.RECENT_NOTE, recent.map(::line))
    return sections.joinToString("\n\n")
}

private fun section(tag: String, note: String, lines: List<String>) =
    (listOf("<$tag>", note) + lines + "</$tag>").joinToString("\n")

/** Write a message as '[2023-03-15 14:02, 26 days ago] role: text'. */
internal fun messageLine(message: Message, now: OffsetDateTime): String {
    val `when` = message.createdAt?.let { it.format(MINUTE_FORMAT) + ", " } ?: ""
    return "[$`when`${timeAgo(message.createdAt, now)}] ${message.role}: ${message.content}"
}

/** 'just now', '5 min ago', '3 hours ago', 'yesterday', '12 days ago'. */
internal fun timeAgo(`when`: OffsetDateTime?, now: OffsetDateTime): String {
    if (`when` == null) return "unknown time"
    val seconds = Duration.between(`when`, now).toNanos() / 1e9
    val minutes = seconds / 60
    val hours = seconds / 3600
    val days = seconds / 86400
    return when {
        minutes < 1 -> "just now"
        hours < 1 -> "${minutes.toInt()} min ago"
        days < 1 -> "${hours.toInt()} hour${if (hours.toInt() > 1) "s" else ""} ago"
        days < 2 -> "yesterday"
        else -> "${days.toInt()} days ago"
    }
}

/** Merge hits and their neighbours into excerpts, oldest first, with "..." at gaps. */
private fun excerptLines(
    memory: ShortTermMemory,
    results: List<SearchResult>,
    skipIds: Set<String>,
    line: (Message) -> String,
): List<String> {
    val messages = linkedMapOf<String, Message>()
    for (result in results) {
        for (message in listOfNotNull(result.before, result.message, result.after)) messages[message.id] = message
    }
    val ordered = messages.values.filter { it.id !in skipIds }.sortedBy { it.position }
    if (ordered.isEmpty()) return emptyList()

    // Ask the graph which of these follow each other directly.
    val linked = memory.linkedPairs(ordered.map { it.id })
    val lines = mutableListOf<String>()
    var previous: Message? = null
    for (message in ordered) {
        if (previous != null && (previous.id to message.id) !in linked) lines += "..."
        lines += line(message)
        previous = message
    }
    return lines
}
