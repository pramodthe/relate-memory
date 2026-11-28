package io.github.pramodthe.relatememory.ingestion

import io.github.pramodthe.relatememory.generated.SummaryPrompts
import io.github.pramodthe.relatememory.memory.MemoryClient
import io.github.pramodthe.relatememory.memory.Message
import io.github.pramodthe.relatememory.providers.ChatMessage
import io.github.pramodthe.relatememory.providers.ChatModel

// Already-summarized messages repeated before the new ones, so meaning isn't
// split where the summary meets them.
private const val OVERLAP_MESSAGES = 2
// Room kept in each update call for the summary so far and the overlap.
private const val UPDATE_RESERVE_TOKENS = 3_000

/**
 * Makes and saves whole-conversation summaries.
 *
 * @property maxInputTokens The most conversation text sent in one call, e.g.
 *     60000; keep it well below the chat model's context window. An on-device
 *     model with a small window needs a much smaller value (and then updates
 *     the summary part by part).
 */
class ConversationSummarizer(
    val memory: MemoryClient,
    private val llm: ChatModel,
    val maxInputTokens: Int = 60_000,
) {
    /**
     * Return a summary of the whole conversation, making a new one if needed.
     *
     * If the saved summary covers every message, it is returned with no LLM
     * call. Otherwise, if the conversation fits in one call, it is summarized
     * again from all the original messages; if not, the saved summary is
     * updated with the newer messages, in several calls if needed. The new
     * summary is saved.
     *
     * @param excludeIds Messages to leave out, e.g. the question being answered right now.
     * @return The summary text, or a short note if there is nothing to summarize yet.
     * @throws IllegalArgumentException If a single message is too long for one call.
     * @throws io.github.pramodthe.relatememory.providers.LLMException If an LLM call fails.
     */
    suspend fun summarize(userId: String, sessionId: String, excludeIds: Set<String> = emptySet()): String {
        val messages = memory.shortTerm.getConversation(userId, sessionId).filter { it.id !in excludeIds }
        if (messages.isEmpty()) return SummaryPrompts.NOTHING_YET

        val saved = memory.shortTerm.getSummary(userId, sessionId)
        if (saved != null && saved.coversUpTo >= messages.last().position) return saved.text

        val summary = if (tokens(messages) <= maxInputTokens) {
            summarizeAll(messages)
        } else {
            update(saved?.text.orEmpty(), messages, saved?.coversUpTo ?: -1)
        }
        memory.shortTerm.saveSummary(userId, sessionId, summary, coversUpTo = messages.last().position)
        return summary
    }

    private suspend fun summarizeAll(messages: List<Message>): String =
        llm.chat(listOf(ChatMessage("system", SummaryPrompts.SUMMARY_PROMPT), ChatMessage("user", transcript(messages)))).trim()

    private suspend fun update(start: String, messages: List<Message>, coversUpTo: Long): String {
        var summary = start
        val covered = messages.filter { it.position <= coversUpTo }.toMutableList()
        for (part in parts(messages.filter { it.position > coversUpTo })) {
            val overlap = covered.takeLast(OVERLAP_MESSAGES)
            val content = "Summary so far:\n${summary.ifEmpty { "(none yet)" }}\n\n" +
                "Last messages already in the summary (context only):\n${transcript(overlap).ifEmpty { "(none)" }}\n\n" +
                "New messages:\n${transcript(part)}"
            summary = llm.chat(listOf(ChatMessage("system", SummaryPrompts.UPDATE_PROMPT), ChatMessage("user", content))).trim()
            covered += part
        }
        return summary
    }

    // Split messages into parts that fit one update call, only between turns
    // (a user message and the replies after it), so a question stays with its
    // answer. A turn too long for one part is split between its messages.
    private fun parts(messages: List<Message>): List<List<Message>> {
        val budget = maxInputTokens - UPDATE_RESERVE_TOKENS
        val turns = mutableListOf<MutableList<Message>>()
        for (m in messages) {
            if (m.role == "user" || turns.isEmpty()) turns += mutableListOf<Message>()
            turns.last() += m
        }
        val parts = mutableListOf(mutableListOf<Message>())
        for (turn in turns) {
            if (parts.last().isNotEmpty() && tokens(parts.last() + turn) > budget) parts += mutableListOf<Message>()
            if (tokens(turn) <= budget) {
                parts.last() += turn
                continue
            }
            for (m in turn) {
                require(tokens(listOf(m)) <= budget) { "message #${m.position} is too long to summarize in one call" }
                if (parts.last().isNotEmpty() && tokens(parts.last() + m) > budget) parts += mutableListOf<Message>()
                parts.last() += m
            }
        }
        return parts
    }

    private fun tokens(messages: List<Message>) = memory.tokens.count(transcript(messages))
}

/** Write messages as "role: text" lines, oldest first. */
internal fun transcript(messages: List<Message>) = messages.joinToString("\n") { "${it.role}: ${it.content}" }
