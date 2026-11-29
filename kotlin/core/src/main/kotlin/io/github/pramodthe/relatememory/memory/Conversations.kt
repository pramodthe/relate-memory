package io.github.pramodthe.relatememory.memory

import io.github.pramodthe.relatememory.generated.ConversationsCypher as Cypher
import io.github.pramodthe.relatememory.graph.Database
import io.github.pramodthe.relatememory.providers.Embedder
import io.github.pramodthe.relatememory.providers.TokenCounter
import io.github.pramodthe.relatememory.text.splitIntoChunks
import java.time.OffsetDateTime
import java.time.ZonedDateTime
import java.util.UUID

/**
 * How search combines a message's two scores (whole message, best chunk).
 *
 * MESSAGE uses the whole message only; CHUNKS the best chunk only (finds
 * details in long messages, but more chances to match by coincidence); MAX
 * the better of the two; MIX their average; RRF reciprocal rank fusion: rank
 * the candidates by each score, then add 1/(60 + rank) from both rankings, so
 * a message must do well in both. RRF is the default: best MRR and fewest
 * regressions in the Python package's retrieval test.
 */
enum class SearchMode { MESSAGE, CHUNKS, MAX, MIX, RRF }

/**
 * The similarity floor for message search, on Relate's 0-1 scale ((1 + cosine) / 2).
 *
 * Measured with the local embedder on 20 LongMemEval questions: every message
 * holding an answer scored 0.64 or more, while the best match for a question
 * the user never talked about scored 0.49-0.68 (median 0.56). At 0.6 all
 * answers are kept and 84% of unrelated questions find nothing, instead of
 * almost none at 0.5 (cosine 0). Other embedders use the scale differently:
 * set [io.github.pramodthe.relatememory.MemoryConfig.searchMinScore] for another model.
 */
const val MIN_SCORE = 0.6

/** The usual RRF constant: dampens the difference between the top ranks. */
const val RRF_K = 60

/** One search candidate: a message id and its two similarity scores (0 to 1). */
data class Candidate(val id: String, val wholeScore: Double, val chunkScore: Double?)

/**
 * Order candidate messages by one combination of their two scores.
 *
 * @param rows The candidates; a null chunk score (no chunks) uses the whole score.
 * @param mode How to combine the scores, e.g. [SearchMode.RRF].
 * @param minScore Drop candidates whose whole and best chunk scores are both below it.
 * @return (message id, score) pairs, best first. Empty if no candidate clears [minScore].
 */
fun rankCandidates(rows: List<Candidate>, mode: SearchMode, minScore: Double): List<Pair<String, Double>> {
    data class Scored(val id: String, val whole: Double, val chunk: Double)
    val kept = rows
        .filter { maxOf(it.wholeScore, it.chunkScore ?: 0.0) >= minScore }
        .map { Scored(it.id, it.wholeScore, it.chunkScore ?: it.wholeScore) }
    val scored = if (mode == SearchMode.RRF) {
        val byWhole = kept.sortedByDescending { it.whole }.mapIndexed { n, k -> k.id to n + 1 }.toMap()
        val byChunk = kept.sortedByDescending { it.chunk }.mapIndexed { n, k -> k.id to n + 1 }.toMap()
        kept.map { it.id to 1.0 / (RRF_K + byWhole.getValue(it.id)) + 1.0 / (RRF_K + byChunk.getValue(it.id)) }
    } else {
        kept.map {
            it.id to when (mode) {
                SearchMode.MESSAGE -> it.whole
                SearchMode.CHUNKS -> it.chunk
                SearchMode.MAX -> maxOf(it.whole, it.chunk)
                else -> (it.whole + it.chunk) / 2
            }
        }
    }
    return scored.sortedByDescending { it.second }
}

/**
 * One message of a conversation.
 *
 * @property role "user" or "assistant".
 * @property position 0 for the first message, 1 for the next, ...
 */
data class Message(
    val id: String,
    val role: String,
    val content: String,
    val position: Long,
    val createdAt: OffsetDateTime? = null,
)

/**
 * A search hit, with the message before and after it.
 *
 * @property score How well it matched, in the search's mode; higher is better
 *     (compare only within one search).
 */
data class SearchResult(
    val message: Message,
    val sessionId: String,
    val score: Double,
    val before: Message? = null,
    val after: Message? = null,
)

/** One conversation in a user's list; [title] is its first message, or "(empty)". */
data class ConversationInfo(val sessionId: String, val title: String, val updatedAt: OffsetDateTime? = null)

/** A saved summary; [coversUpTo] is the position of the last message it includes. */
data class ConversationSummary(val text: String, val coversUpTo: Long, val updatedAt: OffsetDateTime? = null)

/** Return a new, unique session id for a new conversation, e.g. "3f2b8c1e-5d4a-...". */
fun newSessionId(): String = UUID.randomUUID().toString()

/** A datetime from the database as an OffsetDateTime; null stays null. */
internal fun toDateTime(value: Any?): OffsetDateTime? = when (value) {
    null -> null
    is OffsetDateTime -> value
    is ZonedDateTime -> value.toOffsetDateTime()
    is java.time.Instant -> value.atOffset(java.time.ZoneOffset.UTC)
    is String -> OffsetDateTime.parse(value)
    else -> error("not a datetime: ${value::class.simpleName}")
}

internal fun messageFromRow(row: Map<String, Any?>): Message = Message(
    id = row["id"] as String,
    role = row["role"] as String,
    content = row["content"] as String? ?: "",
    position = (row["position"] as Number).toLong(),
    createdAt = toDateTime(row["created_at"]),
)

@Suppress("UNCHECKED_CAST")
internal fun Any?.asRow(): Map<String, Any?>? = this as Map<String, Any?>?

/**
 * Short-term memory: the messages of each conversation, in order, with search.
 *
 * Every read starts at the user, so knowing a session id is not enough to
 * read someone else's conversation.
 */
class ShortTermMemory(
    private val db: Database,
    private val embedder: Embedder,
    private val tokens: TokenCounter,
    /** The search floor when a call doesn't give one ([io.github.pramodthe.relatememory.MemoryConfig.searchMinScore]). */
    private val minScore: Double = MIN_SCORE,
) {
    /**
     * Append a message to the end of a user's conversation, creating it if new.
     *
     * The text is embedded on the way in, whole and in sentence-size chunks,
     * so [search] can find it by meaning, including a detail inside a long message.
     *
     * @param userId Who owns the conversation, e.g. "default".
     * @param sessionId Which conversation, e.g. from [newSessionId].
     * @param role "user" or "assistant".
     * @param content The message text.
     * @param createdAt When it was written; null means now. Set it when
     *     importing older conversations, so dates stay right.
     * @return The saved message, with its new id, position and time.
     * @throws SecurityException If the session already belongs to another user.
     */
    suspend fun addMessage(
        userId: String,
        sessionId: String,
        role: String,
        content: String,
        createdAt: OffsetDateTime? = null,
    ): Message {
        val embedding = embedder.embed(content)
        val chunks = chunks(content)
        val rows = db.run(
            Cypher.ADD_MESSAGE,
            "user_id" to userId, "session_id" to sessionId, "role" to role, "content" to content,
            "embedding" to embedding, "chunks" to chunks, "created_at" to createdAt,
        )
        if (rows.isEmpty()) throw SecurityException("Session '$sessionId' belongs to another user.")
        return messageFromRow(rows[0])
    }

    /**
     * Delete one of a user's messages and reconnect the chain around it.
     *
     * Positions are not renumbered and never given again, so a gap is left
     * (0, 1, 3, ...). Copies of its words go too: the conversation's saved
     * summary (the next one is made again from what is left), the reasoning
     * trace of the question it asked, and the quote kept with preferences
     * learned from it. Facts and preferences learned from it stay. Limit: tool
     * results recorded with answers to other questions may still quote it.
     *
     * @return True if it was deleted; false if this user has no message with that id.
     */
    fun deleteMessage(userId: String, messageId: String): Boolean {
        val rows = db.run(Cypher.DELETE_MESSAGE, "user_id" to userId, "message_id" to messageId)
        return rows.isNotEmpty() && (rows[0]["deleted"] as Number).toLong() > 0
    }

    /**
     * Delete one of a user's conversations and all its messages.
     *
     * The entities, facts and preferences extracted from it stay (they are
     * long-term memory; preferences lose the quote of the user's words);
     * [EntityMemory.deleteUnmentioned] removes orphaned entities. Does nothing
     * if the user has no such session.
     */
    fun deleteConversation(userId: String, sessionId: String) {
        db.run(Cypher.DELETE_CONVERSATION, "user_id" to userId, "session_id" to sessionId)
    }

    /** List a user's conversations, most recently used first. Empty for a new user. */
    fun listConversations(userId: String): List<ConversationInfo> =
        db.run(Cypher.LIST_CONVERSATIONS, "user_id" to userId).map {
            ConversationInfo(
                sessionId = it["session_id"] as String,
                title = it["first_message"] as String? ?: "(empty)",
                updatedAt = toDateTime(it["updated_at"]),
            )
        }

    /** Return all messages of one conversation, oldest first. Empty if the user has no such session. */
    fun getConversation(userId: String, sessionId: String): List<Message> =
        db.run(Cypher.GET_CONVERSATION, "user_id" to userId, "session_id" to sessionId).map(::messageFromRow)

    /** Return the last [n] messages of one conversation, oldest first, e.g. n = 21. */
    fun getLast(userId: String, sessionId: String, n: Int): List<Message> =
        db.run(Cypher.GET_LAST_MESSAGES, "user_id" to userId, "session_id" to sessionId, "n" to n)
            .map(::messageFromRow)

    /**
     * Return the [n] messages just before a position in one conversation, oldest first.
     *
     * Unlike [getLast], this works for any message, also one followed by
     * messages saved after it (a long chat imported at once).
     *
     * @param position The message's position; only earlier messages come back, e.g. 40.
     * @param n How many messages, e.g. 20.
     * @return Up to n messages, oldest first. Empty if there are none before it.
     */
    fun getBefore(userId: String, sessionId: String, position: Long, n: Int): List<Message> =
        db.run(Cypher.GET_MESSAGES_BEFORE, "user_id" to userId, "session_id" to sessionId, "position" to position, "n" to n)
            .map(::messageFromRow)

    /** Return the messages from the last [minutes] minutes, oldest first. Empty if none are that recent. */
    fun getSince(userId: String, sessionId: String, minutes: Int): List<Message> =
        db.run(Cypher.GET_MESSAGES_SINCE, "user_id" to userId, "session_id" to sessionId, "minutes" to minutes)
            .map(::messageFromRow)

    /**
     * The sliding window: the newest messages that fit in a token budget.
     *
     * Older messages aren't lost: they stay in the graph, and [search] can
     * bring them back. The newest [minMessages] are always kept, even if they
     * alone go over the budget. Only the message text is counted. Reads the
     * whole conversation each time, so very long conversations get slower.
     *
     * @param maxTokens The budget, e.g. 1000 tokens.
     * @param minMessages How many of the newest messages to keep no matter what.
     * @return The messages in the window, oldest first. Empty for a new conversation.
     */
    fun getWindow(userId: String, sessionId: String, maxTokens: Int = 1000, minMessages: Int = 2): List<Message> {
        val window = mutableListOf<Message>()
        var used = 0
        for (message in getConversation(userId, sessionId).asReversed()) {
            val size = tokens.count(message.content)
            if (window.size >= minMessages && used + size > maxTokens) break
            window.add(message)
            used += size
        }
        return window.asReversed()
    }

    /** Return the conversation's saved summary, or null if it was never summarized. */
    fun getSummary(userId: String, sessionId: String): ConversationSummary? {
        val row = db.run(Cypher.GET_SUMMARY, "user_id" to userId, "session_id" to sessionId).firstOrNull()
            ?: return null
        return ConversationSummary(
            text = row["text"] as String,
            coversUpTo = (row["covers_up_to"] as Number).toLong(),
            updatedAt = toDateTime(row["updated_at"]),
        )
    }

    /** Save a conversation's summary, replacing the previous one; [coversUpTo] is e.g. 21. */
    fun saveSummary(userId: String, sessionId: String, text: String, coversUpTo: Long) {
        db.run(
            Cypher.SAVE_SUMMARY,
            "user_id" to userId, "session_id" to sessionId, "text" to text, "covers_up_to" to coversUpTo,
        )
    }

    private suspend fun chunks(content: String): List<Map<String, Any?>> {
        val texts = splitIntoChunks(content).ifEmpty { listOf(content) }
        return texts.zip(embedder.embedMany(texts)).mapIndexed { i, (text, vector) ->
            mapOf("text" to text, "embedding" to vector, "position" to i)
        }
    }

    /**
     * Give chunks to messages saved before messages had them.
     *
     * Search looks up chunks, so a message without any can't be found. Safe
     * to run every time: it only touches messages without chunks.
     *
     * @param batch How many messages to embed per round trip, e.g. 200.
     * @return How many messages got chunks (0 once all have them).
     */
    suspend fun addMissingChunks(batch: Int = 200): Int {
        var done = 0
        while (true) {
            val rows = db.run(Cypher.GET_MESSAGES_WITHOUT_CHUNKS, "limit" to batch)
            if (rows.isEmpty()) return done
            val items = rows.map { mapOf("id" to it["id"], "chunks" to chunks(it["content"] as String? ?: "")) }
            db.run(Cypher.ADD_CHUNKS, "items" to items)
            done += rows.size
        }
    }

    /** Pairs (a, b) among these messages where a -[:NEXT_MESSAGE]-> b. */
    fun linkedPairs(messageIds: List<String>): Set<Pair<String, String>> =
        db.run(Cypher.GET_LINKED_PAIRS, "ids" to messageIds)
            .map { it["before_id"] as String to it["after_id"] as String }
            .toSet()

    /**
     * Find messages by meaning, each with the message before and after it.
     *
     * Two vector indexes (whole messages and their sentence-size chunks)
     * propose candidates; each gets two scores, which [mode] combines. Then
     * one hop each way along the chain, so a hit like "Yes, that one" arrives
     * with its question. Only this user's messages are searched (one
     * session's if [sessionId] is given); cost grows with this user's number
     * of messages.
     *
     * @param query What to look for, e.g. "sister hotel".
     * @param sessionId Search only this conversation; null searches all of this user's.
     * @param limit The most hits to return, e.g. 5.
     * @param minScore The similarity floor, 0 to 1 ((1 + cosine) / 2), e.g. 0.6;
     *     null uses this memory's (MemoryConfig.searchMinScore). 0.5 is cosine 0,
     *     so it keeps almost everything.
     * @param excludeSessionId Leave out this conversation, e.g. the current one
     *     when looking in the others; null leaves nothing out.
     * @return The hits, best first. Empty if nothing clears [minScore].
     */
    suspend fun search(
        userId: String,
        query: String,
        sessionId: String? = null,
        limit: Int = 5,
        minScore: Double? = null,
        mode: SearchMode = SearchMode.RRF,
        excludeSessionId: String? = null,
    ): List<SearchResult> {
        val embedding = embedder.embedQuery(query)
        val candidates = db.run(
            Cypher.SEARCH_CANDIDATES,
            // Extra candidates: several chunks can belong to one message.
            "candidates" to limit * 12,
            "query_embedding" to embedding,
            "user_id" to userId,
            "session_id" to sessionId,
            "exclude_session_id" to excludeSessionId,
        ).map {
            Candidate(
                it["id"] as String,
                (it["whole_score"] as Number).toDouble(),
                (it["chunk_score"] as Number?)?.toDouble(),
            )
        }
        val scored = rankCandidates(candidates, mode, minScore ?: this.minScore).take(limit)
        if (scored.isEmpty()) return emptyList()
        val rows = db.run(Cypher.GET_HITS_WITH_NEIGHBOURS, "ids" to scored.map { it.first })
        // Each row gets its own message's score (a message deleted in between has no row).
        val scoreOf = scored.toMap()
        return rows.map { row ->
            val hit = messageFromRow(row["hit"].asRow()!!)
            SearchResult(
                message = hit,
                sessionId = row["session_id"] as String,
                score = scoreOf.getValue(hit.id),
                before = row["before"].asRow()?.let(::messageFromRow),
                after = row["after"].asRow()?.let(::messageFromRow),
            )
        }
    }
}
