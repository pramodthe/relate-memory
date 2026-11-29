package io.github.pramodthe.relatememory.memory

import io.github.pramodthe.relatememory.MemoryConfig
import io.github.pramodthe.relatememory.generated.UsersCypher
import io.github.pramodthe.relatememory.graph.Database
import io.github.pramodthe.relatememory.graph.checkEmbedder
import io.github.pramodthe.relatememory.graph.setupSchema
import io.github.pramodthe.relatememory.providers.ApproxTokenCounter
import io.github.pramodthe.relatememory.providers.CachingEmbedder
import io.github.pramodthe.relatememory.providers.Embedder
import io.github.pramodthe.relatememory.providers.TokenCounter
import java.time.OffsetDateTime

/** What outlives a conversation: about the user and their world, shared by all sessions. */
class LongTermMemory internal constructor(db: Database, embedder: Embedder) {
    val entities = EntityMemory(db)
    val resolver = EntityResolver(db)
    val preferences = PreferenceMemory(db, embedder)
}

/**
 * All memory layers of one memory file: messages, facts, preferences, reasoning.
 *
 * Create it with [open]. The layers: [shortTerm] (one conversation's
 * messages, in order), [longTerm] (entities, facts, duplicates, preferences),
 * [reasoning] (how the agent answered each question).
 *
 * @property config The file and options in use.
 * @property embedder Turns text into vectors for search.
 * @property tokens Counts tokens for the recent-messages window.
 */
class MemoryClient private constructor(
    val config: MemoryConfig,
    val embedder: Embedder,
    val tokens: TokenCounter,
    val db: Database,
) : AutoCloseable {
    val shortTerm = ShortTermMemory(db, embedder, tokens, config.searchMinScore)
    val longTerm = LongTermMemory(db, embedder)
    val reasoning = ReasoningMemory(db, embedder)
    val sources = SourceMemory(db, shortTerm)

    /**
     * Build the memory block for the prompt.
     *
     * In this order: the user's current preferences (short and always
     * relevant, so sent every turn), similar past tasks (earlier questions
     * like this one with the tool calls that found their answers), then the
     * conversation (relevant older turns, then the recent ones).
     *
     * @param query The user's new message.
     * @param maxTokens The budget for the recent window, e.g. 1000.
     * @param includeReasoning Add similar past tasks; false leaves them out.
     * @param now The current time, for "3 days ago"; null means the real now.
     * @return The memory block as text; sections with nothing to show are left out.
     */
    suspend fun getContext(
        userId: String,
        sessionId: String,
        query: String,
        maxTokens: Int = 1000,
        includeReasoning: Boolean = true,
        now: OffsetDateTime? = null,
    ): String {
        val preferences = preferencesBlock(longTerm.preferences.active(userId))
        val past = if (includeReasoning) {
            pastTasksBlock(reasoning.pastTasks(userId, query, excludeSessionId = sessionId))
        } else {
            ""
        }
        val conversation = buildContext(shortTerm, userId, sessionId, query, maxTokens, longTerm.entities, now)
        return listOf(preferences, past, conversation).filter { it.isNotEmpty() }.joinToString("\n\n")
    }

    /**
     * Delete one user's whole memory: conversations, facts, preferences, traces.
     *
     * Nothing of any other user is touched. It can't be undone.
     */
    fun deleteUser(userId: String) {
        db.run(UsersCypher.DELETE_USER_TREE, "user_id" to userId)
        db.run(UsersCypher.DELETE_USER_NODES, "user_id" to userId)
    }

    override fun close() = db.close()

    companion object {
        /**
         * Open (or create) the memory file.
         *
         * The embedder's size is asked before the file is opened: if that fails
         * (no key, no network), the file was never opened, so it isn't left locked.
         *
         * @param embedder A file stays tied to the embedder it was first opened with.
         * @param tokens Null uses [ApproxTokenCounter] (about 4 characters per token).
         * @throws IllegalArgumentException If the file was made with a different embedder.
         * @throws ai.relatedb.RelateException If another program has the file open for writing.
         */
        suspend fun open(
            config: MemoryConfig = MemoryConfig(),
            embedder: Embedder,
            tokens: TokenCounter? = null,
        ): MemoryClient {
            // The same text is often embedded several times in one turn: embed it once.
            val cached = embedder as? CachingEmbedder ?: CachingEmbedder(embedder)
            val dimensions = cached.dimensions()
            val db = Database(config.resolvedPath)
            try {
                checkEmbedder(db, embedder.name, dimensions)
                setupSchema(db, dimensions)
                val client = MemoryClient(config, cached, tokens ?: ApproxTokenCounter(), db)
                // Messages saved before messages had chunks get them now (search needs them).
                client.shortTerm.addMissingChunks()
                return client
            } catch (error: Throwable) {
                db.close() // a half-built client must not keep the file locked
                throw error
            }
        }
    }
}
