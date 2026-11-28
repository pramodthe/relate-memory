package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.agent.ToolCall
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Each text is embedded once, however often memory needs its vector. */
class EmbedderCacheTest {
    /** Counts every text it is asked to embed. */
    class CountingEmbedder : HashEmbedder() {
        val asked = mutableListOf<String>()
        override suspend fun embedMany(texts: List<String>) = super.embedMany(texts).also { synchronized(asked) { asked += texts } }
    }

    @Test
    fun aTurnEmbedsEachTextOnce() = runBlocking {
        val embedder = CountingEmbedder()
        Memory.open(":memory:", llm = scriptedLLM(), embedder = embedder, dispatcher = Dispatchers.Default).use { memory ->
            embedder.asked.clear() // the startup check
            val question = "Which hotel did my sister recommend?"
            memory.getContext(question, userId = "alice", sessionId = "s1") // past tasks + search
            val saved = memory.add(question, userId = "alice", sessionId = "s1", extract = false) // message + its chunk
            memory.recordTurn("alice", "s1", saved.messages[0], "I don't know yet.", emptyList<ToolCall>()) // trace
            assertEquals(listOf(question), embedder.asked, "the question should be embedded once")
            val results = memory.search(question, userId = "alice")
            assertTrue(results.messages.isNotEmpty()) // the cached vectors still find it
            assertEquals(listOf(question), embedder.asked)
        }
    }
}
