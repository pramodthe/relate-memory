package io.github.pramodthe.relatememory

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/**
 * A source's save stopped part way (the process killed between its steps) must not leave a source that is never
 * learned: the fingerprint of its text is written last, so the same text saved again counts as new and is saved whole.
 */
class SourceSaveTest {
    // Long enough for several parts at the default 1,200 characters a part.
    private val text = (1..60).joinToString(" ") { "Sentence $it of the trip note: we walked along the river to the old market." }

    private suspend fun memory() = Memory.open(":memory:", llm = ScriptedLLM(), embedder = HashEmbedder(), dispatcher = Dispatchers.Default)

    @Test fun aWholeSaveWritesItsFingerprintAndMarksEveryPartWaiting(): Unit = runBlocking {
        memory().use { m ->
            val r = m.addSource("note-1", text, "alice", kind = "note", extract = false)
            assertTrue(r.parts.size >= 2)
            val s = m.sources("alice").single()
            assertNotNull(s.contentHash)
            assertEquals(s.parts, s.pending)
            assertTrue(m.addSource("note-1", text, "alice", kind = "note", extract = false).parts.isEmpty(), "the same text again saves nothing")
            Unit
        }
    }

    /** Fails on a later part's text, as a process killed between two parts would stop the save there. */
    private class StopsAt(private val marker: String) : HashEmbedder() {
        override suspend fun embedMany(texts: List<String>): List<List<Double>> {
            if (texts.any { marker in it }) throw IllegalStateException("stopped mid-save")
            return super.embedMany(texts)
        }
    }

    @Test fun aSaveStoppedPartWayIsSavedWholeNextTime(): Unit = runBlocking {
        val path = kotlin.io.path.createTempDirectory("source-save").resolve("memory.rl").toString()
        // The first part is saved, then the save stops at a later part.
        Memory.open(path, llm = ScriptedLLM(), embedder = StopsAt("Sentence 40 "), dispatcher = Dispatchers.Default).use { m ->
            assertFailsWith<IllegalStateException> { m.addSource("note-1", text, "alice", kind = "note", extract = false) }
        }
        Memory.open(path, llm = ScriptedLLM(), embedder = HashEmbedder(), dispatcher = Dispatchers.Default).use { m ->
            val again = m.addSource("note-1", text, "alice", kind = "note", extract = false)
            assertTrue(again.parts.size >= 2, "saved whole again, not taken for unchanged")
            val s = m.sources("alice").single()
            assertEquals(again.parts.size, s.parts, "only the new parts remain")
            assertEquals(s.parts, s.pending, "every part waits to be learned")
            assertNotNull(s.contentHash)
        }
        Unit
    }
}
