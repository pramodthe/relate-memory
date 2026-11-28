package io.github.pramodthe.relatememory

import android.os.Build
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** What only a phone can show: a memory file in the app's own storage survives closing and reopening. */
class OnDeviceTest {
    @Test
    fun memoryFileSurvivesReopen(): Unit = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val dir = File(context.filesDir, "relate-memory-test").apply { deleteRecursively(); mkdirs() }
        val path = File(dir, "memory.rl").path
        try {
            val started = System.nanoTime()
            Memory.open(path, llm = scriptedLLM(), embedder = HashEmbedder(), dispatcher = Dispatchers.IO).use { memory ->
                memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice", sessionId = "s1")
            }
            Memory.open(path, llm = scriptedLLM(), embedder = HashEmbedder(), dispatcher = Dispatchers.IO).use { memory ->
                assertEquals("My sister Anna recommended Hotel Granvia.", memory.conversation("alice", "s1").single().content)
                assertTrue(memory.facts("alice", about = "sister").any { it.toString() == "Anna RECOMMENDED Hotel Granvia" })
            }
            val ms = (System.nanoTime() - started) / 1_000_000
            Log.i("RelateMemoryTest", "${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}: " +
                "write, close, reopen, read in $ms ms; file ${File(path).length() / 1024} KB")
        } finally {
            dir.deleteRecursively()
        }
    }
}
