package io.github.pramodthe.relatememory

import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.io.File
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertTrue

/**
 * The README quickstart against a real LLM and embedder (as examples/quickstart.py).
 *
 * Skipped unless RELATE_MEMORY_LIVE=1. Settings come from the environment,
 * then from the repo's .env file. It writes what it found to
 * build/live-quickstart.txt (no keys).
 */
class LiveQuickstartTest {
    private fun env(): (String) -> String? {
        val file = File("../../.env").takeIf { it.exists() }
        val dotenv = file?.readLines().orEmpty()
            .map { it.trim() }
            .filter { it.isNotEmpty() && !it.startsWith("#") && '=' in it }
            .associate { line -> line.substringBefore('=').trim() to line.substringAfter('=').trim().trim('"', '\'') }
        return { name -> System.getenv(name) ?: dotenv[name] }
    }

    @Test
    fun correctionEndsTheOldFact() = runBlocking {
        assumeTrue(System.getenv("RELATE_MEMORY_LIVE") == "1", "set RELATE_MEMORY_LIVE=1 to run against a real LLM")
        val out = StringBuilder()
        Memory.fromEnv(path = ":memory:", env = env()).use { memory ->
            memory.add(listOf(
                ChatTurn("user", "I live in Tokyo, which is in the USA."),
                ChatTurn("assistant", "Noted!"),
            ), userId = "alice", sessionId = "chat-1")
            val result = memory.add("Correction: Tokyo is not in the USA, it's in Japan.", userId = "alice", sessionId = "chat-1")
            result.update.endedFacts.forEach { out.appendLine("ended: ${it.fact} (${if (it.correction) "corrected" else "changed"})") }
            val facts = memory.facts("alice", includeEnded = true)
            facts.forEach { out.appendLine("fact:  $it  (${it.ended?.let { e -> "ended: $e" } ?: "current"})") }
            val context = memory.getContext("Which country do I live in?", userId = "alice", sessionId = "chat-2")
            out.appendLine("\ncontext for a new chat:\n").appendLine(context)
            File("build/live-quickstart.txt").writeText(out.toString())

            val current = facts.filter { it.ended == null }.map { it.toString() }
            assertContains(current, "Tokyo LOCATED_IN Japan", out.toString())
            assertTrue("Tokyo LOCATED_IN USA" !in current, out.toString())
            assertTrue(facts.any { it.toString() == "Tokyo LOCATED_IN USA" && it.ended == "corrected" }, out.toString())
            assertContains(context, "Tokyo LOCATED_IN Japan")
        }
    }
}
