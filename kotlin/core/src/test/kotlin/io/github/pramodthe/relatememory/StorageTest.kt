package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.graph.Database
import io.github.pramodthe.relatememory.graph.DatabaseClosedException
import io.github.pramodthe.relatememory.ingestion.parseExtraction
import io.github.pramodthe.relatememory.ingestion.supportedBy
import io.github.pramodthe.relatememory.ontology.loadDefaultOntology
import java.io.File
import java.nio.file.Files
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** The database layer: paths, closing, threads, and the quote check (as tests/test_storage.py). */
class StorageTest {
    @Test
    fun paths() {
        assertEquals(":memory:", MemoryConfig(":memory:").resolvedPath)
        assertEquals(File(System.getProperty("user.dir"), "m.rl").absoluteFile.normalize().path, MemoryConfig("m.rl").resolvedPath)
        assertEquals(File(System.getProperty("user.home"), "m.rl").path, MemoryConfig("~/m.rl").resolvedPath)
    }

    @Test
    fun closeTwiceAndUseAfterClose() {
        val db = Database(":memory:")
        db.close()
        db.close() // no error
        assertFailsWith<DatabaseClosedException> { db.run("RETURN 1 AS x") }
    }

    @Test
    fun usableFromAnyThread() {
        val db = Database(":memory:")
        val results = java.util.Collections.synchronizedList(mutableListOf<Long>())
        (0 until 8).map { i -> thread { results += db.run("RETURN \$i AS i", "i" to i)[0]["i"] as Long } }.forEach { it.join() }
        assertEquals((0L until 8L).toList(), results.sorted())
        db.close()
    }

    @Test
    fun exitWithoutCloseIsClean() {
        // A program that forgets close() must not crash while the JVM shuts down,
        // and must leave the file usable (unlocked, with its data).
        val dir = Files.createTempDirectory("relate-exit").toFile()
        try {
            val path = File(dir, "x.rl").path
            val java = File(System.getProperty("java.home"), "bin/java").path
            val process = ProcessBuilder(
                java, "--enable-native-access=ALL-UNNAMED", "-cp", System.getProperty("java.class.path"),
                "io.github.pramodthe.relatememory.ExitWithoutCloseKt", path,
            ).redirectErrorStream(true).start()
            val output = process.inputStream.bufferedReader().readText()
            assertTrue(process.waitFor(60, TimeUnit.SECONDS))
            assertEquals(0, process.exitValue(), output)
            assertFalse("panicked" in output || "Exception" in output, output)
            Database(path).use { db -> assertEquals(1L, db.run("MATCH (x:X) RETURN count(x) AS c")[0]["c"]) }
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun quoteCheck() {
        val message = "Honestly, I HATE apples! My sister Anna’s favourite hotel is the Granvia."
        val cases = listOf(
            "I hate apples" to true, "i hate   apples" to true, "my sister Anna" to true,
            "Anna's favourite hotel" to true, "I love apples" to false, "hate apple" to false, "" to false, null to false,
        )
        for ((quote, ok) in cases) assertEquals(ok, supportedBy(quote, message), "quote: $quote")
    }

    @Test
    fun aFactMayUseAKnownEntityButNotAnUnknownOne() {
        val reply = json(mapOf(
            "entities" to listOf(mapOf("name" to "Japan", "type" to "LOCATION")),
            "relations" to listOf(
                mapOf("source" to "Tokyo", "type" to "LOCATED_IN", "target" to "Japan", "evidence" to "it's in Japan"),
                mapOf("source" to "Narnia", "type" to "LOCATED_IN", "target" to "Japan", "evidence" to "it's in Japan"),
            ),
        )).toString()
        val text = "Correction: Tokyo is not in the USA, it's in Japan."
        val found = parseExtraction(reply, loadDefaultOntology(), text = text, known = mapOf("tokyo" to "LOCATION"))
        assertEquals(listOf("Tokyo LOCATED_IN Japan"), found.relations.map { it.toString() }) // Narnia is unknown
        assertEquals(setOf("Japan", "Tokyo"), found.entities.map { it.name }.toSet()) // Tokyo linked to the message
    }
}
