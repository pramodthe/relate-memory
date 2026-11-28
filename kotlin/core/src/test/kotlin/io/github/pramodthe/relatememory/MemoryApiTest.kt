package io.github.pramodthe.relatememory

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/** The public Memory API: add, search, context, facts, tools, feedback, delete (as tests/test_memory_api.py). */
class MemoryApiTest {
    @Test
    fun addStoresMessagesAndFacts() = withMemory { memory, _ ->
        val result = memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice")
        assertEquals(listOf("My sister Anna recommended Hotel Granvia."), result.messages.map { it.content })
        assertEquals(setOf("Anna SIBLING_OF user", "Anna RECOMMENDED Hotel Granvia"), result.update.relations.map { it.toString() }.toSet())
        assertEquals("user", memory.conversation("alice", result.sessionId)[0].role)
    }

    @Test
    fun addChatMessagesAndExtractOff() = withMemory { memory, llm ->
        val result = memory.add(
            listOf(ChatTurn("user", "Hello"), ChatTurn("assistant", "Hi!")),
            userId = "alice", sessionId = "s1", extract = false,
        )
        assertEquals(listOf("user", "assistant"), result.messages.map { it.role })
        assertEquals("s1", result.sessionId)
        assertTrue(llm.calls.isEmpty()) // no LLM when extract = false
    }

    @Test
    fun addRejectsABadRole() = withMemory { memory, _ ->
        assertFailsWith<IllegalArgumentException> { memory.add(listOf(ChatTurn("system", "x")), userId = "alice") }
    }

    @Test
    fun extractionRunsAtTemperatureZero() = withMemory { memory, llm ->
        memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice")
        assertTrue(llm.calls.isNotEmpty() && llm.calls.all { it.second == 0.0 })
    }

    @Test
    fun factsByAliasAndSearch() = withMemory { memory, _ ->
        memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice")
        assertContains(memory.facts("alice", about = "sister").map { it.toString() }, "Anna RECOMMENDED Hotel Granvia")
        val found = memory.search("which hotel did my sister recommend", userId = "alice")
        assertTrue(found.entities.any { it.name == "Hotel Granvia" })
        assertTrue(found.messages.isNotEmpty() && found.messages[0].message.content.startsWith("My sister Anna"))
    }

    @Test
    fun contextBringsOtherConversations() = withMemory { memory, _ ->
        memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice", sessionId = "chat-1")
        val context = memory.getContext("Which hotel did my sister recommend?", userId = "alice", sessionId = "chat-2")
        assertTrue("<known_facts>" in context && "Anna RECOMMENDED Hotel Granvia" in context, context)
        assertContains(context, "<from_other_conversations>")
        val onlyAgentView = memory.getContext("Which hotel?", userId = "alice", sessionId = "chat-2", longTerm = false)
        assertFalse("<known_facts>" in onlyAgentView)
    }

    @Test
    fun correctionEndsTheOldFactAndKeepsHistory() = withMemory { memory, _ ->
        memory.add("I live in Tokyo, which is in the USA.", userId = "alice", sessionId = "s1")
        val result = memory.add("Correction: Tokyo is not in the USA, it's in Japan.", userId = "alice", sessionId = "s1")
        assertEquals(listOf("Tokyo LOCATED_IN USA"), result.update.endedFacts.map { it.fact.toString() })
        val current = memory.facts("alice").map { it.toString() }.toSet()
        assertTrue("Tokyo LOCATED_IN Japan" in current && "Tokyo LOCATED_IN USA" !in current, current.toString())
        val ended = memory.facts("alice", includeEnded = true).filter { it.toString() == "Tokyo LOCATED_IN USA" }
        assertTrue(ended.isNotEmpty() && ended[0].ended == "corrected")
        assertNotNull(ended[0].replacedBy)
    }

    @Test
    fun factsWithoutAQuoteAreNotStored() = withMemory { memory, _ ->
        val result = memory.add("I like trains.", userId = "alice")
        assertContains(result.update.unsupported, "user VISITED Paris") // its quote is not in the message
        assertEquals(listOf("likes trains"), result.update.preferenceChanges.map { it.preference.preference })
        assertEquals(emptyList(), memory.facts("alice"))
    }

    @Test
    fun preferences() = withMemory { memory, _ ->
        memory.add("I'm allergic to peanuts.", userId = "alice")
        assertEquals(listOf("allergic to peanuts"), memory.preferences("alice").map { it.preference })
    }

    @Test
    fun usersAreSeparate() = withMemory { memory, _ ->
        memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice")
        assertEquals(emptyList(), memory.facts("bob"))
        assertEquals(emptyList(), memory.search("hotel granvia", userId = "bob").messages)
        assertEquals(emptyList(), memory.search("hotel granvia", userId = "bob").entities)
    }

    @Test
    fun toolsReadMemory() = withMemory { memory, _ ->
        memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice", sessionId = "chat-1")
        val tools = memory.tools("alice", "chat-2")
        val names = tools.specs.map { it["function"].toString() }
        assertTrue(names.any { "search_memory" in it } && names.any { "get_entity_relations" in it })
        val call = tools.run("get_entity_relations", """{"name": "sister"}""")
        assertTrue("Anna RECOMMENDED Hotel Granvia" in call.result && call.found, call.result)
    }

    @Test
    fun feedbackKeepsWrongAnswersOutOfPastTasks() = withMemory { memory, _ ->
        memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice", sessionId = "chat-1")
        val tools = memory.tools("alice", "chat-2")
        val q = memory.add("Which hotel did my sister recommend?", userId = "alice", sessionId = "chat-2", extract = false)
        val call = tools.run("get_entity_relations", """{"name": "sister"}""")
        val trace = memory.recordTurn("alice", "chat-2", q.messages[0], "Anna recommended Hotel Granvia.", listOf(call))
        val similar = "Which hotel did my sister recommend?"
        assertTrue(memory.client.reasoning.pastTasks("alice", similar, minScore = 0.5).isNotEmpty())
        assertTrue(memory.setFeedback("alice", trace, "down"))
        assertEquals(emptyList(), memory.client.reasoning.pastTasks("alice", similar, minScore = 0.5))
        assertFalse(memory.setFeedback("bob", trace, "up")) // not bob's answer
    }

    @Test
    fun deleteSessionAndForget() = withMemory { memory, _ ->
        memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice", sessionId = "s1")
        memory.add("Hello", userId = "bob", sessionId = "b1", extract = false)
        memory.deleteSession("alice", "s1")
        assertEquals(emptyList(), memory.conversation("alice", "s1"))
        assertTrue(memory.facts("alice").isNotEmpty()) // facts outlive the conversation
        memory.forget("alice")
        assertEquals(emptyList(), memory.facts("alice"))
        assertTrue(memory.conversation("bob", "b1").isNotEmpty()) // bob untouched
    }

    @Test
    fun knowledgeGraphShowsFactsAndPreferences() = withMemory { memory, _ ->
        memory.add("I live in Tokyo, which is in the USA.", userId = "alice", sessionId = "s1")
        memory.add("Correction: Tokyo is not in the USA, it's in Japan.", userId = "alice", sessionId = "s1")
        memory.add("I'm allergic to peanuts.", userId = "alice", sessionId = "s1")
        val current = memory.knowledgeGraph("alice")
        val captions = current.nodes.map { it.caption }
        assertTrue(listOf("Tokyo", "Japan", "LOCATED_IN", "allergic to peanuts").all { it in captions }, captions.toString())
        assertFalse("USA" in captions) // only current facts
        assertTrue(current.nodes.none { "embedding" in it.properties })
        val ids = current.nodes.map { it.id }.toSet()
        assertTrue(current.edges.all { it.from in ids && it.to in ids })
        val all = memory.knowledgeGraph("alice", includeEnded = true)
        assertTrue(all.nodes.any { it.caption == "LOCATED_IN" && it.ended }) // the corrected fact, greyed
        assertTrue(memory.knowledgeGraph("bob").isEmpty())
    }

    @Test
    fun aFileKeepsItsEmbedder() = runBlocking {
        val dir = Files.createTempDirectory("relate-memory-test").toFile()
        val path = dir.resolve("m.rl").path
        try {
            Memory.open(path, llm = ScriptedLLM(), embedder = HashEmbedder(), dispatcher = Dispatchers.Default).use {
                it.add("Hello", userId = "alice", extract = false)
            }
            val error = assertFailsWith<IllegalArgumentException> {
                Memory.open(path, llm = ScriptedLLM(), embedder = HashEmbedder("test:other"), dispatcher = Dispatchers.Default)
            }
            assertContains(error.message.orEmpty(), "embedder")
            Memory.open(path, llm = ScriptedLLM(), embedder = HashEmbedder(), dispatcher = Dispatchers.Default).use { m ->
                // The lock was released.
                val session = m.client.shortTerm.listConversations("alice")[0].sessionId
                assertTrue(m.conversation("alice", session).isNotEmpty())
            }
        } finally {
            dir.deleteRecursively()
        }
    }
}
