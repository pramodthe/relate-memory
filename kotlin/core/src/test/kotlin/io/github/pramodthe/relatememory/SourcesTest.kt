package io.github.pramodthe.relatememory

import java.time.OffsetDateTime
import java.time.ZoneOffset
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/** Sources: notes, documents and emails learned like messages, and forgotten again (as tests/test_sources.py). */
class SourcesTest {
    private val note = "My sister Anna recommended Hotel Granvia for the Kyoto trip."
    private val movedNote = "Big news: I moved from Tokyo to Osaka in May."
    private val email = "Hi! I finally moved to Kobe last week. I hate spicy food, by the way. Anna"
    private val moved = "I moved from Tokyo to Osaka" to mapOf(
        "entities" to listOf(entity("user", "PERSON"), entity("Osaka", "LOCATION")),
        "relations" to listOf(fact("user", "RESIDES_AT", "Osaka", "I moved from Tokyo to Osaka")),
        "ended" to listOf(mapOf(
            "source" to "user", "type" to "RESIDES_AT", "target" to "Tokyo", "correction" to false,
            "evidence" to "I moved from Tokyo",
        )),
    )

    // What an LLM might wrongly answer for someone else's email: an ending and a
    // preference. Neither may change the user's memory.
    private val annaMoved = "I finally moved to Kobe" to mapOf(
        "entities" to listOf(entity("Anna", "PERSON"), entity("Kobe", "LOCATION")),
        "relations" to listOf(fact("Anna", "RESIDES_AT", "Kobe", "I finally moved to Kobe")),
        "ended" to listOf(mapOf(
            "source" to "user", "type" to "RESIDES_AT", "target" to "Tokyo", "correction" to false,
            "evidence" to "I finally moved",
        )),
        "preferences" to listOf(mapOf("category" to "food", "preference" to "hates spicy food", "evidence" to "I hate spicy food")),
    )

    private fun run(block: suspend (Memory, ScriptedLLM) -> Unit) =
        withMemory(ScriptedLLM(listOf(SISTER, TOKYO_USA, moved, annaMoved)), block)

    private suspend fun Memory.factSet(user: String = "alice") = facts(user).map { it.toString() }.toSet()

    @Test
    fun aNoteIsLearnedWithItsWords() = run { memory, llm ->
        val result = memory.addSource("note-1", note, userId = "alice", kind = "note", title = "Kyoto trip")
        assertTrue(result.changed)
        assertEquals(listOf(note), result.parts.map { it.content })
        assertTrue(memory.factSet().containsAll(setOf("Anna SIBLING_OF user", "Anna RECOMMENDED Hotel Granvia")))
        assertContains(llm.prompts.last(), "one part of the user's note \"Kyoto trip\"")
        val source = memory.sources("alice").single()
        assertEquals(listOf<Any?>("note-1", "note", "Kyoto trip", null, 1, 0),
            listOf(source.id, source.kind, source.title, source.author, source.parts, source.pending))
        val tools = memory.tools("alice", "chat-9")
        assertContains(tools.run("search_memory", """{"query": "Hotel Granvia", "all_sessions": true}""").result,
            "note \"Kyoto trip\": My sister Anna")
        assertContains(tools.run("get_entity_relations", """{"name": "Anna"}""").result, "you said 1x")
    }

    @Test
    fun theSameTextAgainLearnsNothing() = run { memory, llm ->
        memory.addSource("note-1", note, userId = "alice", kind = "note")
        val calls = llm.calls.size
        val again = memory.addSource("note-1", note, userId = "alice", kind = "note", title = "Renamed")
        assertFalse(again.changed)
        assertEquals(emptyList(), again.parts)
        assertEquals(calls, llm.calls.size)
        assertEquals("Renamed", memory.sources("alice")[0].title)
    }

    @Test
    fun someoneElsesEmailNeverChangesTheUsersFacts() = run { memory, llm ->
        memory.add("I live in Tokyo, which is in the USA.", userId = "alice", sessionId = "chat-1")
        val result = memory.addSource("mail-1", email, userId = "alice", kind = "email", title = "Moving!", author = "Anna")
        assertEquals(emptyList(), result.update.endedFacts)
        assertEquals(emptyList(), result.update.preferenceChanges)
        assertContains(memory.factSet(), "user RESIDES_AT Tokyo")
        assertContains(memory.factSet(), "Anna RESIDES_AT Kobe")
        assertEquals(emptyList(), memory.preferences("alice"))
        val prompt = llm.prompts.last()
        assertContains(prompt, "the email \"Moving!\" by Anna")
        assertContains(prompt, "\"ended\" and \"preferences\" are always empty")
        val tools = memory.tools("alice", "chat-9")
        assertContains(tools.run("get_entity_relations", """{"name": "Kobe"}""").result, "sources said 1x")
        assertContains(memory.search("Kobe", userId = "alice").entities[0].facts, "Anna RESIDES_AT Kobe (from a source)")
    }

    @Test
    fun deletingANoteForgetsOnlyWhatItTaught() = run { memory, _ ->
        memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice", sessionId = "chat-1")
        memory.add("I live in Tokyo, which is in the USA.", userId = "alice", sessionId = "chat-1")
        memory.addSource("note-1", note, userId = "alice", kind = "note")
        memory.addSource("note-2", movedNote, userId = "alice", kind = "note")
        assertContains(memory.factSet(), "user RESIDES_AT Osaka")
        assertFalse("user RESIDES_AT Tokyo" in memory.factSet())

        var removed = memory.deleteSource("note-2", userId = "alice")
        assertEquals(listOf<Any>(1, 1, listOf("Osaka")), listOf(removed.factsRemoved, removed.factsRestored, removed.entitiesRemoved))
        assertContains(memory.factSet(), "user RESIDES_AT Tokyo")
        assertFalse("user RESIDES_AT Osaka" in memory.factSet())
        val tokyo = memory.facts("alice").single { it.toString() == "user RESIDES_AT Tokyo" }
        assertNull(tokyo.validUntil)
        assertNull(tokyo.ended)

        // The chat said the same as note-1: deleting the note keeps the facts, with the chat's support.
        removed = memory.deleteSource("note-1", userId = "alice")
        assertEquals(0, removed.factsRemoved)
        assertEquals(emptyList(), removed.entitiesRemoved)
        val anna = memory.facts("alice").single { it.toString() == "Anna SIBLING_OF user" }
        assertEquals(1L to 1L, anna.support to anna.userSupport)
        assertEquals(emptyList(), memory.sources("alice"))
    }

    @Test
    fun editingANoteReplacesWhatItTaught() = run { memory, _ ->
        memory.addSource("note-1", note, userId = "alice", kind = "note")
        val result = memory.addSource("note-1", "I live in Tokyo, which is in the USA.", userId = "alice", kind = "note")
        assertTrue(result.changed)
        val removed = assertNotNull(result.removed)
        assertEquals(2, removed.factsRemoved)
        assertEquals(setOf("user RESIDES_AT Tokyo", "Tokyo LOCATED_IN USA"), memory.factSet())
        assertEquals(listOf("Anna", "Hotel Granvia"), removed.entitiesRemoved.sorted())
        assertEquals(1, memory.sources("alice").single().parts)
    }

    @Test
    fun learningLaterAPartAtATime() = run { memory, llm ->
        val text = note + "\n\n" + "I live in Tokyo, which is in the USA."
        val result = memory.addSource("doc-1", text, userId = "alice", kind = "document", extract = false, partChars = 80)
        assertEquals(2, result.parts.size)
        assertEquals(emptyList(), llm.calls)
        assertEquals(emptySet(), memory.factSet())
        assertEquals(2, memory.sources("alice")[0].pending)
        memory.learnSource("doc-1", userId = "alice", limit = 1)
        assertContains(memory.factSet(), "Anna SIBLING_OF user")
        assertFalse("user RESIDES_AT Tokyo" in memory.factSet())
        memory.learnSource("doc-1", userId = "alice")
        assertContains(memory.factSet(), "user RESIDES_AT Tokyo")
        assertEquals(0, memory.sources("alice")[0].pending)
        assertEquals(emptyList(), memory.learnSource("doc-1", userId = "alice").relations)
        assertFailsWith<NoSuchElementException> { memory.learnSource("doc-404", userId = "alice") }
    }

    @Test
    fun sourcesAreKeptApartFromChatsAndUsers() = run { memory, _ ->
        memory.add("Hello.", userId = "alice", sessionId = "chat-1")
        memory.addSource("note-1", note, userId = "alice", kind = "note")
        memory.addSource("note-1", "I live in Tokyo, which is in the USA.", userId = "bob", kind = "note")
        assertEquals(listOf("chat-1"), memory.client.shortTerm.listConversations("alice").map { it.sessionId })
        assertFalse("user RESIDES_AT Tokyo" in memory.factSet("alice"))
        assertEquals(listOf("note-1"), memory.sources("bob").map { it.id })
        assertFailsWith<IllegalArgumentException> { memory.add("Sneaky.", userId = "alice", sessionId = "source:alice:note-1") }
        assertFailsWith<IllegalArgumentException> { memory.addSource("note-2", "  \n ", userId = "alice") }
    }

    @Test
    fun theViewerNamesSources() = run { memory, _ ->
        val whenWritten = OffsetDateTime.of(2026, 5, 1, 0, 0, 0, 0, ZoneOffset.UTC)
        memory.add("My sister Anna recommended Hotel Granvia.", userId = "alice", sessionId = "chat-1")
        memory.addSource("mail-1", email, userId = "alice", kind = "email", title = "Moving!", author = "Anna", createdAt = whenWritten)
        val steps = memory.graphData("alice")["chats"]!!.jsonArray.map { it.jsonObject }
        assertEquals(listOf("source:alice:mail-1", "chat-1"), steps.map { it["id"]!!.jsonPrimitive.content })
        assertEquals("email \"Moving!\" from Anna", steps[0]["source"]!!.jsonPrimitive.content)
        assertEquals(JsonNull, steps[1]["source"])
    }

    @Test
    fun aMoveInANoteSeesTheUsersOwnFacts() = run { memory, llm ->
        // "I moved to Osaka" doesn't name Tokyo; the extractor is still shown "user RESIDES_AT Tokyo" to end.
        memory.add("I live in Tokyo, which is in the USA.", userId = "alice", sessionId = "chat-1")
        memory.addSource("note-1", movedNote, userId = "alice", kind = "note")
        assertContains(llm.prompts.last(), "user RESIDES_AT Tokyo")
    }

    @Test
    fun anEmptyReplyIsAskedAgainThenLeftToLearnLater() {
        withMemory(ScriptedLLM(listOf(SISTER)).apply { emptyReplies = 1 }) { memory, _ ->
            val result = memory.addSource("note-1", note, userId = "alice", kind = "note")
            assertEquals(emptyList(), result.update.errors)
            assertContains(memory.factSet(), "Anna SIBLING_OF user")
        }
        withMemory(ScriptedLLM(listOf(SISTER)).apply { emptyReplies = 2 }) { memory, _ ->
            val result = memory.addSource("note-1", note, userId = "alice", kind = "note")
            assertContains(result.update.errors.single(), "empty reply")
            assertEquals(emptySet(), memory.factSet())
            assertEquals(1, memory.sources("alice")[0].pending)
            memory.learnSource("note-1", userId = "alice")
            assertContains(memory.factSet(), "Anna SIBLING_OF user")
            assertEquals(0, memory.sources("alice")[0].pending)
        }
    }
}
