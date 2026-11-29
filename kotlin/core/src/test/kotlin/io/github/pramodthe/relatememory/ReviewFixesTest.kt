package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.agent.ToolCall
import io.github.pramodthe.relatememory.agent.markUseful
import io.github.pramodthe.relatememory.memory.containsWords
import io.github.pramodthe.relatememory.ontology.loadDefaultOntology
import io.github.pramodthe.relatememory.providers.AssistantReply
import io.github.pramodthe.relatememory.providers.ChatMessage
import io.github.pramodthe.relatememory.providers.ChatModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonObject
import java.time.OffsetDateTime
import java.time.ZoneOffset
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

/** Fixes from the review against another memory library (as the matching tests in tests/test_memory_api.py). */
class ReviewFixesTest {
    private suspend fun open(llm: ChatModel?) = Memory.open(":memory:", llm = llm, embedder = HashEmbedder(), dispatcher = Dispatchers.Default)

    /** Records every prompt in full (system message included), answering like [inner]. */
    private class Recording(private val inner: ChatModel) : ChatModel {
        val prompts = mutableListOf<String>()
        override suspend fun chat(messages: List<ChatMessage>, temperature: Double?): String {
            synchronized(prompts) { prompts += messages.joinToString("\n") { it.content } }
            return inner.chat(messages, temperature)
        }
        override suspend fun complete(messages: List<ChatMessage>, tools: List<JsonObject>?, temperature: Double?): AssistantReply =
            inner.complete(messages, tools, temperature)
    }

    @Test
    fun toolsIncludeAWorkingSummary() = withMemory { memory, _ ->
        memory.add("Hello", userId = "alice", sessionId = "s1", extract = false)
        val kit = memory.tools("alice", "s1")
        assertTrue(kit.specs.any { "summarize_conversation" in it.toString() })
        val result = kit.run("summarize_conversation", "{}").result
        assertTrue(result != "Summaries are not available." && !result.startsWith("Error"), result)
    }

    @Test
    fun withoutAnLlmTheSummaryToolIsLeftOut() = runBlocking {
        open(null).use { m -> assertFalse(m.tools("alice", "s1").specs.any { "summarize_conversation" in it.toString() }) }
    }

    @Test
    fun theAgentUsesTheMemorysOntology() = runBlocking {
        val custom = loadDefaultOntology()
        Memory.open(":memory:", llm = ScriptedLLM(), embedder = HashEmbedder(), ontology = custom, dispatcher = Dispatchers.Default).use { m ->
            assertSame(custom, m.agent("alice").writer!!.extractor.ontology)
        }
    }

    @Test
    fun toolErrorsGoBackToTheLlm() = withMemory { memory, _ ->
        val kit = memory.tools("alice", "s1")
        for (arguments in listOf("""{"query": null}""", "[1, 2]", "not json", """{"nope": 1}""")) {
            assertTrue(kit.run("find_entities", arguments).result.startsWith("Error:"), arguments)
        }
    }

    @Test
    fun aFailingLlmDoesNotStopAdd() = runBlocking {
        val broken = object : ChatModel {
            override suspend fun chat(messages: List<ChatMessage>, temperature: Double?): String = error("the model is down")
            override suspend fun complete(messages: List<ChatMessage>, tools: List<JsonObject>?, temperature: Double?): AssistantReply =
                error("the model is down")
        }
        open(broken).use { m ->
            val result = m.add("My sister Anna recommended Hotel Granvia.", userId = "alice")
            assertTrue(result.update.errors.single().contains("the model is down"))
            assertTrue(m.conversation("alice", result.sessionId).isNotEmpty())
        }
    }

    @Test
    fun aLongImportGivesEachMessageItsOwnEarlierMessages() = runBlocking {
        val llm = Recording(ScriptedLLM())
        open(llm).use { m ->
            m.add((0 until 30).map { ChatTurn("user", "message number $it") }, userId = "alice", sessionId = "long")
        }
        val fourth = llm.prompts[3] // extracting "message number 3"
        assertTrue("message number 2" in fourth && "message number 25" !in fourth)
    }

    @Test
    fun deletingTheLastMessageNeverReusesItsPosition() = withMemory { memory, _ ->
        val saved = memory.add(listOf(ChatTurn("user", "one"), ChatTurn("user", "two")), userId = "alice", sessionId = "s1", extract = false).messages
        memory.client.shortTerm.deleteMessage("alice", saved.last().id)
        assertEquals(2L, memory.add("three", userId = "alice", sessionId = "s1", extract = false).messages[0].position)
    }

    @Test
    fun deletingAMessageDropsTheSavedSummary() = withMemory { memory, _ ->
        val saved = memory.add(listOf(ChatTurn("user", "one"), ChatTurn("user", "two")), userId = "alice", sessionId = "s1", extract = false).messages
        val short = memory.client.shortTerm
        short.saveSummary("alice", "s1", "The user said one and two.", coversUpTo = 1)
        short.deleteMessage("alice", saved[0].id)
        assertNull(short.getSummary("alice", "s1"))
    }

    @Test
    fun getContextFindsOtherChatsEvenWhenThisChatMatchesMore() = withMemory { memory, _ ->
        memory.add("The hotel in Kyoto was lovely.", userId = "alice", sessionId = "old", extract = false)
        memory.add((0 until 8).map { ChatTurn("user", "hotel in Kyoto question $it") }, userId = "alice", sessionId = "now", extract = false)
        val context = memory.getContext("hotel in Kyoto", userId = "alice", sessionId = "now", longTerm = true)
        val others = context.substringAfter("<from_other_conversations>").substringBefore("</from_other_conversations>")
        assertTrue("The hotel in Kyoto was lovely." in others && "question" !in others, context)
    }

    private val pizza = "pizza" to mapOf("preferences" to listOf(mapOf(
        "category" to "food", "preference" to "loves pizza", "evidence" to "I love pizza",
    )))

    @Test
    fun importedPreferencesAndPastTasksKeepTheMessageDates() = runBlocking {
        val then = OffsetDateTime.of(2024, 3, 1, 9, 0, 0, 0, ZoneOffset.UTC)
        open(ScriptedLLM(listOf(pizza))).use { m ->
            val question = m.add(listOf(ChatTurn("user", "I love pizza.", createdAt = then)), userId = "alice", sessionId = "s1").messages[0]
            assertEquals(then.toInstant(), m.preferences("alice")[0].validFrom!!.toInstant())
            val traceId = m.recordTurn("alice", "s1", question, "You love pizza.", calls = emptyList())
            val trace = m.client.reasoning.recentTraces("alice", limit = 1)[0]
            assertEquals(traceId, trace.id)
            assertEquals(then.toInstant(), trace.askedAt!!.toInstant())
        }
    }

    @Test
    fun aSymmetricFactIsStoredOnceWhicheverWayItIsSaid() = runBlocking {
        val anna = listOf(entity("Anna", "PERSON"))
        val llm = ScriptedLLM(listOf(
            "Anna is my sister" to mapOf("entities" to anna, "relations" to listOf(fact("Anna", "SIBLING_OF", "user", "Anna is my sister"))),
            "I am Anna's sibling" to mapOf("entities" to anna, "relations" to listOf(fact("user", "SIBLING_OF", "Anna", "I am Anna's sibling"))),
        ))
        open(llm).use { m ->
            m.add("Anna is my sister.", userId = "alice", sessionId = "s1")
            m.add("I am Anna's sibling.", userId = "alice", sessionId = "s1")
            val facts = m.facts("alice").filter { it.type == "SIBLING_OF" }
            assertEquals(1, facts.size)
            assertEquals(2L, facts[0].support)
        }
    }

    @Test
    fun anotherNameSaidByTheUserMergesTheTwo() = runBlocking {
        val llm = ScriptedLLM(listOf("Bob is what" to mapOf(
            "entities" to listOf(entity("Bob", "PERSON"), entity("Robert", "PERSON")),
            "relations" to listOf(fact("Bob", "ALIAS_OF", "Robert", "Bob is what everyone calls Robert")),
        )))
        open(llm).use { m ->
            val result = m.add("Bob is what everyone calls Robert, my colleague.", userId = "alice")
            assertTrue(result.update.entityMatches.any { it.action == "merged" && it.kept == "Robert" && it.other == "Bob" })
            val aliases = m.client.db.run("MATCH (e:Entity {user_id: 'alice', key: 'robert'}) RETURN e.aliases AS a")[0]["a"] as List<*>
            assertTrue("Bob" in aliases)
        }
    }

    @Test
    fun namesInAnyLanguageAreFoundAndMatched() = runBlocking {
        assertTrue(containsWords("Zürich", "Zürich Airport") && !containsWords("Zürich", "Züri"))
        open(ScriptedLLM(listOf("Zürich" to mapOf("entities" to listOf(entity("Zürich", "LOCATION")))))).use { m ->
            m.add("I moved to Zürich last year.", userId = "alice")
            assertEquals(listOf("Zürich"), m.client.longTerm.entities.search("alice", "How is life in Zürich?").map { it.name })
        }
    }

    @Test
    fun aToolCallThatFoundCPlusPlusCountsAsUseful() {
        val call = ToolCall("find_entities", "{}", "C++", touched = listOf("C++"), found = true)
        markUseful(listOf(call), "Which language do I use at work?", "You use C++ at work.")
        assertTrue(call.useful)
    }

    private fun Memory.preferenceRows() =
        client.db.run("MATCH (:User {id: 'alice'})-[:HAS_PREFERENCE]->(p) RETURN p.preference AS p, p.evidence AS e")
            .map { it["p"] to it["e"] }

    @Test
    fun deletingAQuestionRemovesItsTraceAndQuotes() = runBlocking {
        open(ScriptedLLM(listOf(pizza))).use { m ->
            val question = m.add("I love pizza. What should I cook?", userId = "alice", sessionId = "s1").messages[0]
            m.recordTurn("alice", "s1", question, "Try a homemade pizza.", calls = emptyList())
            m.client.shortTerm.deleteMessage("alice", question.id)
            assertTrue(m.client.reasoning.recentTraces("alice").isEmpty())
            assertEquals(listOf<Pair<Any?, Any?>>("loves pizza" to null), m.preferenceRows())
        }
    }

    @Test
    fun deletingASessionDropsPreferenceQuotesButKeepsPreferences() = runBlocking {
        open(ScriptedLLM(listOf(pizza))).use { m ->
            m.add("I love pizza.", userId = "alice", sessionId = "s1")
            m.deleteSession("alice", "s1")
            assertEquals(listOf<Pair<Any?, Any?>>("loves pizza" to null), m.preferenceRows())
        }
    }

    @Test
    fun callMeBobKeepsTheUserAndMakesBobAnAlias() = runBlocking {
        val llm = ScriptedLLM(listOf("call me Bob" to mapOf(
            "entities" to listOf(entity("Bob", "PERSON")),
            "relations" to listOf(fact("user", "ALIAS_OF", "Bob", "call me Bob")),
        )))
        open(llm).use { m ->
            val result = m.add("Everyone can call me Bob.", userId = "alice")
            assertTrue(result.update.entityMatches.any { it.action == "merged" && it.kept == "user" && it.other == "Bob" })
            assertTrue(m.client.db.run("MATCH (:Entity {user_id: 'alice', key: 'user'})-[:MERGED_INTO]->() RETURN 1 AS x").isEmpty())
        }
    }

    @Test
    fun aSymmetricFactSaidBothWaysInOneMessageIsStoredOnce() = runBlocking {
        val llm = ScriptedLLM(listOf("Anna and I" to mapOf(
            "entities" to listOf(entity("Anna", "PERSON")),
            "relations" to listOf(
                fact("Anna", "SIBLING_OF", "user", "Anna and I are siblings"),
                fact("user", "SIBLING_OF", "Anna", "Anna and I are siblings"),
            ),
        )))
        open(llm).use { m ->
            m.add("Anna and I are siblings.", userId = "alice")
            assertEquals(1, m.facts("alice").count { it.type == "SIBLING_OF" })
        }
    }

    @Test
    fun aChangedSymmetricFactLinksItsReplacement() = runBlocking {
        fun partner(name: String, text: String) =
            mapOf("entities" to listOf(entity(name, "PERSON")), "relations" to listOf(fact("user", "PARTNER_OF", name, text)))
        val llm = ScriptedLLM(listOf(
            "Sam is my partner" to mapOf("entities" to listOf(entity("Sam", "PERSON")),
                "relations" to listOf(fact("Sam", "PARTNER_OF", "user", "Sam is my partner"))),
            "with Alex now" to partner("Alex", "with Alex now"),
            "back with Sam" to partner("Sam", "back with Sam") + ("ended" to listOf(mapOf(
                "source" to "user", "type" to "PARTNER_OF", "target" to "Alex", "correction" to false, "evidence" to "back with Sam",
            ))),
        ))
        open(llm).use { m ->
            for (text in listOf("Sam is my partner.", "I'm with Alex now.", "I'm back with Sam.")) m.add(text, userId = "alice", sessionId = "s1")
            val alex = m.facts("alice", includeEnded = true).first { it.type == "PARTNER_OF" && "Alex" in it.toString() }
            assertEquals("changed", alex.ended)
            assertTrue(alex.replacedBy?.contains("Sam") == true, alex.toString())
        }
    }

    @Test
    fun theGraphCanDrawAnswersWithWhatTheyLookedUp() = runBlocking {
        open(ScriptedLLM(listOf("Anna" to mapOf("entities" to listOf(entity("Anna", "PERSON")))))).use { m ->
            val question = m.add("My sister is Anna.", userId = "alice", sessionId = "s1").messages[0]
            val call = ToolCall("get_entity_relations", """{"name": "Anna"}""", "Anna SIBLING_OF user", touched = listOf("Anna"), found = true)
            val traceId = m.recordTurn("alice", "s1", question, "Your sister is Anna.", listOf(call))
            m.setFeedback("alice", traceId, "up")
            assertTrue(m.knowledgeGraph("alice").nodes.none { "ReasoningTrace" in it.labels }) // off by default
            val graph = m.knowledgeGraph("alice", includeTraces = true)
            val trace = graph.nodes.single { "ReasoningTrace" in it.labels }
            assertEquals("up", trace.properties["feedback"])
            assertEquals("My sister is Anna.", trace.caption)
            val anna = graph.nodes.single { it.caption == "Anna" }
            assertTrue(graph.edges.any { it.type == "TOUCHED" && it.to == anna.id })
            assertTrue(m.knowledgeGraph("bob", includeTraces = true).isEmpty())
        }
    }

    @Test
    fun mentionsCountAsLeadingToAnAnswerFoundInThoseMessages() = runBlocking {
        val llm = ScriptedLLM(listOf("Granvia" to mapOf("entities" to listOf(
            entity("Anna", "PERSON", listOf("sister")), entity("Hotel Granvia", "LOCATION"),
        ))))
        open(llm).use { m ->
            m.add("My sister Anna recommended Hotel Granvia.", userId = "alice", sessionId = "s1")
            val call = m.tools("alice", "s2").run("get_entity_mentions", """{"name": "Anna"}""")
            assertTrue("Hotel Granvia" in call.touched, call.touched.toString())
            markUseful(listOf(call), "Which hotel did my sister recommend?", "Your sister Anna recommended Hotel Granvia.")
            assertTrue(call.useful)
        }
    }

    /** An embedder with a question mode (like EmbeddingGemma's prompts), recording what it was asked. */
    private class TwoModes : HashEmbedder("test:two-modes") {
        val queries = mutableListOf<String>()
        val documents = mutableListOf<String>()
        override val separateQueries = true
        override suspend fun embedQuery(text: String): List<Double> { queries += text; return vector(text) }
        override suspend fun embedMany(texts: List<String>): List<List<Double>> { documents += texts; return texts.map(::vector) }
    }

    @Test
    fun questionsUseTheEmbeddersQuestionMode() = runBlocking {
        val embedder = TwoModes()
        Memory.open(":memory:", llm = ScriptedLLM(), embedder = embedder, dispatcher = Dispatchers.Default).use { m ->
            val question = m.add("I live in Tokyo.", userId = "alice", sessionId = "s1", extract = false).messages[0]
            m.search("where do I live in Tokyo", userId = "alice")
            m.search("where do I live in Tokyo", userId = "alice") // cached: asked once
            m.recordTurn("alice", "s1", question, "Noted.", emptyList())
        }
        assertEquals(listOf("where do I live in Tokyo", "I live in Tokyo."), embedder.queries)
        assertTrue("where do I live in Tokyo" !in embedder.documents && "I live in Tokyo." in embedder.documents)
    }

    @Test
    fun theSearchFloorIsAMemorySetting() = runBlocking {
        for ((floor, expectHits) in listOf(0.6 to true, 0.99 to false)) {
            Memory.open(llm = ScriptedLLM(), embedder = HashEmbedder(), config = MemoryConfig(":memory:", searchMinScore = floor),
                dispatcher = Dispatchers.Default).use { m ->
                m.add("I live in Tokyo near the station.", userId = "alice", sessionId = "s1", extract = false)
                assertEquals(expectHits, m.search("Tokyo station", userId = "alice").messages.isNotEmpty(), "floor $floor")
            }
        }
    }
}
