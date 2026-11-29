package io.github.pramodthe.relatememory.adk

import com.google.adk.kt.agents.LlmAgent
import com.google.adk.kt.callbacks.AfterAgentCallback
import com.google.adk.kt.callbacks.CallbackChoice
import com.google.adk.kt.events.Event
import com.google.adk.kt.memory.MemoryEntry
import com.google.adk.kt.models.LlmRequest
import com.google.adk.kt.models.LlmResponse
import com.google.adk.kt.models.Model
import com.google.adk.kt.runners.InMemoryRunner
import com.google.adk.kt.runners.Runner
import com.google.adk.kt.sessions.Session
import com.google.adk.kt.sessions.SessionKey
import com.google.adk.kt.tools.PreloadMemoryTool
import com.google.adk.kt.types.Content
import com.google.adk.kt.types.FunctionCall
import com.google.adk.kt.types.Part
import io.github.pramodthe.relatememory.ChatTurn
import io.github.pramodthe.relatememory.agent.TOOL_SPECS
import io.github.pramodthe.relatememory.agent.ToolCall
import io.github.pramodthe.relatememory.withMemory
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

// The Google ADK integration, through a real ADK runner with a scripted model (no API key).

private const val APP = "test_app"

/** An ADK model with fixed answers: asks memory about Anna for a hotel question, else says "Noted.". */
private class ScriptedModel : Model {
    override val name = "scripted"
    val requests = mutableListOf<LlmRequest>() // every request, to check the prompt

    override fun generateContent(request: LlmRequest, stream: Boolean): Flow<LlmResponse> = flow {
        synchronized(requests) { requests += request }
        val parts = request.contents.flatMap { it.parts }
        val results = parts.mapNotNull { it.functionResponse }
        when {
            results.isNotEmpty() -> emit(reply("From memory: " + toJson(results[0].response))) // the tool answered
            parts.any { "Which hotel" in (it.text ?: "") } -> emit(LlmResponse(content = Content(role = "model", parts = listOf(
                Part(functionCall = FunctionCall(name = "get_entity_relations", args = mapOf("name" to "Anna"), id = "call-1")),
            ))))
            else -> emit(reply("Noted."))
        }
    }

    private fun reply(text: String) = LlmResponse(content = Content(role = "model", parts = listOf(Part(text = text))))
}

/** Everything the model was shown: system instruction and contents. */
private fun promptText(request: LlmRequest): String =
    (request.config.systemInstruction?.parts.orEmpty() + request.contents.flatMap { it.parts }).mapNotNull { it.text }.joinToString("\n")

private fun runnerFor(service: RelateMemoryService, model: ScriptedModel = ScriptedModel()): Runner = InMemoryRunner(
    agent = LlmAgent(
        name = "assistant", model = model, instruction = service.agentInstruction("You are a helpful assistant."),
        tools = listOf(PreloadMemoryTool()) + service.tools(), afterAgentCallbacks = listOf(service.rememberTurn),
    ),
    appName = APP, memoryService = service,
)

/** One turn, in [sessionId] or a new session; returns the final answer. */
private suspend fun ask(runner: Runner, user: String, text: String, sessionId: String? = null): String {
    val id = sessionId ?: runner.sessionService.createSession(SessionKey(APP, user, null)).key.id!!
    var answer = ""
    runner.runAsync(userId = user, sessionId = id, newMessage = Content(role = "user", parts = listOf(Part(text = text))))
        .collect { event -> event.content?.parts?.firstOrNull()?.text?.let { answer = it } }
    return answer
}

/** An ADK session with these (author, text) events. */
private fun sessionOf(vararg turns: Pair<String, String>) = Session(
    key = SessionKey(APP, "alice", "s1"),
    events = turns.mapIndexed { i, (author, text) ->
        Event(invocationId = "inv-$i", author = author, content = Content(role = if (author == "user") "user" else "model", parts = listOf(Part(text = text))))
    }.toMutableList(),
)

private fun texts(found: List<MemoryEntry>) = found.filter { it.author != "memory" }.map { it.content.parts[0].text!! }

class RelateMemoryServiceTest {
    @Test
    fun anAdkAgentLearnsInOneChatAndRecallsInAnother() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        val model = ScriptedModel()
        val runner = runnerFor(service, model)
        ask(runner, "alice", "My sister Anna recommended Hotel Granvia in Kyoto.")
        val answer = ask(runner, "alice", "Which hotel did my sister recommend?")
        val user = service.memoryUserId(APP, "alice")
        // Learned in the first chat (the callback saved the turn and extracted facts).
        assertTrue("Anna RECOMMENDED Hotel Granvia" in memory.facts(user).map { it.toString() })
        // Recalled in the second: PreloadMemoryTool put the fact in the prompt, and the tool found it.
        val hotelRequest = model.requests.first { "Which hotel" in promptText(it) }
        assertTrue("Anna RECOMMENDED Hotel Granvia" in promptText(hotelRequest))
        assertTrue("Hotel Granvia" in answer, answer)
        // The instruction carries memory's guidance.
        assertTrue("How to use this memory:" in promptText(hotelRequest))
        // Reasoning memory: the turn was recorded with its tool call, which led to the answer.
        val calls = memory.client.db.run("""
            MATCH (:User {id: ${'$'}u})-[:HAS_TRACE]->(:ReasoningTrace {task: 'Which hotel did my sister recommend?'})
                  -[:HAS_STEP]->(:ReasoningStep)-[:USES_TOOL]->(c:ToolCall)
            RETURN c.tool_name AS name, c.useful AS useful""", "u" to user)
        assertEquals(listOf(mapOf("name" to "get_entity_relations", "useful" to true)), calls)
    }

    @Test
    fun rememberSaysWhatItSavedForTheTurn() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        val turns = mutableListOf<RememberedTurn?>()
        val runner = InMemoryRunner(
            agent = LlmAgent(
                name = "assistant", model = ScriptedModel(), tools = service.tools(),
                afterAgentCallbacks = listOf(AfterAgentCallback { context -> turns += service.remember(context); CallbackChoice.Continue(Unit) }),
            ),
            appName = APP, memoryService = service,
        )
        ask(runner, "alice", "My sister Anna recommended Hotel Granvia in Kyoto.")
        ask(runner, "alice", "Which hotel did my sister recommend?")
        val (first, second) = turns.map { it!! }
        assertTrue(first.saved.update.relations.any { it.toString().contains("RECOMMENDED") }, "${first.saved.update}")
        assertEquals(listOf("get_entity_relations"), second.calls.map { it.name })
        assertTrue(second.traceId != null && memory.setFeedback(service.memoryUserId(APP, "alice"), second.traceId, "up"))
    }

    @Test
    fun theReadyMadeAgentLearnsRecallsAndReportsEachTurn() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        val model = ScriptedModel()
        val turns = mutableListOf<RememberedTurn>()
        val agent = service.agent(model, instruction = "You are a travel assistant.", onRemembered = { turns += it })
        val runner = InMemoryRunner(agent = agent, appName = APP, memoryService = service)
        ask(runner, "alice", "My sister Anna recommended Hotel Granvia in Kyoto.")
        val answer = ask(runner, "alice", "Which hotel did my sister recommend?")
        assertTrue("Hotel Granvia" in answer, answer)
        assertEquals(2, turns.size)
        assertTrue(turns.all { it.traceId != null })
        assertEquals(listOf("get_entity_relations"), turns[1].calls.map { it.name })
        val prompt = promptText(model.requests.last())
        assertTrue("You are a travel assistant." in prompt && "How to use this memory:" in prompt && "Anna RECOMMENDED Hotel Granvia" in prompt)
    }

    @Test
    fun aChatAdkDoesNotHaveStartsWithMemorysCopyOfIt() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        val first = InMemoryRunner(agent = service.agent(ScriptedModel()), appName = APP, memoryService = service)
        service.openSession(first.sessionService, APP, "alice", "chat-1")
        ask(first, "alice", "My sister Anna recommended Hotel Granvia in Kyoto.", "chat-1")
        // A restart: a new session service, which has never seen chat-1.
        val model = ScriptedModel()
        val second = InMemoryRunner(agent = service.agent(model), appName = APP, memoryService = service)
        val session = service.openSession(second.sessionService, APP, "alice", "chat-1")
        assertEquals(listOf("My sister Anna recommended Hotel Granvia in Kyoto.", "Noted."), session.events.map { it.content!!.parts[0].text })
        ask(second, "alice", "Thanks!", "chat-1")
        // The model saw the conversation so far, and memory kept each message once.
        assertTrue(model.requests.first().contents.any { c -> c.parts.any { it.text == "My sister Anna recommended Hotel Granvia in Kyoto." } })
        assertEquals(
            listOf("My sister Anna recommended Hotel Granvia in Kyoto.", "Noted.", "Thanks!", "Noted."),
            memory.conversation(service.memoryUserId(APP, "alice"), "chat-1").map { it.content },
        )
    }

    @Test
    fun eachUserAndAppKeepsItsOwnMemory() = withMemory { memory, _ ->
        ask(runnerFor(RelateMemoryService(memory)), "alice", "My sister Anna recommended Hotel Granvia in Kyoto.")
        val service = RelateMemoryService(memory)
        assertEquals(emptyList(), service.searchMemory(APP, "bob", "Hotel Granvia sister").memories)
        assertEquals(emptyList(), service.searchMemory("other_app", "alice", "Hotel Granvia sister").memories)
        assertTrue(service.searchMemory(APP, "alice", "Hotel Granvia sister").memories.any { "Hotel Granvia" in it.content.parts[0].text!! })
        assertEquals("alice", RelateMemoryService(memory, shareAcrossApps = true).memoryUserId("any_app", "alice"))
    }

    @Test
    fun searchNamesANoteAsItsAuthor() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        val user = service.memoryUserId(APP, "alice")
        memory.addSource("note-1", "My sister Anna recommended Hotel Granvia.", userId = user, kind = "note", title = "Kyoto")
        val found = service.searchMemory(APP, "alice", "Hotel Granvia sister").memories
        assertEquals(listOf("note \"Kyoto\""), found.filter { it.id != null }.map { it.author })
    }

    @Test
    fun addingASessionAgainSavesOnlyNewMessages() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        val session = sessionOf("user" to "My sister Anna recommended Hotel Granvia in Kyoto.", "assistant" to "Noted.")
        service.addSessionToMemory(session)
        service.addSessionToMemory(session)
        session.events += Event(invocationId = "inv-9", author = "user", content = Content(role = "user", parts = listOf(Part(text = "Thanks!"))))
        service.addSessionToMemory(session)
        assertEquals(
            listOf("My sister Anna recommended Hotel Granvia in Kyoto.", "Noted.", "Thanks!"),
            memory.conversation(service.memoryUserId(APP, "alice"), "s1").map { it.content },
        )
    }

    @Test
    fun searchGivesFactsFirstThenDatedMessagesWithIds() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        service.addSessionToMemory(sessionOf("user" to "My sister Anna recommended Hotel Granvia in Kyoto."))
        val found = service.searchMemory(APP, "alice", "Which hotel did my sister recommend?").memories
        val first = found.first()
        val messages = found.drop(1)
        assertEquals("memory", first.author)
        assertTrue("Anna RECOMMENDED Hotel Granvia" in first.content.parts[0].text!!)
        assertTrue(messages.isNotEmpty() && messages[0].author == "user" && messages[0].id != null && messages[0].timestamp != null)
        service.deleteMemory(APP, "alice", messages[0].id)
        assertEquals(emptyList(), memory.conversation(service.memoryUserId(APP, "alice"), "s1"))
    }

    @Test
    fun explicitMemoriesAreSavedAsTheUsersWords() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        service.addMemory(APP, "alice", listOf(MemoryEntry(content = Content(parts = listOf(Part(text = "I'm allergic to peanuts."))))))
        assertEquals(listOf("allergic to peanuts"), memory.preferences(service.memoryUserId(APP, "alice")).map { it.preference })
    }

    @Test
    fun theToolsAreMemorysOwn() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        val names = service.tools().map { it.name }
        assertEquals(TOOL_SPECS.map { it["function"]!!.jsonObject["name"]!!.jsonPrimitive.content }, names)
        assertTrue("summarize_conversation" in names)
        assertTrue("summarize_conversation" !in service.tools(includeSummary = false).map { it.name })
        // Declared with their parameters, e.g. get_entity_relations(name).
        val relations = service.tools().first { it.name == "get_entity_relations" }.declaration()!!
        assertTrue("name" in relations.parameters!!.properties!!.keys)
    }

    /** Save a question and its answer for alice and record the turn; returns the trace id. */
    private suspend fun answered(service: RelateMemoryService, question: String, reply: String, calls: List<ToolCall> = emptyList()): String {
        val user = service.memoryUserId(APP, "alice")
        val saved = service.memory.add(listOf(ChatTurn("user", question), ChatTurn("assistant", reply)), user, "s1", extract = false)
        return service.memory.recordTurn(user, "s1", saved.messages[0], reply, calls)
    }

    @Test
    fun anAnswerMarkedWrongIsNeverShownAgain() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        val trace = answered(service, "Which hotel did my sister recommend?", "Your sister recommended Hotel Okura.")
        assertTrue(texts(service.searchMemory(APP, "alice", "Which hotel did my sister recommend?").memories).any { "Okura" in it })
        memory.setFeedback(service.memoryUserId(APP, "alice"), trace, "down")
        assertTrue(texts(service.searchMemory(APP, "alice", "Which hotel did my sister recommend?").memories).none { "Okura" in it })
    }

    @Test
    fun anAnswerMarkedRightSaysSo() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        val trace = answered(service, "Which hotel did my sister recommend?", "Your sister recommended Hotel Granvia.")
        memory.setFeedback(service.memoryUserId(APP, "alice"), trace, "up")
        assertTrue(texts(service.searchMemory(APP, "alice", "Which hotel did my sister recommend?").memories)
            .any { "Granvia" in it && "[the user confirmed this answer]" in it })
    }

    @Test
    fun anAnswerBuiltOnAChangedFactIsMarkedOutOfDate() = withMemory { memory, _ ->
        val service = RelateMemoryService(memory)
        val user = service.memoryUserId(APP, "alice")
        memory.add("I live in Tokyo, which is in the USA.", user, "s0")
        val fact = memory.facts(user).first { it.toString() == "Tokyo LOCATED_IN USA" }
        val call = ToolCall("get_entity_relations", """{"name": "Tokyo"}""", "Tokyo LOCATED_IN USA", touched = listOf("Tokyo"),
            found = true, usedFacts = listOf(fact.id!!))
        answered(service, "Which country is Tokyo in?", "Tokyo is in the USA.", listOf(call))
        memory.add("Correction: Tokyo is not in the USA, it's in Japan.", user, "s0")
        val answer = texts(service.searchMemory(APP, "alice", "Which country is Tokyo in?").memories).first { it.startsWith("Tokyo is in the USA.") }
        assertTrue("[out of date:" in answer && "Japan" in answer, answer)
    }
}
