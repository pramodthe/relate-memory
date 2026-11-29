package io.github.pramodthe.relatememory.adk

import com.google.adk.kt.agents.LlmAgent
import com.google.adk.kt.models.LlmRequest
import com.google.adk.kt.models.LlmResponse
import com.google.adk.kt.models.Model
import com.google.adk.kt.models.openai.ChatCompletions
import com.google.adk.kt.runners.InMemoryRunner
import com.google.adk.kt.runners.Runner
import com.google.adk.kt.sessions.InMemorySessionService
import com.google.adk.kt.sessions.SessionKey
import com.google.adk.kt.tools.PreloadMemoryTool
import com.google.adk.kt.types.Content
import com.google.adk.kt.types.HttpOptions
import com.google.adk.kt.types.Part
import io.github.pramodthe.relatememory.ChatTurn
import io.github.pramodthe.relatememory.Memory
import io.github.pramodthe.relatememory.agent.ToolCall
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.io.File
import kotlin.test.Test

/**
 * The evaluation scenarios through a Google ADK for Kotlin agent with relate-memory, on a real LLM.
 *
 * The same 15 scenarios and checks as the Python package's evaluations (as the
 * phone demo's assets/scenarios.json has them). The agent is ADK's LlmAgent with
 * the LLM from the environment (ADK's own OpenAI-compatible ChatCompletions),
 * PreloadMemoryTool, memory's tools, rememberTurn and memory's instruction
 * guidance. Setup messages are learned from; questions are answered with
 * learning off. Each scenario has its own user.
 *
 * Skipped unless RELATE_MEMORY_LIVE=1. Settings come from the environment, then
 * the repo's .env; embeddings from EMBEDDING_BASE_URL and EMBEDDING_MODEL.
 * ONLY=name,name runs some scenarios. Writes build/adk-evaluation.txt and .json.
 *
 *     RELATE_MEMORY_LIVE=1 ./gradlew :adk:test --tests '*LiveAdkEvaluation*'
 */
class LiveAdkEvaluationTest {
    private val repo = File(System.getenv("RELATE_MEMORY_REPO") ?: "../..")

    private fun env(): (String) -> String? {
        val dotenv = File(repo, ".env").takeIf { it.exists() }?.readLines().orEmpty()
            .map { it.trim() }
            .filter { it.isNotEmpty() && !it.startsWith("#") && '=' in it }
            .associate { line -> line.substringBefore('=').trim() to line.substringAfter('=').trim().trim('"', '\'') }
        return { name -> System.getenv(name) ?: dotenv[name] }
    }

    @Test
    fun scenarios() = runBlocking {
        assumeTrue(System.getenv("RELATE_MEMORY_LIVE") == "1", "set RELATE_MEMORY_LIVE=1 to run against a real LLM")
        val env = env()
        val only = env("ONLY")?.split(",")?.map { it.trim() }.orEmpty()
        val scenarios = loadScenarios(File(repo, "demo/android_chat/src/main/assets/scenarios.json"))
            .filter { only.isEmpty() || it.name in only }
        val model = RecordingModel(ChatCompletions(
            name = env("LLM_MODEL")!!, apiKey = env("OPENAI_API_KEY"), httpOptions = HttpOptions(baseUrl = env("OPENAI_BASE_URL")),
        ))
        val out = StringBuilder()
        val results = mutableListOf<JsonObject>()
        val start = System.nanoTime()
        Memory.fromEnv(path = ":memory:", env = env).use { memory ->
            for (s in scenarios) results += runScenario(memory, model, s, valueFacts = env("VALUE_FACTS")?.lowercase() == "true", out)
        }
        val questions = results.flatMap { it["questions"]!!.jsonArray.map { q -> q.jsonObject } }
        val checks = results.flatMap { it["graph_checks"]!!.jsonArray.map { c -> c.jsonObject } }
        val seconds = questions.map { it["seconds"]!!.jsonPrimitive.content.toDouble() }.sorted()
        out.appendLine("\nKotlin ADK agent: ${questions.count { it["passed"]!!.jsonPrimitive.boolean }}/${questions.size} answers, " +
            "${checks.count { it["passed"]!!.jsonPrimitive.boolean }}/${checks.size} graph checks, " +
            "median answer ${seconds.getOrNull(seconds.size / 2)} s, " +
            "avg tools ${"%.2f".format(questions.sumOf { it["tool_calls"]!!.jsonPrimitive.content.toInt() }.toDouble() / questions.size)}, " +
            "${(System.nanoTime() - start) / 1_000_000_000} s in all")
        File("build/adk-evaluation.txt").writeText(out.toString())
        File("build/adk-evaluation.json").writeText(JsonArray(results).toString())
        println(out)
    }

    private suspend fun runScenario(memory: Memory, model: RecordingModel, s: Scenario, valueFacts: Boolean, out: StringBuilder): JsonObject {
        val learner = RelateMemoryService(memory)
        val asker = RelateMemoryService(memory, learn = false)
        val sessions = InMemorySessionService()
        val learnRunner = InMemoryRunner(agent = agentFor(learner, model), appName = APP, sessionService = sessions, memoryService = learner)
        val askRunner = InMemoryRunner(agent = agentFor(asker, model), appName = APP, sessionService = sessions, memoryService = asker)
        val adkUser = "eval_${s.name}"
        val user = learner.memoryUserId(APP, adkUser)
        memory.forget(user)
        val ids = mutableMapOf<String, String>()
        suspend fun sessionFor(label: String) = ids.getOrPut(label) { sessions.createSession(SessionKey(APP, adkUser, null)).key.id!! }

        out.appendLine("running ${s.name}...")
        for (step in s.setup) {
            val sid = sessionFor(step.session)
            val traceId = if (step.earlier != null) {
                saveEarlierAnswer(memory, user, sid, step.text, step.earlier)
            } else {
                turn(learnRunner, adkUser, sid, step.text)
                memory.client.reasoning.recentTraces(user, 1).first().id
            }
            step.feedback?.let { memory.setFeedback(user, traceId, it) }
        }
        val questions = mutableListOf<JsonObject>()
        val notes = mutableListOf<String>()
        for ((i, q) in s.questions.withIndex()) {
            val sid = sessionFor(if (q.session == "new") "q$i" else q.session)
            synchronized(model.requests) { model.requests.clear() }
            val started = System.nanoTime()
            var answer = ""
            var calls = 0
            var prompt = ""
            val problems = try {
                turn(askRunner, adkUser, sid, q.text).let { (a, c) -> answer = a; calls = c }
                prompt = synchronized(model.requests) { model.requests.firstOrNull() }?.let(::promptText).orEmpty()
                // Past tasks teach the tool calls that found an answer. With PreloadMemoryTool the
                // facts are already in the prompt, so answers rarely need tools: nothing to reuse.
                if (q.expectPastTask) notes += "${s.name}: past-task check not applicable (preloaded memory)"
                problemsIn(q, answer, prompt)
            } catch (error: Exception) { // a failed call is a failed question
                listOf("error: $error")
            }
            val secs = Math.round((System.nanoTime() - started) / 1e8) / 10.0
            out.appendLine("  [${if (problems.isEmpty()) "PASS" else "FAIL"}] ${q.text}\n         -> ${answer.take(150)}" +
                (if (problems.isEmpty()) "" else "  $problems") + "\n         $calls tools, $secs s")
            questions += buildJsonObject {
                put("question", q.text); put("answer", answer); put("passed", problems.isEmpty())
                put("problems", JsonArray(problems.map(::JsonPrimitive))); put("tool_calls", calls); put("seconds", secs)
                put("prompt", if (problems.isEmpty()) "" else prompt)
            }
        }
        val checks = mutableListOf<JsonObject>()
        if (!(s.checksNeedValueFacts && !valueFacts)) {
            for (c in s.checks) {
                val passed = memory.client.db.run(c.cypher, "user_id" to user).firstOrNull()?.get("ok") == true
                out.appendLine("  [${if (passed) "PASS" else "FAIL"}] graph: ${c.description}")
                checks += buildJsonObject { put("check", c.description); put("passed", passed) }
            }
        }
        notes.forEach { out.appendLine("  [N/A ] $it") }
        return buildJsonObject {
            put("scenario", s.name); put("questions", JsonArray(questions)); put("graph_checks", JsonArray(checks))
            put("notes", JsonArray(notes.map(::JsonPrimitive)))
        }
    }

    private fun agentFor(service: RelateMemoryService, model: Model) = LlmAgent(
        name = "assistant", model = model,
        instruction = service.agentInstruction("You are a helpful assistant in an ongoing conversation with the user."),
        tools = listOf(PreloadMemoryTool()) + service.tools(), afterAgentCallbacks = listOf(service.rememberTurn),
    )

    /** One turn: the final answer and how many tools were called. */
    private suspend fun turn(runner: Runner, user: String, sessionId: String, text: String): Pair<String, Int> {
        var answer = ""
        var calls = 0
        runner.runAsync(userId = user, sessionId = sessionId, newMessage = Content(role = "user", parts = listOf(Part(text = text))))
            .collect { event ->
                calls += event.functionCalls().size
                val texts = event.content?.parts.orEmpty().filter { !it.text.isNullOrEmpty() && it.thought != true }.map { it.text!! }
                if (!event.partial && texts.isNotEmpty()) answer = texts.joinToString(" ")
            }
        return answer to calls
    }

    // An answer the agent gave earlier, saved as it was: both messages (not learned
    // from) and its trace, with the one tool call that led to it.
    private suspend fun saveEarlierAnswer(m: Memory, user: String, session: String, text: String, earlier: EarlierAnswer): String {
        val saved = m.add(listOf(ChatTurn("user", text), ChatTurn("assistant", earlier.reply)), user, session, extract = false)
        val used = earlier.usedFact?.let { (source, target) ->
            m.client.db.run(FIND_FACT, "user_id" to user, "source" to source, "target" to target).map { it["id"] as String }
        }.orEmpty()
        val call = ToolCall(earlier.tool, earlier.arguments.toString(), earlier.result, touched = earlier.touched, found = true, usedFacts = used)
        return m.recordTurn(user, session, saved.messages[0], earlier.reply, listOf(call))
    }

    private companion object {
        const val APP = "eval_adk"
    }
}

/** ADK's model, keeping each request so the prompt can be checked. */
private class RecordingModel(private val inner: Model) : Model {
    override val name: String get() = inner.name
    val requests = mutableListOf<LlmRequest>()

    override fun generateContent(request: LlmRequest, stream: Boolean): Flow<LlmResponse> {
        synchronized(requests) { requests += request }
        return inner.generateContent(request, stream)
    }
}

/** What the model was shown: the instruction (memory's block included) and every message. */
private fun promptText(request: LlmRequest): String =
    (request.config.systemInstruction?.parts.orEmpty() + request.contents.flatMap { it.parts }).mapNotNull { it.text }.joinToString("\n")

// --- the scenarios (as the phone demo's Evaluation.kt reads them) -----------------

private data class EvalQuestion(
    val text: String, val expect: List<String>, val reject: List<String>, val session: String, val expectPastTask: Boolean,
    val expectInPrompt: List<String>, val rejectInPrompt: List<String>,
)

private data class EarlierAnswer(
    val reply: String, val tool: String, val arguments: JsonObject, val result: String, val touched: List<String>,
    val usedFact: Pair<String, String>?,
)

private data class SetupStep(val session: String, val text: String, val feedback: String?, val earlier: EarlierAnswer?)

private data class EvalCheck(val description: String, val cypher: String)

private data class Scenario(
    val name: String, val setup: List<SetupStep>, val questions: List<EvalQuestion>, val checks: List<EvalCheck>,
    val checksNeedValueFacts: Boolean,
)

private fun loadScenarios(file: File): List<Scenario> = Json.parseToJsonElement(file.readText()).jsonArray.map { e ->
    val s = e.jsonObject
    Scenario(
        name = s.str("name"),
        setup = s["setup"]!!.jsonArray.map {
            val step = it.jsonObject
            SetupStep(step.str("session"), step.str("text"), step.optStr("feedback"), (step["earlier"] as? JsonObject)?.let { a ->
                val used = (a["used_fact"] as? JsonArray)?.map { v -> v.jsonPrimitive.content }
                EarlierAnswer(a.str("reply"), a.str("tool"), a["arguments"]!!.jsonObject, a.str("result"), a.strings("touched"), used?.let { u -> u[0] to u[1] })
            })
        },
        questions = s["questions"]!!.jsonArray.map {
            val q = it.jsonObject
            EvalQuestion(q.str("text"), q.strings("expect"), q.strings("reject"), q.str("session"), q["expect_past_task"]!!.jsonPrimitive.boolean,
                q.optStrings("expect_in_prompt"), q.optStrings("reject_in_prompt"))
        },
        checks = s["graph_checks"]!!.jsonArray.map { EvalCheck(it.jsonObject.str("description"), it.jsonObject.str("cypher")) },
        checksNeedValueFacts = s["checks_need_value_facts"]!!.jsonPrimitive.boolean,
    )
}

/** What is wrong with an answer and with what memory showed the agent; empty if right. */
private fun problemsIn(q: EvalQuestion, answer: String, prompt: String): List<String> {
    fun found(pattern: String, text: String) = Regex(pattern, RegexOption.IGNORE_CASE).containsMatchIn(text)
    return q.expect.filterNot { found(it, answer) }.map { "missing /$it/" } +
        q.reject.filter { found(it, answer) }.map { "has /$it/" } +
        q.expectInPrompt.filterNot { found(it, prompt) }.map { "prompt lacks /$it/" } +
        q.rejectInPrompt.filter { found(it, prompt) }.map { "prompt has /$it/" }
}

/** The current fact from one entity to another, by name ("user" is the user). */
private val FIND_FACT = """
MATCH (s:Entity {user_id: ${'$'}user_id})-[:SUBJECT_OF]->(f:Fact)-[:OBJECT]->(o:Entity {user_id: ${'$'}user_id})
WHERE toLower(s.name) = toLower(${'$'}source) AND toLower(o.name) = toLower(${'$'}target) AND f.valid_until IS NULL
RETURN f.id AS id
"""

private fun JsonObject.str(key: String) = this[key]!!.jsonPrimitive.content
private fun JsonObject.strings(key: String) = this[key]!!.jsonArray.map { it.jsonPrimitive.content }
private fun JsonObject.optStr(key: String) = (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.content
private fun JsonObject.optStrings(key: String) = (this[key] as? JsonArray)?.map { it.jsonPrimitive.content }.orEmpty()
