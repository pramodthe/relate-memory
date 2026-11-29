package io.github.pramodthe.relatememory.demo

import android.content.Context
import io.github.pramodthe.relatememory.agent.Turn
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import java.io.File

/*
 * The memory evaluation (the same scenarios as the Python package's evals/run.py),
 * run inside the app like real chats.
 *
 * Each scenario is a short story told to the agent (its setup messages), then
 * questions whose answers must match patterns ("japan", not "usa"), then checks
 * of what was stored in the graph. Each scenario has its own user, so they
 * never see each other's memories. assets/scenarios.json comes from
 * evals/export_scenarios.py.
 */

/** One question, with the patterns its answer must and must not match (regular expressions, any case). */
data class EvalQuestion(
    val text: String,
    val expect: List<String>,
    val reject: List<String>,
    /** "new" for a new chat, or the label of a setup chat, e.g. "s1". */
    val session: String,
    /** The prompt must show a similar past task (reasoning memory reused). */
    val expectPastTask: Boolean,
    /** Patterns the agent's prompt (what memory showed it) must / must not contain. */
    val expectInPrompt: List<String> = emptyList(),
    val rejectInPrompt: List<String> = emptyList(),
)

/**
 * An answer the agent gave earlier, saved as it was (with its trace) instead of
 * asking the agent: to test what memory does with, e.g., a wrong answer you 👎.
 *
 * @property usedFact (subject, object) names of a stored fact the answer relied on, e.g. ("user", "Acme").
 */
data class EarlierAnswer(
    val reply: String,
    val tool: String,
    val arguments: JsonObject,
    val result: String,
    val touched: List<String>,
    val usedFact: Pair<String, String>? = null,
)

/** One setup message: said in chat [session] (e.g. "s1"), then optionally 👍 "up" / 👎 "down" on its answer. */
data class SetupStep(val session: String, val text: String, val feedback: String? = null, val earlier: EarlierAnswer? = null)

/** One check of what was stored: Cypher with \$user_id that returns `ok`. */
data class EvalCheck(val description: String, val cypher: String)

/** One scenario: what it tests, the setup messages (chat label, text), the questions and the graph checks. */
data class Scenario(
    val name: String,
    val tests: String,
    val setup: List<SetupStep>,
    val questions: List<EvalQuestion>,
    val checks: List<EvalCheck>,
    /** The checks need value facts (times, counts), which are off by default: they are skipped. */
    val checksNeedValueFacts: Boolean,
) {
    /** This scenario's own user, e.g. "eval_correction". */
    val userId: String get() = EVAL_PREFIX + name

    /** The chat for a label: a setup chat ("s1") or a question's own new chat ("q3"). */
    fun sessionId(label: String) = "$userId-$label"

    /** The chat where question [index] is asked. */
    fun questionSession(index: Int) = sessionId(questions[index].session.takeIf { it != "new" } ?: "q$index")
}

/** Users whose id starts with this are evaluation users. */
const val EVAL_PREFIX = "eval_"

/** The scenario name of an evaluation user ("eval_correction" -> "correction"), or null for a real user. */
fun scenarioOf(userId: String): String? = userId.removePrefix(EVAL_PREFIX).takeIf { userId.startsWith(EVAL_PREFIX) }

/** One question's result: the answer and what was wrong with it (empty = right). */
data class QuestionResult(
    val text: String,
    val sessionId: String,
    val answer: String,
    val problems: List<String>,
    val traceId: String? = null,
    val seconds: Double? = null,
    val toolCalls: Int = 0,
    /** The full trace (prompt included), only for answers given since the app started. */
    val trace: TurnTrace? = null,
) {
    val passed: Boolean get() = problems.isEmpty()
}

/** One graph check: passed true/false, or null when skipped (value facts are off). */
data class CheckResult(val description: String, val passed: Boolean?)

/** What one scenario's last run gave. */
data class ScenarioResult(
    val status: String = "not run yet",
    val questions: List<QuestionResult> = emptyList(),
    val checks: List<CheckResult> = emptyList(),
    /** Minutes it took; null while running or never run. */
    val minutes: Double? = null,
)

/** The Eval tab's state. */
data class EvalState(
    val scenarios: List<Scenario> = emptyList(),
    val results: Map<String, ScenarioResult> = emptyMap(),
    /** The scenario being run now; null when nothing runs. */
    val running: String? = null,
) {
    /** "17/18 answers right · 10/10 graph checks", over the scenarios run so far. */
    val summary: String get() {
        val answers = results.values.flatMap { it.questions }
        val checks = results.values.flatMap { it.checks }.filter { it.passed != null }
        val questions = scenarios.sumOf { it.questions.size }
        if (answers.isEmpty()) return "${scenarios.size} scenarios · $questions questions · ${scenarios.sumOf { it.checks.size }} graph checks"
        return "${answers.count { it.passed }}/${answers.size} answers right · ${checks.count { it.passed == true }}/${checks.size} graph checks"
    }

    /** The result of a question asked in [sessionId], to mark its answer in the chat; null if none. */
    fun resultFor(sessionId: String, question: String?): QuestionResult? =
        results.values.asSequence().flatMap { it.questions }.firstOrNull { it.sessionId == sessionId && it.text == question }
}

/** Read the scenarios from the app's assets. */
fun loadScenarios(context: Context): List<Scenario> =
    Json.parseToJsonElement(context.assets.open("scenarios.json").bufferedReader().readText()).jsonArray.map { e ->
        val s = e.jsonObject
        Scenario(
            name = s.str("name"),
            tests = s.str("tests"),
            setup = s["setup"]!!.jsonArray.map {
                val step = it.jsonObject
                SetupStep(step.str("session"), step.str("text"), step.optStr("feedback"), (step["earlier"] as? JsonObject)?.let { e ->
                    val used = (e["used_fact"] as? JsonArray)?.map { v -> v.jsonPrimitive.content }
                    EarlierAnswer(e.str("reply"), e.str("tool"), e["arguments"]!!.jsonObject, e.str("result"), e.strings("touched"),
                        used?.let { u -> u[0] to u[1] })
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

/**
 * Return what is wrong with an answer, as the Mac's evaluation checks it: a
 * pattern it must have and doesn't ("missing /japan/"), one it must not have
 * ("has /usa/"); and in what memory showed the agent (its prompt), a past task
 * that should be there and isn't, or something that must not be there
 * ("prompt has /okura/": a 👎 answer shown again).
 *
 * @return The problems; empty if the answer is right.
 */
fun problemsIn(question: EvalQuestion, turn: Turn): List<String> {
    fun found(pattern: String, text: String) = Regex(pattern, RegexOption.IGNORE_CASE).containsMatchIn(text)
    val prompt = turn.messagesSent.firstOrNull { it.role == "system" }?.content.orEmpty()
    return question.expect.filterNot { found(it, turn.reply) }.map { "missing /$it/" } +
        question.reject.filter { found(it, turn.reply) }.map { "has /$it/" } +
        (if (question.expectPastTask && "</similar_past_tasks>" !in prompt) listOf("no similar past task in the prompt") else emptyList()) +
        question.expectInPrompt.filterNot { found(it, prompt) }.map { "prompt lacks /$it/" } +
        question.rejectInPrompt.filter { found(it, prompt) }.map { "prompt has /$it/" }
}

/** The current fact from one entity to another, by name ("user" is the user), for an earlier answer's usedFact. */
val FIND_FACT = """
MATCH (s:Entity {user_id: ${'$'}user_id})-[:SUBJECT_OF]->(f:Fact)-[:OBJECT]->(o:Entity {user_id: ${'$'}user_id})
WHERE toLower(s.name) = toLower(${'$'}source) AND toLower(o.name) = toLower(${'$'}target) AND f.valid_until IS NULL
RETURN f.id AS id
"""

// --- saved results (files/eval_results.json), so they survive a restart ---------

fun saveResults(file: File, results: Map<String, ScenarioResult>) {
    val json = buildJsonObject {
        for ((name, r) in results) put(name, buildJsonObject {
            put("status", r.status)
            put("minutes", r.minutes?.let { JsonPrimitive(it) } ?: JsonNull)
            put("questions", JsonArray(r.questions.map { q ->
                buildJsonObject {
                    put("question", q.text); put("session", q.sessionId); put("answer", q.answer)
                    put("problems", JsonArray(q.problems.map { JsonPrimitive(it) }))
                    put("trace_id", q.traceId?.let { JsonPrimitive(it) } ?: JsonNull)
                    put("seconds", q.seconds?.let { JsonPrimitive(it) } ?: JsonNull)
                    put("tool_calls", q.toolCalls)
                }
            }))
            put("checks", JsonArray(r.checks.map { c ->
                buildJsonObject { put("check", c.description); put("passed", c.passed?.let { JsonPrimitive(it) } ?: JsonNull) }
            }))
        })
    }
    file.writeText(json.toString())
}

fun loadResults(file: File): Map<String, ScenarioResult> = runCatching {
    Json.parseToJsonElement(file.readText()).jsonObject.mapValues { (_, v) ->
        val r = v.jsonObject
        ScenarioResult(
            status = r.str("status"),
            minutes = (r["minutes"] as? JsonPrimitive)?.doubleOrNull,
            questions = r["questions"]!!.jsonArray.map {
                val q = it.jsonObject
                QuestionResult(
                    q.str("question"), q.str("session"), q.str("answer"), q.strings("problems"),
                    traceId = (q["trace_id"] as? JsonPrimitive)?.contentOrNull,
                    seconds = (q["seconds"] as? JsonPrimitive)?.doubleOrNull,
                    toolCalls = (q["tool_calls"] as? JsonPrimitive)?.intOrNull ?: 0,
                )
            },
            checks = r["checks"]!!.jsonArray.map {
                val c = it.jsonObject
                CheckResult(c.str("check"), (c["passed"] as? JsonPrimitive)?.booleanOrNull)
            },
        )
    }
}.getOrDefault(emptyMap())

private fun JsonObject.str(key: String) = this[key]!!.jsonPrimitive.content
private fun JsonObject.strings(key: String) = this[key]!!.jsonArray.map { it.jsonPrimitive.content }
private fun JsonObject.optStr(key: String) = (this[key] as? JsonPrimitive)?.contentOrNull
private fun JsonObject.optStrings(key: String) = (this[key] as? JsonArray)?.map { it.jsonPrimitive.content }.orEmpty()
