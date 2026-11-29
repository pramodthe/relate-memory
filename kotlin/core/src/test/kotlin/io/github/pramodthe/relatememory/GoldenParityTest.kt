package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.agent.systemPrompt
import io.github.pramodthe.relatememory.agent.whoSaid
import io.github.pramodthe.relatememory.memory.splitIntoParts
import io.github.pramodthe.relatememory.memory.sourceLabel
import io.github.pramodthe.relatememory.memory.Source
import io.github.pramodthe.relatememory.ingestion.EntityExtractor
import io.github.pramodthe.relatememory.ingestion.Extraction
import io.github.pramodthe.relatememory.ingestion.entityTypesSection
import io.github.pramodthe.relatememory.ingestion.normalizeValue
import io.github.pramodthe.relatememory.ingestion.parseExtraction
import io.github.pramodthe.relatememory.ingestion.relationTypesSection
import io.github.pramodthe.relatememory.ingestion.supportedBy
import io.github.pramodthe.relatememory.ingestion.valueTypesSection
import io.github.pramodthe.relatememory.memory.Candidate
import io.github.pramodthe.relatememory.memory.Entity
import io.github.pramodthe.relatememory.memory.EntitySearchResult
import io.github.pramodthe.relatememory.memory.Message
import io.github.pramodthe.relatememory.memory.PastTask
import io.github.pramodthe.relatememory.memory.Preference
import io.github.pramodthe.relatememory.memory.Relation
import io.github.pramodthe.relatememory.memory.SearchMode
import io.github.pramodthe.relatememory.memory.ToolCallRecord
import io.github.pramodthe.relatememory.memory.Trace
import io.github.pramodthe.relatememory.memory.EntityMatch
import io.github.pramodthe.relatememory.memory.containsWords
import io.github.pramodthe.relatememory.memory.judgeAlias
import io.github.pramodthe.relatememory.memory.judgeRole
import io.github.pramodthe.relatememory.memory.keepOnSame
import io.github.pramodthe.relatememory.memory.searchWords
import io.github.pramodthe.relatememory.memory.decide
import io.github.pramodthe.relatememory.memory.formatCall
import io.github.pramodthe.relatememory.memory.messageLine
import io.github.pramodthe.relatememory.memory.nameWords
import io.github.pramodthe.relatememory.memory.normalizeRelationType
import io.github.pramodthe.relatememory.memory.numbersIn
import io.github.pramodthe.relatememory.memory.outOfDateNote
import io.github.pramodthe.relatememory.memory.pastTasksBlock
import io.github.pramodthe.relatememory.memory.preferencesBlock
import io.github.pramodthe.relatememory.memory.rankCandidates
import io.github.pramodthe.relatememory.memory.shorten
import io.github.pramodthe.relatememory.memory.timeAgo
import io.github.pramodthe.relatememory.ontology.loadDefaultOntology
import io.github.pramodthe.relatememory.providers.ApproxTokenCounter
import io.github.pramodthe.relatememory.text.hasWord
import io.github.pramodthe.relatememory.text.splitIntoChunks
import io.github.pramodthe.relatememory.text.words
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import kotlinx.serialization.json.int
import kotlinx.serialization.json.longOrNull
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * The Kotlin port gives the same output as the Python package for the same input.
 *
 * kotlin/scripts/make_golden.py runs the Python code on fixed inputs and saves
 * the results in golden.json; each test here runs the Kotlin code on the same
 * inputs and compares.
 */
class GoldenParityTest {
    private val golden: JsonObject = Json.parseToJsonElement(
        javaClass.getResourceAsStream("/golden.json")!!.bufferedReader().readText(),
    ).jsonObject
    private val ontology = loadDefaultOntology()
    private val utc = ZoneOffset.UTC
    private val now = OffsetDateTime.of(2026, 11, 28, 12, 0, 0, 0, utc)

    private fun cases(key: String): List<JsonArray> = golden[key]!!.jsonArray.map { it.jsonArray }
    private fun JsonElement.str(): String? = (this as? JsonPrimitive)?.contentOrNull
    private fun JsonElement.strings(): List<String> = jsonArray.map { it.jsonPrimitive.content }

    /** Plain values for comparing: numbers as Double, so 5500 equals 5500.0. */
    private fun plain(e: JsonElement): Any? = when (e) {
        is JsonNull -> null
        is JsonArray -> e.map(::plain)
        is JsonObject -> e.mapValues { plain(it.value) }
        is JsonPrimitive -> when {
            e.isString -> e.content
            e.booleanOrNull != null -> e.booleanOrNull
            else -> e.doubleOrNull
        }
    }

    @Test
    fun chunks() = cases("chunks").forEach { (text, expected) ->
        assertEquals(expected.strings(), splitIntoChunks(text.str()!!), "text: ${text.str()}")
    }

    @Test
    fun ranking() {
        val rank = golden["rank"]!!.jsonObject
        val rows = rank["rows"]!!.jsonArray.map { it.jsonObject }.map {
            Candidate(it["id"]!!.str()!!, it["whole_score"]!!.jsonPrimitive.doubleOrNull!!, it["chunk_score"]!!.jsonPrimitive.doubleOrNull)
        }
        for ((mode, expected) in rank["results"]!!.jsonObject) {
            val got = rankCandidates(rows, SearchMode.valueOf(mode.uppercase()), 0.5).map { listOf(it.first, it.second) }
            assertEquals(plain(expected), got, "mode $mode")
        }
    }

    @Test
    fun values() = cases("normalize_value").forEach { (kind, raw, unit, expected) ->
        val got = normalizeValue(kind.str()!!, raw, unit.str())?.let {
            val value = when (val v = it.value) {
                is LocalDateTime -> v.format(DateTimeFormatter.ISO_LOCAL_DATE_TIME)
                is LocalDate -> v.toString()
                else -> v
            }
            listOf(value, it.text, it.unit)
        }
        assertEquals(plain(expected), got, "value: $kind $raw $unit")
    }

    @Test
    fun quotes() = cases("supported_by").forEach { (quote, text, ok) ->
        assertEquals(ok.jsonPrimitive.booleanOrNull, supportedBy(quote.str(), text.str()!!), "quote: $quote in $text")
    }

    private fun summary(found: Extraction): Any? = mapOf(
        "entities" to found.entities.map { listOf(it.name, it.type, it.aliases) },
        "relations" to found.relations.map { listOf(it.toString(), it.confidence, it.evidence) },
        "preferences" to found.preferences.map { listOf(it.category, it.preference, it.context, it.replaces, it.confidence, it.evidence) },
        "dropped" to found.dropped.map { it.toString() },
        "ended" to found.ended.map { listOf(it.fact.toString(), it.correction) },
        "values" to found.values.map { listOf(it.source, it.type, it.kind, it.value.toString(), it.valueText, it.unit) },
        "unsupported" to found.unsupported,
    )

    @Test
    fun parsing() {
        val known = mapOf("tokyo" to "LOCATION", "anna" to "PERSON")
        cases("parse").forEach { (reply, text, expected) ->
            val found = parseExtraction(reply.str()!!, ontology, text = text.str(), known = known)
            assertEquals(plain(expected), plain(json(summary(found))), "reply: ${reply.str()}")
        }
        val reply = cases("parse")[3][0].str()!!
        assertEquals(plain(golden["parse_no_text"]!!), plain(json(summary(parseExtraction(reply, ontology)))))
    }

    @Test
    fun extractionPrompts() = runBlocking {
        val expected = golden["extract_prompts"]!!.strings()
        val earlier = listOf(
            Message("m1", "user", "We stayed at the Granvia last time.", 0, now.minusDays(1)),
            Message("m2", "assistant", "Hotel Granvia is near Kyoto Station.", 1, now),
        )
        val known = listOf(Entity("Hotel Granvia", "LOCATION"), Entity("Kyoto Station", "LOCATION"))
        val preferences = listOf(Preference("p1", "food", "loves apples"), Preference("p2", "budget", "about \$150 a night", "in Kyoto"))
        val candidates = listOf(
            EntitySearchResult("Hotel Granvia", "LOCATION", listOf("Anna RECOMMENDED Hotel Granvia"), 1.0),
            EntitySearchResult("Anna", "PERSON", listOf("Anna SIBLING_OF user", "Anna RECOMMENDED Hotel Granvia"), 0.5),
            EntitySearchResult("Kyoto", "LOCATION", emptyList(), 0.2),
        )
        val facts = listOf(Relation("Anna", "RECOMMENDED", "Hotel Granvia"), Relation("user", "RESIDES_AT", "Tokyo"))
        val off = EntityExtractor(ScriptedLLM(), ontology, valueFacts = false)
        val on = EntityExtractor(ScriptedLLM(), ontology, valueFacts = true)
        assertEquals(expected[0], off.buildPrompt())
        assertEquals(expected[1], off.buildPrompt(
            role = "assistant", earlier = earlier, known = known, candidates = candidates,
            writtenAt = OffsetDateTime.of(2024, 3, 15, 9, 0, 0, 0, utc),
        ))
        assertEquals(expected[2], on.buildPrompt(
            earlier = earlier, known = emptyList(), preferences = preferences, candidates = candidates, facts = facts,
            writtenAt = OffsetDateTime.of(2024, 3, 16, 9, 0, 0, 0, utc),
        ))
        // A part of the user's own note, and of someone else's email.
        assertEquals(expected[3], off.buildPrompt(
            source = Source("note-1", "alice", "note", title = "Kyoto trip"),
            writtenAt = OffsetDateTime.of(2024, 3, 17, 9, 0, 0, 0, utc),
        ))
        assertEquals(expected[4], off.buildPrompt(role = "source", source = Source("mail-1", "alice", "email", author = "Anna")))
        val sections = golden["sections"]!!.strings()
        assertEquals(sections, listOf(entityTypesSection(ontology), relationTypesSection(ontology), valueTypesSection(ontology)))
    }

    @Test
    fun sources() {
        cases("split_into_parts").forEach { (text, n, expected) ->
            assertEquals(expected.strings(), splitIntoParts(text.str()!!, n.jsonPrimitive.int), text.str())
        }
        cases("source_labels").forEach { (kind, title, author, expected) ->
            assertEquals(expected.str(), sourceLabel(kind.str()!!, title.str(), author.str()))
        }
        cases("who_said").forEach { (user, assistant, support, expected) ->
            val relation = Relation(
                "A", "KNOWS", "B", support = support.jsonPrimitive.long,
                userSupport = user.jsonPrimitive.long, assistantSupport = assistant.jsonPrimitive.long,
            )
            assertEquals(expected.str(), whoSaid(relation))
        }
    }

    @Test
    fun agentSystemPrompt() {
        val today = OffsetDateTime.of(2024, 3, 15, 9, 5, 0, 0, utc)
        assertEquals(golden["system_prompt"]!!.str(), systemPrompt(today, "<ctx/>", useTools = true))
    }

    @Test
    fun timesAndLines() {
        cases("time_ago").forEach { (seconds, expected) ->
            assertEquals(expected.str(), timeAgo(now.minusSeconds(seconds.jsonPrimitive.longOrNull!!), now), "seconds $seconds")
        }
        assertEquals(golden["time_ago_none"]!!.str(), timeAgo(null, now))
        val message = Message("m", "user", "Hello there", 3, OffsetDateTime.of(2024, 3, 1, 8, 7, 0, 0, utc))
        assertEquals(golden["line"]!!.str(), messageLine(message, now))
    }

    @Test
    fun pastTasks() {
        val calls = listOf(
            ToolCallRecord(
                "find_entities",
                json(mapOf("query" to "hotel", "n" to 3, "deep" to true, "x" to null, "names" to listOf("a", "é"))) as JsonObject,
                "Hotel Granvia (location):   Anna RECOMMENDED Hotel Granvia\n" + "word ".repeat(40), found = true, useful = true,
            ),
            ToolCallRecord("summarize_conversation", JsonObject(emptyMap()), "short", found = true, useful = true),
        )
        assertEquals(golden["format_call"]!!.strings(), calls.map(::formatCall))
        val past = listOf(
            PastTask(Trace("t1", "s1", "  Which hotel did my sister suggest? ", "Anna suggested ".repeat(30), true, 1,
                completedAt = OffsetDateTime.of(2024, 3, 2, 0, 0, 0, 0, utc), score = 0.87654, feedback = "up"), calls),
            PastTask(Trace("t2", "s2", "Where do I live?", "Tokyo.", true, 1, score = 0.8), calls.take(1)),
            PastTask(Trace("t3", "s3", "Imported question", "Yes.", true, 1, score = 0.81,
                completedAt = OffsetDateTime.of(2026, 1, 5, 0, 0, 0, 0, utc),
                askedAt = OffsetDateTime.of(2023, 7, 9, 0, 0, 0, 0, utc)), calls.take(1)),
        )
        assertEquals(golden["past_tasks_block"]!!.str(), pastTasksBlock(past))
        cases("shorten").forEach { (text, n, expected) ->
            assertEquals(expected.str(), shorten(text.str()!!, n.jsonPrimitive.longOrNull!!.toInt()))
        }
    }

    @Test
    fun preferencesAndNotes() {
        val block = preferencesBlock(listOf(
            Preference("p1", "food", "dislikes apples", validFrom = OffsetDateTime.of(2024, 1, 2, 3, 4, 0, 0, utc)),
            Preference("p2", "budget", "about \$150 a night", "in Kyoto"),
        ))
        assertEquals(golden["preferences_block"]!!.str(), block)
        cases("numbers").forEach { (a, b, expected) -> assertEquals(expected.strings(), numbersIn(a.str(), b.str())) }
        val note = outOfDateNote(listOf(
            Relation("Tokyo", "LOCATED_IN", "USA", ended = "corrected", replacedBy = "Tokyo LOCATED_IN Japan"),
            Relation("Ben", "WORKS_AT", "Acme", ended = "changed"),
        ))
        assertEquals(golden["out_of_date_note"]!!.str(), note)
    }

    @Test
    fun tokens() {
        val counter = ApproxTokenCounter()
        cases("tokens").forEach { (text, n, count, kept) ->
            val t = text.str()!!
            assertEquals(count.jsonPrimitive.longOrNull!!.toInt(), counter.count(t))
            assertEquals(kept.str(), counter.keepLast(t, n.jsonPrimitive.longOrNull!!.toInt()))
        }
    }

    @Test
    fun namesAndRelationTypes() {
        cases("names").forEach { (a, b, words, contains, merge, flag) ->
            assertEquals(words.strings(), nameWords(a.str()!!))
            assertEquals(contains.jsonPrimitive.booleanOrNull, containsWords(a.str()!!, b.str()!!))
            assertEquals(merge.str(), decide(a.str()!!, b.str()!!, 2))
            assertEquals(flag.str(), decide(a.str()!!, b.str()!!, 1))
        }
        cases("relation_types").forEach { (name, expected) -> assertEquals(expected.str(), normalizeRelationType(name.str()!!)) }
    }

    @Test
    fun wordsInAnyLanguage() {
        cases("words").forEach { (text, expected) -> assertEquals(expected.strings(), words(text.str()!!), text.str()) }
        cases("search_words").forEach { (text, expected) -> assertEquals(expected.strings(), searchWords(text.str()!!), text.str()) }
        cases("has_word").forEach { (text, phrase, expected) ->
            assertEquals(expected.jsonPrimitive.booleanOrNull, hasWord(text.str()!!, phrase.str()!!), "${text.str()} / ${phrase.str()}")
        }
    }

    @Test
    @Suppress("UNCHECKED_CAST")
    fun roleWordAndAliasJudging() {
        fun matches(ms: List<EntityMatch>) = ms.map { listOf(it.action, it.kept, it.other, it.shared) }
        cases("judge_role").forEach { (row, expected) ->
            assertEquals(plain(expected), matches(judgeRole(plain(row) as Map<String, Any?>)))
        }
        cases("keep_on_same").forEach { (a, b, expected) ->
            assertEquals(expected.jsonPrimitive.booleanOrNull, keepOnSame(a.str()!!, b.str()!!), "${a.str()} / ${b.str()}")
        }
        cases("judge_alias").forEach { (row, expected) ->
            assertEquals(plain(expected), judgeAlias(plain(row) as Map<String, Any?>)?.let { matches(listOf(it))[0] })
        }
    }
}

private operator fun <T> List<T>.component6(): T = this[5]
