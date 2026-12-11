package io.github.pramodthe.relatememory.ingestion

import io.github.pramodthe.relatememory.generated.ExtractionPrompts
import io.github.pramodthe.relatememory.memory.EndedFact
import io.github.pramodthe.relatememory.memory.Entity
import io.github.pramodthe.relatememory.memory.EntitySearchResult
import io.github.pramodthe.relatememory.memory.Message
import io.github.pramodthe.relatememory.memory.Preference
import io.github.pramodthe.relatememory.memory.Relation
import io.github.pramodthe.relatememory.memory.Source
import io.github.pramodthe.relatememory.memory.ValueFact
import io.github.pramodthe.relatememory.memory.normalizeRelationType
import io.github.pramodthe.relatememory.ontology.Ontology
import io.github.pramodthe.relatememory.ontology.loadDefaultOntology
import io.github.pramodthe.relatememory.providers.ChatMessage
import io.github.pramodthe.relatememory.providers.ChatModel
import io.github.pramodthe.relatememory.providers.LLMException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.doubleOrNull
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale

// Extraction should give the same answer every time, whatever temperature the
// chat uses: it decides what is stored for good.
const val EXTRACTION_TEMPERATURE = 0.0

/** A preference as the LLM found it, before it is stored; [replaces] is the exact text it changes. */
data class ExtractedPreference(
    val category: String,
    val preference: String,
    val context: String? = null,
    val replaces: String? = null,
    val confidence: Double = 1.0,
    val evidence: String? = null,
)

/**
 * What one extraction call found.
 *
 * @property dropped Facts the ontology doesn't allow (not stored).
 * @property ended Current facts the message says ended.
 * @property values Value facts: times, dates, amounts, numbers.
 * @property unsupported What the LLM gave without words of the message that say it (not stored).
 */
data class Extraction(
    val entities: List<Entity> = emptyList(),
    val relations: List<Relation> = emptyList(),
    val preferences: List<ExtractedPreference> = emptyList(),
    val dropped: List<Relation> = emptyList(),
    val ended: List<EndedFact> = emptyList(),
    val values: List<ValueFact> = emptyList(),
    val unsupported: List<String> = emptyList(),
)

private val DAY_NAME = DateTimeFormatter.ofPattern("EEEE yyyy-MM-dd", Locale.ENGLISH)

/**
 * Extracts entities, facts and preferences from one message with one LLM call.
 *
 * @property ontology The rulebook: which entity types and facts are allowed.
 * @property valueFacts Also extract times, dates, amounts and counts (experimental, off by default).
 */
class EntityExtractor(
    private val llm: ChatModel,
    val ontology: Ontology = loadDefaultOntology(),
    val valueFacts: Boolean = false,
) {
    /**
     * Extract from [text], given a small slice of context (never the whole graph).
     *
     * @param role "user" or "assistant": whose message it is.
     * @param earlier The previous few messages; with [known] (their entities)
     *     they resolve "it" and short names.
     * @param preferences The user's current ones, so the LLM can say which one a new one replaces.
     * @param candidates Entities from any conversation whose name shares a word with [text].
     * @param facts Current facts about the entities involved, so the LLM can say which one ended.
     * @param writtenAt When the message was written, to turn "next Friday" into a date.
     * @param source The note, document or email the text is a part of (null in a chat):
     *     says what the text is and whose words they are.
     * @throws LLMException If the LLM's reply is empty twice (or the call fails).
     */
    suspend fun extract(
        text: String,
        role: String = "user",
        earlier: List<Message>? = null,
        known: List<Entity>? = null,
        preferences: List<Preference>? = null,
        candidates: List<EntitySearchResult>? = null,
        facts: List<Relation>? = null,
        writtenAt: OffsetDateTime? = null,
        source: Source? = null,
    ): Extraction {
        val prompt = buildPrompt(role, earlier, known, preferences, candidates, facts, writtenAt, source)
        val request = listOf(ChatMessage("system", prompt), ChatMessage("user", text))
        // Even "nothing found" is a JSON object, so an empty reply is a failed call
        // (some providers send one now and then): ask once more, then give up loudly,
        // so the caller can try again later instead of storing nothing.
        val reply = llm.chat(request, temperature = EXTRACTION_TEMPERATURE).ifBlank {
            llm.chat(request, temperature = EXTRACTION_TEMPERATURE)
        }
        if (reply.isBlank()) throw LLMException("the LLM sent an empty reply twice")
        // Entities memory already knows (shown to the LLM above): a fact may use
        // one without the reply listing it again.
        val knownTypes = linkedMapOf<String, String>()
        known.orEmpty().forEach { knownTypes[it.name.lowercase()] = it.type }
        candidates.orEmpty().forEach { knownTypes[it.name.lowercase()] = it.type }
        val found = parseExtraction(reply, ontology, text = text, known = knownTypes)
        // Switched off: never stored, even if the LLM gives some.
        return if (valueFacts) found else found.copy(values = emptyList())
    }

    /** The extraction prompt for one message, exactly as the Python package writes it. */
    fun buildPrompt(
        role: String = "user",
        earlier: List<Message>? = null,
        known: List<Entity>? = null,
        preferences: List<Preference>? = null,
        candidates: List<EntitySearchResult>? = null,
        facts: List<Relation>? = null,
        writtenAt: OffsetDateTime? = null,
        source: Source? = null,
    ): String = pyFormat(ExtractionPrompts.EXTRACT_PROMPT, mapOf(
        "intro" to extractionIntro(role, writtenAt?.format(DAY_NAME) ?: "an unknown date", source),
        "entity_types" to entityTypesSection(ontology),
        "values_section" to if (valueFacts) {
            pyFormat(ExtractionPrompts.VALUES_SECTION, mapOf("value_types" to valueTypesSection(ontology)))
        } else {
            ""
        },
        "values_json" to if (valueFacts) ExtractionPrompts.VALUES_JSON else "",
        "values_empty" to if (valueFacts) " \"values\": []," else "",
        "relation_types" to relationTypesSection(ontology),
        "categories" to PREFERENCE_CATEGORIES.joinToString(", "),
        "context" to contextSection(earlier.orEmpty(), known.orEmpty(), preferences, candidates, facts),
    ))
}

/**
 * Turn the LLM's JSON into objects, skipping anything malformed or not allowed.
 *
 * Takes the text from the first "{" to the last "}" (LLMs wrap JSON in fences
 * or add a sentence); returns nothing rather than crash if it isn't valid
 * JSON. Every fact is checked against the ontology; those that fail are in
 * [Extraction.dropped]. With [text], every relation, ended fact, value and
 * preference must quote the message (its "evidence" must be words of the
 * message, case, spacing and punctuation aside); what has no such quote is in
 * [Extraction.unsupported]. This catches made-up facts, not a real quote misread.
 *
 * @param reply The LLM's answer, JSON somewhere in it.
 * @param text The message the facts were extracted from; null skips the evidence check.
 * @param known Entities memory already knows, lower-case name -> type, e.g.
 *     {"tokyo": "LOCATION"}. A fact may use one of them (or "user") without
 *     the reply listing it; it is then added to the entities.
 * @return The kept entities, relations, preferences, ended facts and values,
 *     plus what was not kept. Empty if the reply has no valid JSON.
 */
fun parseExtraction(
    reply: String,
    ontology: Ontology,
    text: String? = null,
    known: Map<String, String>? = null,
): Extraction {
    val start = reply.indexOf('{')
    val end = reply.lastIndexOf('}')
    if (start == -1 || end == -1 || end < start) return Extraction()
    val data = runCatching { Json.parseToJsonElement(reply.substring(start, end + 1)) }.getOrNull() as? JsonObject
        ?: return Extraction()

    val entities = mutableListOf<Entity>()
    for (item in dicts(data["entities"])) {
        val name = text(item["name"])
        val kind = text(item["type"]).orEmpty().uppercase()
        if (name != null && ontology.entityTypes.any { it.baseType == kind }) {
            val aliases = (item["aliases"] as? JsonArray).orEmpty()
                .filter { it is JsonPrimitive && it.isString }
                .mapNotNull { text(it) }
            entities += Entity(name = name, type = kind, aliases = aliases.filter { it.lowercase() != name.lowercase() })
        }
    }

    // A relation may only connect entities this reply listed or memory already
    // knows (and the user: "user", a PERSON). The LLM often leaves out an
    // entity it already knows ("Tokyo is in Japan, not the USA" listed only
    // Japan); a known entity a fact uses is added to the entities.
    val knownTypes = mapOf("user" to "PERSON") + known.orEmpty()
    val listed = entities.map { it.name.lowercase() }.toMutableSet()
    for (item in dicts(data["relations"]) + dicts(data["values"])) {
        for (key in listOf("source", "target", "subject")) {
            val name = text(item[key]) ?: continue
            val lower = name.lowercase()
            if (lower !in listed && lower in knownTypes) {
                entities += Entity(name = name, type = knownTypes.getValue(lower))
                listed += lower
            }
        }
    }
    val typeOf = linkedMapOf<String, String>()
    entities.forEach { typeOf[it.name.lowercase()] = it.type }

    val relations = mutableListOf<Relation>()
    val dropped = mutableListOf<Relation>()
    val unsupported = mutableListOf<String>()
    for (item in dicts(data["relations"])) {
        val source = text(item["source"])
        val target = text(item["target"])
        val kind = normalizeRelationType(text(item["type"]).orEmpty())
        if (kind.isEmpty() || source == null || target == null) continue
        val sourceType = typeOf[source.lowercase()] ?: continue
        val targetType = typeOf[target.lowercase()] ?: continue
        val relation = Relation(source, kind, target, confidence = confidence(item["confidence"]), evidence = text(item["evidence"]),
            validFrom = moment(item["valid_from"]))
        if (text != null && !supportedBy(relation.evidence, text)) {
            unsupported += relation.toString()
            continue
        }
        if (ontology.permits(sourceType, kind, targetType)) relations += relation else dropped += relation
    }

    val preferences = mutableListOf<ExtractedPreference>()
    for (item in dicts(data["preferences"])) {
        val statement = text(item["preference"]) ?: continue
        val category = (text(item["category"]) ?: "other").lowercase()
        val evidence = text(item["evidence"])
        if (text != null && !supportedBy(evidence, text)) {
            unsupported += "preference: $statement"
            continue
        }
        preferences += ExtractedPreference(
            category = if (category in PREFERENCE_CATEGORIES) category else "other",
            preference = statement,
            context = text(item["context"]),
            replaces = text(item["replaces"]),
            confidence = confidence(item["confidence"]),
            evidence = evidence,
        )
    }

    val ended = mutableListOf<EndedFact>()
    for (item in dicts(data["ended"])) {
        val source = text(item["source"])
        val target = text(item["target"])
        val kind = normalizeRelationType(text(item["type"]).orEmpty())
        if (kind.isEmpty() || source == null || target == null) continue
        val fact = Relation(source, kind, target, evidence = text(item["evidence"]))
        if (text != null && !supportedBy(fact.evidence, text)) {
            unsupported += "ended: $fact"
            continue
        }
        ended += EndedFact(fact, correction = (item["correction"] as? JsonPrimitive)?.let { !it.isString && it.booleanOrNull == true } == true)
    }

    val values = mutableListOf<ValueFact>()
    for (item in dicts(data["values"])) {
        val subject = text(item["subject"]) ?: continue
        val kindName = text(item["type"]).orEmpty().uppercase()
        val definition = ontology.valueDef(kindName) ?: continue
        val subjectType = typeOf[subject.lowercase()] ?: continue
        if (!ontology.permitsValue(subjectType, kindName)) continue
        val normal = normalizeValue(definition.kind, item["value"], text(item["unit"])) ?: continue
        val fact = ValueFact(
            subject, kindName, definition.kind, normal.value, normal.text, normal.unit,
            confidence = confidence(item["confidence"]), evidence = text(item["evidence"]),
        )
        if (text != null && !supportedBy(fact.evidence, text)) {
            unsupported += "$subject $kindName ${normal.text}"
            continue
        }
        values += fact
    }
    return Extraction(entities, relations, preferences, dropped, ended, values, unsupported)
}

// Lower-case words only; an apostrophe splits a word ("Anna's" -> "anna s").
private val QUOTE_WORD = Regex("""[\p{L}\p{N}]+""")

private fun words(text: String): String = QUOTE_WORD.findAll(text.lowercase()).joinToString(" ") { it.value }

/**
 * Say whether [evidence] is words of [text], ignoring case, spacing and punctuation.
 *
 * @param evidence The quote the LLM gave, e.g. "I hate apples"; null or empty fails.
 * @param text The message, e.g. "Honestly, I HATE apples!".
 * @return True if the quote's words appear in the message, in order and next to each other.
 */
fun supportedBy(evidence: String?, text: String): Boolean {
    val quote = words(evidence.orEmpty())
    return quote.isNotEmpty() && " $quote " in " ${words(text)} "
}

/** A value read from the LLM: typed (LocalDateTime, LocalDate or Double), its normal text, its unit. */
data class NormalValue(val value: Any, val text: String, val unit: String?)

private val DATE_TIME = Regex("""^(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2}):(\d{1,2})(?::(\d{1,2}))?)?$""")
private val RANGE = Regex("""^\D*?(-?\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(-?\d+(?:\.\d+)?)""")
private val NOT_NUMBER = Regex("""[^0-9.\-]""")

/**
 * Turn an extracted value into (typed value, normal text, unit), or null if it can't be read.
 *
 * @param kind "datetime", "date", "amount" or "number".
 * @param raw The value as the LLM wrote it, e.g. "2024-03-22 16:30", "5,500", 5.
 * @param unit The unit as written, e.g. "usd" or "Engineers".
 * @return e.g. ("2024-03-22T16:30", "2024-03-22 16:30", null), (5500.0, "5500 USD", "USD"),
 *     (5.0, "5 engineer", "engineer"), and for a range (10.0, "10-12 hour", "hour").
 *     Null for an unreadable value, so a wrong value is skipped, not stored.
 */
fun normalizeValue(kind: String, raw: JsonElement?, unit: String?): NormalValue? {
    val text = when (raw) {
        null, JsonNull -> ""
        is JsonPrimitive -> raw.content.trim()
        else -> raw.toString().trim()
    }
    if (kind == "datetime" || kind == "date") {
        val cut = if ('T' in text || ':' in text) text.take(19) else text.take(10)
        val match = DATE_TIME.find(cut) ?: return null
        val (y, mo, d, h, mi, s) = match.destructured
        val time = runCatching {
            LocalDateTime.of(y.toInt(), mo.toInt(), d.toInt(), h.ifEmpty { "0" }.toInt(), mi.ifEmpty { "0" }.toInt(), s.ifEmpty { "0" }.toInt())
        }.getOrNull() ?: return null
        if (kind == "date") return NormalValue(time.toLocalDate(), time.toLocalDate().toString(), null)
        return NormalValue(time, time.format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm")), null)
    }
    // A range stays one value, as said ("10-12 hours" is not 10, then 12):
    // the typed value is its low end, the text keeps both ends.
    val clean = text.replace(",", "")
    val span = RANGE.find(clean)
    val number = (if (span != null) span.groupValues[1] else clean.replace(NOT_NUMBER, "")).toDoubleOrNull() ?: return null
    val shown = if (span != null) "${pyG(number)}-${pyG(span.groupValues[2].toDouble())}" else pyG(number)
    if (kind == "amount") {
        val code = unit.orEmpty().trim().uppercase().ifEmpty { null }
        return NormalValue(number, if (code != null) "$shown $code" else shown, code)
    }
    val label = singular(unit.orEmpty().trim().lowercase()).ifEmpty { null }
    return NormalValue(number, if (label != null) "$shown $label" else shown, label)
}

/** Python's `f"{x:g}"`: 6 significant digits, no trailing zeros, exponent for very large or small. */
internal fun pyG(x: Double): String {
    if (x == 0.0) return if (1.0 / x < 0) "-0" else "0"
    val rounded = java.math.BigDecimal(x).round(java.math.MathContext(6, java.math.RoundingMode.HALF_EVEN))
    val exp = rounded.precision() - rounded.scale() - 1
    return if (exp < -4 || exp >= 6) {
        val mantissa = rounded.movePointLeft(exp).stripTrailingZeros().toPlainString()
        "${mantissa}e${if (exp < 0) "-" else "+"}${Math.abs(exp).toString().padStart(2, '0')}"
    } else {
        rounded.stripTrailingZeros().toPlainString()
    }
}

/** Make a unit singular, so "engineers" and "engineer" are the same unit ("ms", "class" stay). */
private fun singular(word: String): String = when {
    word.length > 3 && word.endsWith("ies") -> word.dropLast(3) + "y"
    word.length > 3 && word.endsWith("s") && !word.endsWith("ss") -> word.dropLast(1)
    else -> word
}

private fun dicts(value: JsonElement?): List<JsonObject> = (value as? JsonArray).orEmpty().filterIsInstance<JsonObject>()

/** A trimmed string, or null for missing / null / "null" / empty. */
private fun text(value: JsonElement?): String? {
    val raw = when (value) {
        null, JsonNull -> return null
        is JsonPrimitive -> if (value.isString) value.content else pyStr(value)
        else -> value.toString()
    }
    val trimmed = raw.trim()
    return if (trimmed.isEmpty() || trimmed.lowercase() == "null") null else trimmed
}

// How Python's str() writes a JSON number or boolean.
private fun pyStr(value: JsonPrimitive): String = when (value.booleanOrNull) {
    true -> "True"
    false -> "False"
    null -> value.content
}

/**
 * A fact's start the extraction gives ("2027-01-09", or a full ISO time), in UTC; null if none or unreadable. It is the
 * start the message itself says ("From 9 January my address will be ..."), not the message's date.
 */
private fun moment(value: JsonElement?): java.time.OffsetDateTime? {
    val t = text(value) ?: return null
    return runCatching { java.time.OffsetDateTime.parse(t.replace("Z", "+00:00")) }.getOrNull()
        ?: runCatching { java.time.LocalDateTime.parse(t).atOffset(java.time.ZoneOffset.UTC) }.getOrNull()
        ?: runCatching { java.time.LocalDate.parse(t).atStartOfDay().atOffset(java.time.ZoneOffset.UTC) }.getOrNull()
}

private fun confidence(value: JsonElement?): Double {
    val number = when (value) {
        is JsonPrimitive -> if (value.isString) {
            value.content.trim().toDoubleOrNull()
        } else {
            value.booleanOrNull?.let { if (it) 1.0 else 0.0 } ?: value.doubleOrNull
        }
        else -> null
    } ?: return 1.0
    return number.coerceIn(0.0, 1.0)
}
