package io.github.pramodthe.relatememory.ingestion

import io.github.pramodthe.relatememory.generated.ExtractionPrompts
import io.github.pramodthe.relatememory.memory.Entity
import io.github.pramodthe.relatememory.memory.EntitySearchResult
import io.github.pramodthe.relatememory.memory.Message
import io.github.pramodthe.relatememory.memory.Preference
import io.github.pramodthe.relatememory.memory.Relation
import io.github.pramodthe.relatememory.memory.Source
import io.github.pramodthe.relatememory.ontology.Ontology

/** The preference categories the extraction may use, e.g. "food". */
val PREFERENCE_CATEGORIES: List<String> = ExtractionPrompts.PREFERENCE_CATEGORIES

/**
 * Fill a template the way Python's `str.format` does with names: `{name}`
 * becomes its value, `{{` and `}}` become `{` and `}`.
 *
 * The prompts are shared with the Python package, which writes them as
 * `str.format` templates.
 *
 * @throws IllegalArgumentException If the template names a value that isn't given.
 */
/**
 * The first lines of the extraction prompt: what the text is and who wrote it.
 *
 * @param role The message's role: "user" or "assistant" in a chat.
 * @param writtenOn When it was written, e.g. "Monday 2026-09-14" or "an unknown date".
 * @param source The source the text is a part of; null for a chat message.
 * @return The intro for a chat message, a part of the user's own source, or a part of
 *     someone else's source (whose words are theirs, not the user's).
 */
internal fun extractionIntro(role: String, writtenOn: String, source: Source? = null): String {
    if (source == null) return pyFormat(ExtractionPrompts.CHAT_INTRO, mapOf("role" to role, "written_on" to writtenOn))
    val title = if (source.title != null) " \"${source.title}\"" else ""
    return if (source.author == null) {
        pyFormat(ExtractionPrompts.USER_SOURCE_INTRO, mapOf("kind" to source.kind, "title" to title, "written_on" to writtenOn))
    } else {
        pyFormat(
            ExtractionPrompts.OTHER_SOURCE_INTRO,
            mapOf("kind" to source.kind, "title" to title, "author" to source.author, "written_on" to writtenOn),
        )
    }
}

internal fun pyFormat(template: String, values: Map<String, String>): String {
    val out = StringBuilder(template.length)
    var i = 0
    while (i < template.length) {
        val ch = template[i]
        when {
            ch == '{' && template.startsWith("{{", i) -> { out.append('{'); i += 2 }
            ch == '}' && template.startsWith("}}", i) -> { out.append('}'); i += 2 }
            ch == '{' -> {
                val end = template.indexOf('}', i)
                require(end > i) { "unclosed { in template at $i" }
                val name = template.substring(i + 1, end)
                out.append(values[name] ?: throw IllegalArgumentException("no value for {$name}"))
                i = end + 1
            }
            else -> { out.append(ch); i++ }
        }
    }
    return out.toString()
}

private val SPACES = Regex("""\s+""")
private fun oneLine(text: String) = text.trim().split(SPACES).filter { it.isNotEmpty() }.joinToString(" ")

/**
 * Return the context part of the extraction prompt, "" if there is none.
 *
 * In order, each only when there is any: earlier messages and their
 * entities, entities from memory the message might mean, the current facts
 * about them (so the LLM can say which one ended), and the user's current preferences.
 *
 * @param earlier The previous few messages, to understand "it" or "there".
 * @param known The entities of the recent messages, to reuse their exact names.
 * @param candidates Entities from any conversation that share a word with the message.
 */
fun contextSection(
    earlier: List<Message>,
    known: List<Entity>,
    preferences: List<Preference>? = null,
    candidates: List<EntitySearchResult>? = null,
    facts: List<Relation>? = null,
): String {
    val parts = mutableListOf<String>()
    if (earlier.isNotEmpty()) {
        parts += pyFormat(ExtractionPrompts.EARLIER_TEMPLATE, mapOf(
            "earlier" to earlier.joinToString("\n") { "${it.role}: ${it.content}" },
            "known" to known.joinToString("\n") { "- ${it.name} (${it.type})" }.ifEmpty { "(none)" },
        ))
    }
    // Skip candidates already listed above, so no name appears twice.
    val shown = if (earlier.isNotEmpty()) known.map { it.name.lowercase() }.toSet() else emptySet()
    val shownCandidates = candidates.orEmpty().filter { it.name.lowercase() !in shown }
    if (shownCandidates.isNotEmpty()) {
        parts += pyFormat(ExtractionPrompts.CANDIDATES_TEMPLATE, mapOf(
            "candidates" to shownCandidates.joinToString("\n") { c ->
                "- ${c.name} (${c.type})" + (if (c.facts.isNotEmpty()) ": ${c.facts.joinToString("; ")}" else "")
            },
        ))
    }
    if (!facts.isNullOrEmpty()) {
        parts += pyFormat(ExtractionPrompts.FACTS_TEMPLATE, mapOf("facts" to facts.joinToString("\n") { "- $it" }))
    }
    if (!preferences.isNullOrEmpty()) {
        parts += pyFormat(ExtractionPrompts.PREFERENCES_TEMPLATE, mapOf(
            "preferences" to preferences.joinToString("\n") { "- [${it.category}] ${it.preference}" },
        ))
    }
    return parts.joinToString("")
}

/** Write the ontology's entity types as prompt lines, e.g. "- PERSON: A human individual...". */
fun entityTypesSection(ontology: Ontology): String =
    ontology.entityTypes.joinToString("\n") { "- ${it.baseType}: ${oneLine(it.description)}" }

/** Write the ontology's value types as prompt lines, e.g. "  - SCHEDULED_AT: EVENT -> datetime. When ...". */
fun valueTypesSection(ontology: Ontology): String = ontology.values.joinToString("\n") { v ->
    "  - ${v.type}: ${v.subjects.joinToString(" | ") { ontology.baseTypeOf(it) ?: it }} -> ${v.kind}. ${v.description}"
}

/** Write the ontology's relations as prompt lines, one per relation type, rules grouped. */
fun relationTypesSection(ontology: Ontology): String = ontology.relationshipTypes().joinToString("\n") { type ->
    val rules = ontology.relationships.filter { it.type == type }
    val sources = rules.map { ontology.baseTypeOf(it.source) }.distinct().joinToString(" | ")
    val targets = rules.map { ontology.baseTypeOf(it.target) }.distinct().joinToString(" | ")
    "  - $type: $sources -> $targets. ${rules[0].description}"
}
