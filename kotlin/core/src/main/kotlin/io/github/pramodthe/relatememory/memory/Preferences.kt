package io.github.pramodthe.relatememory.memory

import io.github.pramodthe.relatememory.generated.PreferencesCypher as Cypher
import io.github.pramodthe.relatememory.graph.Database
import io.github.pramodthe.relatememory.providers.Embedder
import java.time.OffsetDateTime
import java.time.format.DateTimeFormatter

// "likes apples" vs "loves apples" scores 0.961: the same thing, said again.
internal const val DUPLICATE_SCORE = 0.95

/**
 * Something the user told us about themselves, e.g. "dislikes apples".
 *
 * Preferences are never deleted when they change: the old one gets a
 * [validUntil] and points to its replacement. [validUntil] null means "true now".
 *
 * @property category food, drink, accommodation... (see the extraction prompt).
 * @property context When or where it applies, e.g. "when travelling".
 * @property replacedBy The newer preference's text, if it was replaced.
 */
data class Preference(
    val id: String,
    val category: String,
    val preference: String,
    val context: String? = null,
    val confidence: Double = 1.0,
    val validFrom: OffsetDateTime? = null,
    val validUntil: OffsetDateTime? = null,
    val replacedBy: String? = null,
)

/**
 * What [PreferenceMemory.add] did.
 *
 * @property action "added", "duplicate" (already known) or "replaced" (superseded an old one).
 * @property preference The new one, or the existing one for "duplicate".
 * @property replaced The old one, for "replaced".
 */
data class PreferenceChange(val action: String, val preference: Preference, val replaced: Preference? = null)

private val NUMBER = Regex("""\d[\d,]*(?:\.\d+)?""")

/** The numbers in some texts, in order: ("budget $1,500 a night", null) -> ["1500"]. */
internal fun numbersIn(vararg texts: String?): List<String> =
    NUMBER.findAll(texts.filterNotNull().filter { it.isNotEmpty() }.joinToString(" "))
        .map { it.value.replace(",", "") }.toList()

private fun toPreference(row: Map<String, Any?>) = Preference(
    id = row["id"] as String,
    category = row["category"] as String,
    preference = row["preference"] as String,
    context = row["context"] as String?,
    confidence = (row["confidence"] as Number?)?.toDouble() ?: 1.0,
    validFrom = toDateTime(row["valid_from"]),
    validUntil = toDateTime(row["valid_until"]),
    replacedBy = row["replaced_by"] as String?,
)

/** Long-term memory of what the user likes and dislikes, over time. */
class PreferenceMemory(private val db: Database, private val embedder: Embedder) {
    /**
     * Store a preference, or record a change of mind without forgetting the old one.
     *
     * Three outcomes, checked in this order: "replaced" ([replaces] names one
     * of the user's active preferences, which is closed and linked
     * SUPERSEDED_BY the new one); "duplicate" (an active preference in the
     * same category means almost the same, similarity >= 0.95, with the same
     * numbers: nothing new is stored); otherwise "added".
     *
     * @param category e.g. "food".
     * @param preference A short statement, e.g. "dislikes apples".
     * @param context When or where it applies, e.g. "when travelling", or null.
     * @param replaces The exact text of the active preference this one changes, e.g. "loves apples".
     * @param messageId The message it came from, kept as evidence.
     * @param evidence The message's words that state it, e.g. "I hate apples".
     */
    suspend fun add(
        userId: String,
        category: String,
        preference: String,
        context: String? = null,
        confidence: Double = 1.0,
        replaces: String? = null,
        messageId: String? = null,
        evidence: String? = null,
    ): PreferenceChange {
        val text = "$category: $preference" + (if (!context.isNullOrEmpty()) " ($context)" else "")
        val embedding = embedder.embed(text)

        // 1. Which old preference does it replace, if any? Checked before the
        //    duplicate test, so a stated change is never thrown away as a repeat.
        val old = if (!replaces.isNullOrEmpty()) {
            db.run(Cypher.FIND_ACTIVE_BY_TEXT, "user_id" to userId, "text" to replaces).firstOrNull()?.let(::toPreference)
        } else {
            null
        }

        // 2. Dedupe: the same thing, said again, with the same numbers.
        if (old == null) {
            val rows = db.run(
                Cypher.FIND_DUPLICATE,
                "user_id" to userId, "category" to category, "embedding" to embedding, "min_score" to DUPLICATE_SCORE,
            )
            val existing = rows.firstOrNull()?.let(::toPreference)
            if (existing != null && numbersIn(existing.preference, existing.context) == numbersIn(preference, context)) {
                return PreferenceChange("duplicate", existing)
            }
        }

        // 3. Create it (and supersede the old one in the same query).
        val rows = db.run(
            Cypher.ADD_PREFERENCE,
            "user_id" to userId, "category" to category, "preference" to preference, "context" to context,
            "confidence" to confidence, "embedding" to embedding, "message_id" to messageId,
            "evidence" to evidence, "replaces_id" to old?.id,
        )
        return PreferenceChange(if (old != null) "replaced" else "added", toPreference(rows[0]), replaced = old)
    }

    /** The user's preferences that are true now, by category, then oldest first. Empty for a new user. */
    fun active(userId: String): List<Preference> = db.run(Cypher.GET_ACTIVE, "user_id" to userId).map(::toPreference)

    /** Time travel: the user's preferences as they were at [time], by category, then oldest first. */
    fun asOf(userId: String, time: OffsetDateTime): List<Preference> =
        db.run(Cypher.GET_AS_OF, "user_id" to userId, "as_of" to time).map(::toPreference)

    /**
     * Every preference the user ever had, current and replaced, oldest first.
     *
     * Replaced ones have [Preference.validUntil] and [Preference.replacedBy].
     */
    fun history(userId: String): List<Preference> = db.run(Cypher.GET_HISTORY, "user_id" to userId).map(::toPreference)
}

private val DAY_FORMAT = DateTimeFormatter.ofPattern("yyyy-MM-dd")

/** The `<user_preferences>` section of the prompt, or "" if there are none. */
fun preferencesBlock(preferences: List<Preference>): String {
    if (preferences.isEmpty()) return ""
    val lines = preferences.map { p ->
        "- [${p.category}] ${p.preference}" +
            (if (!p.context.isNullOrEmpty()) " (${p.context})" else "") +
            (p.validFrom?.let { ", since ${it.format(DAY_FORMAT)}" } ?: "")
    }
    val note = "What the user has told you about themselves, in any conversation. Only current ones are shown."
    return (listOf("<user_preferences>", note) + lines + "</user_preferences>").joinToString("\n")
}
