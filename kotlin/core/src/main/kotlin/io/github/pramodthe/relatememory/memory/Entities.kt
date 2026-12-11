package io.github.pramodthe.relatememory.memory

import io.github.pramodthe.relatememory.generated.EntitiesCypher as Cypher
import io.github.pramodthe.relatememory.graph.Database
import io.github.pramodthe.relatememory.text.STOPWORDS
import io.github.pramodthe.relatememory.text.words
import java.time.OffsetDateTime

// The full-text search must name a limit. It ranks only this user's entities,
// and this is far above any real count, so every match is kept, then merged
// names are folded into their entity and the best $limit are returned.
internal const val FULLTEXT_CANDIDATES = 100_000

/**
 * A person, place or thing memory knows about.
 *
 * @property name As first written, e.g. "Hotel Granvia".
 * @property type PERSON, ORGANIZATION, LOCATION, EVENT or OBJECT.
 * @property id Set once it is saved in the graph.
 * @property aliases Other words for it, e.g. ["sister"] for Anna.
 */
data class Entity(
    val name: String,
    val type: String,
    val id: String? = null,
    val aliases: List<String> = emptyList(),
)

/**
 * A fact between two entities: source TYPE target, e.g. "Anna RECOMMENDED Hotel Granvia".
 *
 * The same class is used for a fact the extraction found (only source, type,
 * target, confidence) and for a stored one (with its id, counts and validity).
 *
 * @property support How many messages have said this (user + assistant).
 * @property userSupport How many of them were the user's.
 * @property validUntil When it ended; null means still current.
 * @property ended "changed" or "corrected", once it has ended.
 * @property replacedBy The fact that took its place, e.g. "Tokyo LOCATED_IN Japan".
 * @property valueKind Set for a value fact: "datetime", "date", "amount" or "number".
 * @property evidence The message's words that state it, e.g. "my sister recommended the Granvia".
 */
data class Relation(
    val source: String,
    val type: String,
    val target: String,
    val confidence: Double = 1.0,
    val support: Long = 1,
    val userSupport: Long = 0,
    val assistantSupport: Long = 0,
    val validFrom: OffsetDateTime? = null,
    val validUntil: OffsetDateTime? = null,
    val ended: String? = null,
    val replacedBy: String? = null,
    val id: String? = null,
    val valueKind: String? = null,
    val unit: String? = null,
    val evidence: String? = null,
) {
    override fun toString(): String = "$source $type $target"
}

/**
 * A fact whose object is a value, not an entity: "meeting SCHEDULED_AT 2024-03-22 16:30".
 *
 * @property value Typed for comparing: a LocalDateTime/OffsetDateTime, LocalDate or Double.
 * @property valueText Its normal written form, e.g. "2024-03-22 16:30" or "5500 USD".
 * @property unit For an amount, the currency ("USD"); for a number, what is counted ("engineer").
 */
data class ValueFact(
    val source: String,
    val type: String,
    val kind: String,
    val value: Any?,
    val valueText: String,
    val unit: String? = null,
    val confidence: Double = 1.0,
    val evidence: String? = null,
)

/**
 * A fact a message says is no longer true, or never was.
 *
 * @property correction True for "Tokyo isn't in the USA" (never true, the
 *     user misspoke), false for "Ben left Acme" (true until now).
 * @property replacedBy The new fact, if the message gave one.
 */
data class EndedFact(val fact: Relation, val correction: Boolean = false, val replacedBy: Relation? = null)

/**
 * An entity found by [EntityMemory.search], with a few facts to tell it apart.
 *
 * @property facts Its best-supported current facts, e.g. "Anna RECOMMENDED Hotel Granvia".
 * @property score Full-text relevance; only meaningful to rank results of one search.
 * @property factIds The ids of those facts, same order.
 */
data class EntitySearchResult(
    val name: String,
    val type: String,
    val facts: List<String>,
    val score: Double,
    val factIds: List<String> = emptyList(),
)

private val NON_WORD = Regex("[^A-Za-z0-9]+")

/** Clean a relation name: 'recommended', 'Located in', 'near-by' -> 'RECOMMENDED', 'LOCATED_IN', 'NEAR_BY'. */
fun normalizeRelationType(name: String): String = name.trim().replace(NON_WORD, "_").trim('_').uppercase()

private fun toEntity(row: Map<String, Any?>) = Entity(id = row["id"] as String?, name = row["name"] as String, type = row["type"] as String)

private fun Any?.long(): Long = (this as Number?)?.toLong() ?: 0

internal fun toRelation(row: Map<String, Any?>) = Relation(
    source = row["source"] as String,
    type = row["type"] as String,
    target = row["target"]?.toString() ?: "",
    confidence = (row["confidence"] as Number?)?.toDouble() ?: 1.0,
    support = (row["support"] as Number?)?.toLong() ?: 1,
    userSupport = row["user_support"].long(),
    assistantSupport = row["assistant_support"].long(),
    validFrom = toDateTime(row["valid_from"]),
    validUntil = toDateTime(row["valid_until"]),
    ended = row["ended"] as String?,
    replacedBy = row["replaced_by"] as String?,
    id = row["id"] as String?,
    valueKind = row["value_kind"] as String?,
    unit = row["unit"] as String?,
)

private val FACT_TEXT = Regex("^(.*?) ([A-Z][A-Z0-9_]*) (.*)$")

/** Read a fact written as "source TYPE target" back into a Relation (null if empty). */
internal fun parseFact(text: String?): Relation? {
    if (text.isNullOrEmpty()) return null
    val match = FACT_TEXT.find(text) ?: return null
    return Relation(match.groupValues[1], match.groupValues[2], match.groupValues[3])
}

/**
 * Write a note for a message that states facts that have since ended.
 *
 * @param ended The ended facts the message stated ([EntityMemory.endedFactsStatedIn]).
 * @return e.g. ` [out of date: "Tokyo LOCATED_IN USA" was corrected (never
 *     true), now "Tokyo LOCATED_IN Japan"]`, or "" if there are none.
 */
fun outOfDateNote(ended: List<Relation>): String {
    val parts = ended.map { fact ->
        val how = if (fact.ended == "corrected") "was corrected (never true)" else "has changed"
        "\"$fact\" $how" + (fact.replacedBy?.takeIf { it.isNotEmpty() }?.let { ", now \"$it\"" } ?: "")
    }
    return if (parts.isEmpty()) "" else " [out of date: ${parts.joinToString("; ")}]"
}

/**
 * Return the words entity search looks for in a text, at most 30.
 *
 * Lowercase words only (letters, digits, marks, in any language), so nothing
 * in a message can be read as full-text query syntax (AND, OR, quotes, *, ~).
 * Words the index ignores ("the", "is") are dropped before the cap, so a long
 * message's later names still count.
 *
 * @param text A word, a few words, or a whole message, e.g. "Is the Granvia in Zürich?".
 * @return Each word once, in order, e.g. ["granvia", "zürich"]. Empty if none.
 */
/**
 * Is [new] the replacement of the ended [old]: same type, one end kept, the other changed?
 *
 * Normally the subject is kept ("user WORKS_AT Acme" -> "user WORKS_AT Google").
 * For a symmetric type either end can be the kept one, and the new fact may be
 * stored the other way round ("user PARTNER_OF Alex" -> "Sam PARTNER_OF user").
 */
private fun replaces(new: Relation, old: Relation, symmetric: Boolean): Boolean {
    if (new.type != old.type) return false
    val (ns, nt) = new.source.lowercase() to new.target.lowercase()
    val (os, ot) = old.source.lowercase() to old.target.lowercase()
    if (ns == os && nt != ot) return true
    return symmetric && ((nt == os && ns != ot) || (ns == ot && nt != os) || (nt == ot && ns != os))
}

fun searchWords(text: String): List<String> = words(text).distinct().filter { it !in STOPWORDS }.take(30)

/**
 * Long-term memory of entities and the facts between them, per user.
 *
 * A fact is a node: (:Entity)-[:SUBJECT_OF]->(:Fact {type})-[:OBJECT]->(:Entity),
 * stated by messages ((:Message)-[:STATES]->(:Fact)). Facts are never
 * deleted when they stop being true: they end, with how and when.
 */
class EntityMemory(private val db: Database) {
    /**
     * Link a message to the entities it talks about, creating the new ones.
     *
     * The entities belong to the owner of the message, found through the
     * graph, so the caller can't file them under the wrong user. "Hotel
     * Granvia" and "hotel granvia " are one node; a merged-away name links to
     * the entity it was merged into.
     *
     * @param messageId The saved message's id.
     * @param entities What the extractor found, e.g. [Entity("Hotel Granvia", "LOCATION")].
     * @return The entities the message is now linked to, each once, with ids and stored names.
     *     Empty if [entities] is empty.
     */
    fun addMentions(messageId: String, entities: List<Entity>): List<Entity> {
        if (entities.isEmpty()) return emptyList()
        val rows = db.run(
            Cypher.ADD_MENTIONS,
            "message_id" to messageId,
            "entities" to entities.map { mapOf("name" to it.name, "type" to it.type, "aliases" to it.aliases) },
        )
        return rows.map(::toEntity)
    }

    /**
     * Store facts between entities, as said in this message.
     *
     * A fact is stored once: saying it again raises its support (the same
     * message twice counts once), and who said it is counted, so the agent's
     * own words never pass for the user's. A fact of a symmetric type is
     * stored once whichever way it is said ("Anna SIBLING_OF user" = "user
     * SIBLING_OF Anna"). Call [addMentions] first: a fact whose entities don't
     * both exist is quietly skipped, and so is a fact from an entity to itself.
     *
     * @param symmetric Relation types whose direction doesn't matter, e.g. {"SIBLING_OF"}.
     * @return The facts that were stored (a symmetric one in the direction it
     *     was first stored), with their ids and support so far.
     */
    fun addRelations(messageId: String, relations: List<Relation>, symmetric: Set<String> = emptySet()): List<Relation> {
        val said = mutableSetOf<Triple<String, String, String>>()
        val cleaned = relations.mapNotNull {
            val type = normalizeRelationType(it.type)
            if (type.isEmpty()) return@mapNotNull null
            val (s, t) = it.source.trim().lowercase() to it.target.trim().lowercase()
            // The same symmetric fact, said the other way round in this message: stored once.
            if (type in symmetric && Triple(type, t, s) in said) return@mapNotNull null
            said += Triple(type, s, t)
            mapOf(
                "source" to it.source, "type" to type, "target" to it.target,
                "confidence" to it.confidence, "evidence" to it.evidence, "symmetric" to (type in symmetric),
                "valid_from" to it.validFrom?.toString(),
            )
        }
        if (cleaned.isEmpty()) return emptyList()
        return db.run(Cypher.ADD_FACTS, "message_id" to messageId, "relations" to cleaned).map(::toRelation)
    }

    /**
     * Store value facts stated in this message, and end the values they replace.
     *
     * With [endOld], a new value of a single-valued type ends the subject's
     * other current value of the same type and unit, as a change.
     *
     * @param endOld True for the user's own messages; the assistant's words never end a value.
     * @param singleValued Value types with one current value at a time, e.g. {"SCHEDULED_AT"}.
     * @return The value facts stored, and the old values that ended. Both empty if nothing was stored.
     */
    fun addValues(
        messageId: String,
        values: List<ValueFact>,
        endOld: Boolean,
        singleValued: Set<String>,
    ): Pair<List<Relation>, List<EndedFact>> {
        if (values.isEmpty()) return emptyList<Relation>() to emptyList()
        val rows = db.run(Cypher.ADD_VALUE_FACTS, "message_id" to messageId, "values" to values.map {
            mapOf(
                "source" to it.source, "type" to it.type, "kind" to it.kind, "value" to it.value,
                "value_text" to it.valueText, "evidence" to it.evidence, "unit" to it.unit,
                "confidence" to it.confidence,
            )
        })
        val stored = rows.map(::toRelation)
        val ids = stored.filter { it.type in singleValued && it.id != null }.map { it.id }
        val endedRows = if (endOld && ids.isNotEmpty()) {
            db.run(Cypher.END_OLD_VALUES, "message_id" to messageId, "ids" to ids)
        } else {
            emptyList()
        }
        val ended = endedRows.map {
            EndedFact(fact = toRelation(it), correction = false, replacedBy = parseFact(it["replaced_by"] as String?))
        }
        return stored to ended
    }

    /**
     * Remove a user's entities that no message mentions any more, with their facts.
     *
     * A merged-away entity is kept while it points to another one, so its old
     * name keeps redirecting. Other users' entities are never touched.
     *
     * @return How many entities were deleted.
     */
    fun deleteUnmentioned(userId: String): Long =
        db.run(Cypher.DELETE_UNMENTIONED_ENTITIES, "user_id" to userId)[0]["deleted"].long()

    /** The entities a set of messages mention, each once, sorted by name. Empty if no ids are given. */
    fun entitiesIn(messageIds: List<String>): List<Entity> {
        if (messageIds.isEmpty()) return emptyList()
        return db.run(Cypher.GET_MESSAGE_ENTITIES, "message_ids" to messageIds).map(::toEntity)
    }

    /**
     * Every message, in any session, that mentions one entity.
     *
     * @param name e.g. "Hotel Granvia" or "granvia" (both find the same entity).
     * @return (session id, message) pairs, oldest first. Empty if no entity has
     *     that name. Not limited: an entity mentioned very often returns a lot.
     */
    fun mentionsOf(userId: String, name: String): List<Pair<String, Message>> =
        db.run(Cypher.GET_ENTITY_MENTIONS, "user_id" to userId, "name" to name)
            .map { it["session_id"] as String to messageFromRow(it) }

    /**
     * Every current fact involving one entity, in either direction.
     *
     * @param name e.g. "Anna" or "user".
     * @param includeEnded Also return facts that ended, after the current ones, newest first.
     * @return Current facts first, what the user said before what only the
     *     assistant said, then most often said. Empty if nothing is known. Not
     *     limited: a hub like "user" can return a lot.
     */
    fun relationsOf(userId: String, name: String, includeEnded: Boolean = false): List<Relation> =
        db.run(Cypher.GET_FACTS_OF, "user_id" to userId, "name" to name, "include_ended" to includeEnded)
            .map(::toRelation)

    /**
     * Return all of one user's facts, about any entity.
     *
     * @param limit The most facts to return, e.g. 200; a large memory is cut.
     * @return Current facts first, then ended ones, most recently ended first.
     *     Empty if the user has none.
     */
    fun userFacts(userId: String, includeEnded: Boolean = false, limit: Int = 200): List<Relation> =
        db.run(Cypher.GET_USER_FACTS, "user_id" to userId, "include_ended" to includeEnded, "limit" to limit)
            .map(::toRelation)

    /**
     * Return the current facts about some entities, each once.
     *
     * @param names Entity names, e.g. ["Tokyo", "Japan"]. Unknown names are skipped.
     * @return What the user said first, then the most recently updated. Empty if none.
     */
    fun currentFacts(userId: String, names: List<String>, limit: Int = 20): List<Relation> {
        if (names.isEmpty()) return emptyList()
        return db.run(Cypher.GET_CURRENT_FACTS, "user_id" to userId, "names" to names, "limit" to limit)
            .map(::toRelation)
    }

    /** Return the facts some messages stated, each once (current and ended). Empty if none. */
    fun factsStatedIn(messageIds: List<String>): List<Relation> {
        if (messageIds.isEmpty()) return emptyList()
        return db.run(Cypher.GET_FACTS_STATED_IN, "message_ids" to messageIds).map(::toRelation)
    }

    /**
     * Return, per message, the facts it stated that have since ended.
     *
     * @return The ended facts keyed by message id. Messages with none are not in the map.
     */
    fun endedFactsStatedIn(messageIds: List<String>): Map<String, List<Relation>> {
        if (messageIds.isEmpty()) return emptyMap()
        val found = linkedMapOf<String, MutableList<Relation>>()
        for (row in db.run(Cypher.GET_ENDED_FACTS_STATED_IN, "message_ids" to messageIds)) {
            found.getOrPut(row["message_id"] as String) { mutableListOf() }.add(toRelation(row))
        }
        return found
    }

    /**
     * Ends the facts whose planned ending has come, and plans the ones ended too early.
     *
     * A change whose replacement starts later ("From 9 January my address will be ...") doesn't end the old fact when
     * it's said: the old fact stays current until the replacement starts. This ends it on that day (as changed, linked
     * to its replacement), or drops the plan when the replacement is gone. A fact ended before this existed, by a
     * message whose replacement starts later, is current again with that plan first.
     *
     * @param userId Whose memory, e.g. "alice".
     * @return How many facts ended now. 0 if none were due.
     */
    fun settleEndings(userId: String): Int {
        db.run(Cypher.REPAIR_EARLY_ENDS, "user_id" to userId)
        return (db.run(Cypher.SETTLE_ENDINGS, "user_id" to userId).firstOrNull()?.get("settled") as? Number)?.toInt() ?: 0
    }

    /**
     * End the facts a user's message changes or corrects. Nothing is deleted.
     *
     * Two ways a fact ends: the message says so ([ended], from the
     * extraction), with a new fact of the same source and type recorded as
     * its replacement; or, as a safety net, a new fact of a single-valued type
     * ends its source's other current facts of that type, as a change. Call it
     * only for the user's own messages: the assistant can't end facts.
     *
     * @param newFacts The facts the same message stored, as [addRelations] returned them.
     * @param singleValued Relation types with one current target at a time, e.g. {"PARTNER_OF"}.
     * @param symmetric Relation types whose direction doesn't matter, e.g. {"SIBLING_OF"}.
     * @return The facts that were current and are now ended. Empty if nothing changed.
     */
    fun endFacts(
        messageId: String,
        ended: List<EndedFact>,
        newFacts: List<Relation>,
        singleValued: Set<String> = emptySet(),
        symmetric: Set<String> = emptySet(),
    ): List<EndedFact> {
        val ends = ended.map { end ->
            val replacement = newFacts.firstOrNull { replaces(it, end.fact, it.type in symmetric) }
            mapOf(
                "source" to end.fact.source, "type" to end.fact.type, "target" to end.fact.target,
                "correction" to end.correction, "replaced_by_id" to replacement?.id,
            )
        }
        val rows = mutableListOf<Map<String, Any?>>()
        if (ends.isNotEmpty()) rows += db.run(Cypher.END_FACTS, "message_id" to messageId, "ends" to ends)
        val single = newFacts.filter { it.type in singleValued && it.id != null }
            .map { mapOf("id" to it.id, "symmetric" to (it.type in symmetric)) }
        if (single.isNotEmpty()) rows += db.run(Cypher.END_OTHER_VALUES, "message_id" to messageId, "facts" to single)
        return rows.map {
            EndedFact(
                fact = Relation(it["source"] as String, it["type"] as String, it["target"].toString(), id = it["id"] as String?),
                correction = it["ended"] == "corrected",
                replacedBy = parseFact(it["replaced_by"] as String?),
            )
        }
    }

    /**
     * Find entities whose name shares a WORD with [text], with a few facts each.
     *
     * Uses the full-text index on entity names. [text] can be a whole message:
     * "Is the Granvia close to the museum?" finds "Hotel Granvia". Whole words
     * only ("java" doesn't find "JavaScript"); small words are ignored and
     * plurals match. Each entity appears once.
     *
     * @param limit The most entities to return, e.g. 8.
     * @param facts How many facts to attach to each.
     * @return Best match first. Empty if no word matches.
     */
    fun search(userId: String, text: String, limit: Int = 10, facts: Int = 2): List<EntitySearchResult> {
        val words = searchWords(text)
        if (words.isEmpty()) return emptyList()
        val rows = db.run(
            Cypher.SEARCH_ENTITIES,
            "search" to words.joinToString(" OR "), "candidates" to FULLTEXT_CANDIDATES,
            "user_id" to userId, "limit" to limit, "facts" to facts,
        )
        @Suppress("UNCHECKED_CAST")
        return rows.map {
            EntitySearchResult(
                name = it["name"] as String, type = it["type"] as String,
                facts = (it["facts"] as List<String?>?).orEmpty().filterNotNull(),
                score = (it["score"] as Number).toDouble(),
                factIds = (it["fact_ids"] as List<String?>?).orEmpty().filterNotNull(),
            )
        }
    }
}
