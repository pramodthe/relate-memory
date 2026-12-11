package io.github.pramodthe.relatememory.memory

import io.github.pramodthe.relatememory.generated.SourcesCypher as Cypher
import io.github.pramodthe.relatememory.graph.Database
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import java.security.MessageDigest
import java.time.OffsetDateTime

/*
 * Sources: notes, documents, emails... learned like messages, each fact traced to its words.
 *
 *     memory.addSource("note-42", "My sister Anna recommended Hotel Granvia.", userId = "alice",
 *                      kind = "note", title = "Kyoto trip")
 *
 * A source's text is split into parts (paragraphs, at most partChars characters
 * each), saved as the messages of the source, and learned from like chat
 * messages: every fact quotes the part that states it, and its people and
 * places are the same entities as in the user's chats. Saving a source again
 * with new text first forgets what the old text taught; deleting a source
 * forgets everything that only it taught.
 *
 * Who wrote it matters. The user's own source (author null: a note, a document
 * they wrote) is read as the user's words. Someone else's (author "Anna": an
 * email, a shared document) is read as Anna's: "I" is Anna, and it never ends a
 * fact or adds a preference of the user.
 *
 * The same as the Python package's memory/sources.py, with the same Cypher.
 */

/** The start of every source's session id; a chat's never starts like this. */
const val SOURCE_SESSION_PREFIX = "source:"

/**
 * The conversation (session id) that holds a source's parts, e.g. "source:alice:note-42".
 *
 * It names the user, so two users' apps may both have a "note-1".
 */
fun sourceSessionOf(userId: String, sourceId: String): String = "$SOURCE_SESSION_PREFIX$userId:$sourceId"

/**
 * A note, document, email... that memory learned from.
 *
 * @property id The app's own id for it, e.g. "note-42" or "gmail:18c2f0".
 * @property userId Whose memory it is in, e.g. "alice".
 * @property kind What it is, e.g. "note", "document", "email".
 * @property title Its title, e.g. "Kyoto trip"; null if it has none.
 * @property author Who wrote it; null means the user did.
 * @property metadata Small extras the app keeps with it, e.g. {"url": "..."}.
 * @property createdAt When it was written.
 * @property updatedAt When memory last saved it.
 * @property parts How many parts its text was split into.
 * @property pending How many of them are not learned from yet (see Memory.learnSource).
 */
data class Source(
    val id: String,
    val userId: String,
    val kind: String,
    val title: String? = null,
    val author: String? = null,
    val metadata: Map<String, String> = emptyMap(),
    val createdAt: OffsetDateTime? = null,
    val updatedAt: OffsetDateTime? = null,
    val parts: Int = 0,
    val pending: Int = 0,
    val contentHash: String? = null,
) {
    /** The conversation that holds its parts. */
    val sessionId: String get() = sourceSessionOf(userId, id)

    /** The role of its parts: "user" for the user's own source, "source" for someone else's. */
    val role: String get() = if (author == null) "user" else "source"

    /** How to name it next to its words, e.g. `note "Kyoto trip"` or `email "Moving!" from Anna`. */
    fun label(): String = sourceLabel(kind, title, author)
}

/** How to name a source, e.g. `email "Moving!" from Anna` (see [Source.label]). */
fun sourceLabel(kind: String, title: String?, author: String?): String =
    kind + (if (title != null) " \"$title\"" else "") + (if (author != null) " from $author" else "")

/**
 * What forgetting a source's text took out of memory.
 *
 * @property factsRemoved Facts that only this text stated, now gone.
 * @property factsRestored Facts this text had ended, current again (nothing else replaced them).
 * @property preferencesRemoved Preferences this text stated, gone (the ones they replaced are current again).
 * @property entitiesRemoved Names of the people, places and things nothing else mentions any more.
 */
data class SourceRemoval(
    val factsRemoved: Int = 0,
    val factsRestored: Int = 0,
    val preferencesRemoved: Int = 0,
    val entitiesRemoved: List<String> = emptyList(),
)

// Whitespace as Python's sources.py reads it: space, tab, newline, carriage return, form feed.
private const val SPACE = "[ \\t\\n\\r\\u000C]"
private val PARAGRAPHS = Regex("\\n[ \\t\\r\\u000C]*\\n")
private val SENTENCE_END = Regex("(?<=[.!?])$SPACE+")
private val WORDS = Regex("$SPACE+")
private val SPACE_CHARS = charArrayOf(' ', '\t', '\n', '\r', '\u000C')

/**
 * Split a source's text into parts to learn from, one at a time.
 *
 * Paragraphs (separated by a blank line) are kept together and packed into
 * parts of at most [maxChars] characters; a longer paragraph is split between
 * sentences, and a longer sentence between words.
 *
 * @param text The whole text, e.g. a note.
 * @param maxChars The most characters in a part, e.g. 1200.
 * @return The parts, in order, without blank lines around them. Empty if the text is blank.
 */
fun splitIntoParts(text: String, maxChars: Int = 1200): List<String> {
    // Pieces no longer than maxChars, each with what joins it to the one before:
    // a blank line between paragraphs, a space inside one.
    val pieces = mutableListOf<Pair<String, String>>()
    for (raw in PARAGRAPHS.split(text.replace("\r\n", "\n"))) {
        val paragraph = raw.trim(*SPACE_CHARS)
        if (paragraph.isEmpty()) continue
        var joiner = "\n\n"
        val sentences = if (paragraph.length > maxChars) SENTENCE_END.split(paragraph) else listOf(paragraph)
        for (sentence in sentences) {
            for (piece in cutWords(sentence, maxChars)) {
                pieces += joiner to piece
                joiner = " "
            }
        }
    }
    val parts = mutableListOf<String>()
    for ((joiner, piece) in pieces) {
        if (parts.isNotEmpty() && parts.last().length + joiner.length + piece.length <= maxChars) {
            parts[parts.size - 1] = parts.last() + joiner + piece
        } else {
            parts += piece
        }
    }
    return parts
}

/** A sentence in pieces of at most maxChars, cut between words (a longer word is cut where it must be). */
private fun cutWords(sentence: String, maxChars: Int): List<String> {
    if (sentence.length <= maxChars) return listOf(sentence)
    val pieces = mutableListOf<String>()
    var current = ""
    for (whole in WORDS.split(sentence)) {
        var word = whole
        while (word.length > maxChars) {
            if (current.isNotEmpty()) {
                pieces += current
                current = ""
            }
            pieces += word.substring(0, maxChars)
            word = word.substring(maxChars)
        }
        if (word.isEmpty()) continue
        if (current.isNotEmpty() && current.length + 1 + word.length <= maxChars) {
            current += " $word"
        } else {
            if (current.isNotEmpty()) pieces += current
            current = word
        }
    }
    if (current.isNotEmpty()) pieces += current
    return pieces
}

/** What identifies a source's content: who wrote it and its text (a change means learning again). */
internal fun sourceContentHash(text: String, author: String?): String =
    MessageDigest.getInstance("SHA-256").digest("${author ?: ""}\n$text".toByteArray())
        .joinToString("") { "%02x".format(it) }

private fun metadataJson(metadata: Map<String, String>): String? =
    if (metadata.isEmpty()) null else JsonObject(metadata.toSortedMap().mapValues { JsonPrimitive(it.value) }).toString()

private fun metadataOf(json: Any?): Map<String, String> =
    if (json !is String) {
        emptyMap()
    } else {
        Json.parseToJsonElement(json).jsonObject.mapValues { (_, v) ->
            (v as? JsonPrimitive)?.takeIf { it.isString }?.content ?: v.toString()
        }
    }

private fun sourceFromRow(row: Map<String, Any?>, userId: String) = Source(
    id = row["id"] as String,
    userId = userId,
    kind = row["kind"] as String,
    title = row["title"] as String?,
    author = row["author"] as String?,
    metadata = metadataOf(row["metadata"]),
    createdAt = toDateTime(row["created_at"]),
    updatedAt = toDateTime(row["updated_at"]),
    parts = (row["parts"] as Number?)?.toInt() ?: 0,
    pending = (row["pending"] as Number?)?.toInt() ?: 0,
    contentHash = row["content_hash"] as String?,
)

/** What [SourceMemory.save] saved: the source, its new parts, and what forgetting the old text took out. */
data class SavedSource(val source: Source, val parts: List<Message>, val removed: SourceRemoval?)

/**
 * Sources in the graph: save, list, find the parts to learn from, and forget.
 *
 * Learning from the parts (extraction) is the Memory API's job (addSource,
 * learnSource), which uses the same writer as chat messages.
 */
class SourceMemory internal constructor(private val db: Database, private val shortTerm: ShortTermMemory) {

    /** One of the user's sources by its id; null if there is none. */
    fun get(userId: String, sourceId: String): Source? = ofSession(userId, sourceSessionOf(userId, sourceId))

    /** The user's source whose parts a conversation holds; null for a chat. */
    fun ofSession(userId: String, sessionId: String): Source? {
        if (!sessionId.startsWith(SOURCE_SESSION_PREFIX)) return null
        val rows = db.run(Cypher.GET_SOURCE, "user_id" to userId, "session_id" to sessionId)
        return rows.firstOrNull()?.takeIf { it["id"] != null }?.let { sourceFromRow(it, userId) }
    }

    /** The user's sources, most recently saved first. Empty if none. */
    fun list(userId: String): List<Source> =
        db.run(Cypher.LIST_SOURCES, "user_id" to userId).map { sourceFromRow(it, userId) }

    /**
     * Save a source and its parts, ready to learn from; forget what its old text taught.
     *
     * The same text by the same author again changes nothing but the details
     * (title, kind, metadata). New text first forgets the old one (see
     * [forget]), then saves the new parts, not learned from yet. The text's
     * fingerprint is written last, so a save stopped part way (the process
     * killed) leaves none: the same text saved again counts as new and is saved
     * whole, instead of a source with missing or unmarked parts that would never
     * be learned.
     *
     * @return The source; its new parts (empty if the text didn't change); and what
     *     forgetting the old text took out (null if there was no old text).
     * @throws IllegalArgumentException If the text is blank or kind is empty.
     * @throws SecurityException If the id is another user's.
     */
    suspend fun save(
        userId: String,
        sourceId: String,
        text: String,
        kind: String = "document",
        title: String? = null,
        author: String? = null,
        createdAt: OffsetDateTime? = null,
        metadata: Map<String, String> = emptyMap(),
        partChars: Int = 1200,
    ): SavedSource {
        require(text.isNotBlank()) { "a source needs some text" }
        require(kind.isNotBlank()) { "a source needs a kind, e.g. \"note\"" }
        val newHash = sourceContentHash(text, author)
        val old = get(userId, sourceId)
        val changed = old == null || old.contentHash != newHash
        val removed = if (old != null && changed) forget(userId, sourceId) else null
        val sessionId = sourceSessionOf(userId, sourceId)
        val saved = db.run(
            Cypher.SAVE_SOURCE,
            "user_id" to userId, "session_id" to sessionId, "source_id" to sourceId, "kind" to kind,
            "title" to title, "author" to author, "created_at" to createdAt, "content_hash" to (if (changed) null else newHash),
            "metadata" to metadataJson(metadata),
        )
        if (saved.isEmpty()) throw SecurityException("Source '$sourceId' belongs to another user.")
        val parts = if (changed) {
            val role = if (author == null) "user" else "source"
            splitIntoParts(text, partChars).map { shortTerm.addMessage(userId, sessionId, role, it, createdAt) }
                .also { markLearned(it.map(Message::id), learned = false) }
                .also { db.run(Cypher.SET_SOURCE_HASH, "user_id" to userId, "session_id" to sessionId, "content_hash" to newHash) }
        } else {
            emptyList()
        }
        return SavedSource(checkNotNull(get(userId, sourceId)), parts, removed)
    }

    /** The source's parts not learned from yet, in order; at most [limit] (null: all). */
    fun pendingParts(userId: String, sourceId: String, limit: Int? = null): List<Message> =
        db.run(
            Cypher.PENDING_PARTS,
            "user_id" to userId, "session_id" to sourceSessionOf(userId, sourceId), "limit" to (limit ?: 1_000_000),
        ).map(::messageFromRow)

    /** Mark parts as learned from (or not yet). */
    fun markLearned(messageIds: List<String>, learned: Boolean = true) {
        if (messageIds.isNotEmpty()) db.run(Cypher.MARK_PARTS, "message_ids" to messageIds, "extracted" to learned)
    }

    /**
     * How to name the sources among some conversations, by session id.
     *
     * @return {sessionId: `note "Kyoto trip"`} for each conversation that is a source; chats are left out.
     */
    fun labels(userId: String, sessionIds: List<String>): Map<String, String> {
        val ids = sessionIds.filter { it.startsWith(SOURCE_SESSION_PREFIX) }.toSortedSet().toList()
        if (ids.isEmpty()) return emptyMap()
        return db.run(Cypher.SOURCE_LABELS, "user_id" to userId, "session_ids" to ids).associate {
            it["session_id"] as String to sourceLabel(it["kind"] as String, it["title"] as String?, it["author"] as String?)
        }
    }

    /** Delete a source and everything that only it taught (see [forget]). Does nothing if there is none. */
    fun delete(userId: String, sourceId: String): SourceRemoval {
        val removal = forget(userId, sourceId)
        db.run(Cypher.DELETE_SOURCE, "user_id" to userId, "session_id" to sourceSessionOf(userId, sourceId))
        return removal
    }

    /**
     * Forget what a source's text taught, and remove its parts (the source stays).
     *
     * - A fact only its parts stated is removed; one other messages also state
     *   keeps the support of those messages.
     * - A fact other messages also state, whose start its parts gave, starts at
     *   its oldest remaining statement; one its parts brought back after it
     *   ended is ended again.
     * - A fact its parts ended (changed or corrected) is current again, unless
     *   a fact that replaced it is still stated elsewhere.
     * - A preference its parts stated is removed; the one it replaced is current again.
     * - A person, place or thing nothing else is about or mentions is removed
     *   (never the user).
     *
     * @return What was taken out; all zero if the source had no parts.
     */
    fun forget(userId: String, sourceId: String): SourceRemoval {
        val sessionId = sourceSessionOf(userId, sourceId)
        val ids = db.run(Cypher.SOURCE_PART_IDS, "user_id" to userId, "session_id" to sessionId).map { it["id"] as String }
        if (ids.isEmpty()) return SourceRemoval()
        val facts = db.run(Cypher.FACTS_STATED_BY, "user_id" to userId, "message_ids" to ids)
        val dying = facts.filter { (it["left"] as Number).toLong() == 0L }.map { it["id"] as String }
        val kept = facts.filter { (it["left"] as Number).toLong() > 0L }
        if (kept.isNotEmpty()) {
            db.run(Cypher.SET_SUPPORT, "user_id" to userId, "rows" to kept)
            db.run(Cypher.RESET_STARTS, "user_id" to userId, "fact_ids" to kept.map { it["id"] as String }, "message_ids" to ids)
        }
        val restored = db.run(Cypher.RESTORE_ENDED_FACTS, "user_id" to userId, "message_ids" to ids, "dying" to dying)
        db.run(Cypher.CLEAR_PLANNED_ENDS, "user_id" to userId, "message_ids" to ids)
        val entities = db.run(Cypher.ENTITIES_MENTIONED_BY, "message_ids" to ids).map { it["id"] as String } +
            db.run(Cypher.FACT_ENDPOINTS, "user_id" to userId, "fact_ids" to dying).flatMap { row ->
                (row["ids"] as List<*>).map { it as String }
            }
        val preferences = db.run(Cypher.PREFERENCES_FROM, "user_id" to userId, "message_ids" to ids).map { it["id"] as String }
        if (preferences.isNotEmpty()) db.run(Cypher.REMOVE_PREFERENCES, "user_id" to userId, "preference_ids" to preferences)
        if (dying.isNotEmpty()) db.run(Cypher.DELETE_FACTS, "user_id" to userId, "fact_ids" to dying)
        db.run(Cypher.DELETE_PARTS, "user_id" to userId, "session_id" to sessionId)
        db.run(Cypher.RESET_POSITIONS, "user_id" to userId, "session_id" to sessionId)
        val orphans = db.run(Cypher.REMOVE_ORPHANS, "user_id" to userId, "entity_ids" to entities.toSortedSet().toList())
        return SourceRemoval(
            factsRemoved = dying.size,
            factsRestored = restored.size,
            preferencesRemoved = preferences.size,
            entitiesRemoved = orphans.map { it["name"] as String }.sorted(),
        )
    }
}
