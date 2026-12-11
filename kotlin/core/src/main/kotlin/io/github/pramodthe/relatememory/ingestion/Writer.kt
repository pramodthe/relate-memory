package io.github.pramodthe.relatememory.ingestion

import io.github.pramodthe.relatememory.memory.EndedFact
import io.github.pramodthe.relatememory.memory.Entity
import io.github.pramodthe.relatememory.memory.EntityMatch
import io.github.pramodthe.relatememory.memory.EntitySearchResult
import io.github.pramodthe.relatememory.memory.MemoryClient
import io.github.pramodthe.relatememory.memory.Message
import io.github.pramodthe.relatememory.memory.Preference
import io.github.pramodthe.relatememory.memory.PreferenceChange
import io.github.pramodthe.relatememory.memory.Relation
import io.github.pramodthe.relatememory.memory.Source
import io.github.pramodthe.relatememory.ontology.Ontology
import io.github.pramodthe.relatememory.ontology.loadDefaultOntology
import io.github.pramodthe.relatememory.providers.ChatModel
import kotlinx.coroutines.CancellationException

/**
 * What one turn added to long-term memory.
 *
 * @property errors Messages whose extraction failed, and why.
 * @property dropped Facts the ontology doesn't allow, not stored.
 * @property unsupported What had no words of the message behind it, not stored.
 * @property endedFacts Facts the user changed or corrected.
 */
data class MemoryUpdate(
    val entities: List<Entity> = emptyList(),
    val relations: List<Relation> = emptyList(),
    val preferenceChanges: List<PreferenceChange> = emptyList(),
    val entityMatches: List<EntityMatch> = emptyList(),
    val errors: List<String> = emptyList(),
    val dropped: List<Relation> = emptyList(),
    val unsupported: List<String> = emptyList(),
    val endedFacts: List<EndedFact> = emptyList(),
)

/**
 * Turns saved messages into long-term memory: entities, facts, preferences.
 *
 * @param contextMessages Earlier messages shown to the extractor as text, e.g. 2.
 * @param contextTokens The most tokens kept from each of them, e.g. 100.
 * @param entityWindow Earlier messages whose entities are listed, e.g. 20.
 * @param candidates Entities from any session found by word match, e.g. 8.
 * @param valueFacts Null uses the memory's config (off by default).
 */
class MemoryWriter(
    val memory: MemoryClient,
    llm: ChatModel,
    val userId: String,
    private val contextMessages: Int = 2,
    private val contextTokens: Int = 100,
    private val entityWindow: Int = 20,
    private val candidates: Int = 8,
    ontology: Ontology? = null,
    valueFacts: Boolean? = null,
) {
    val extractor = EntityExtractor(llm, ontology ?: loadDefaultOntology(), valueFacts ?: memory.config.valueFacts)

    /**
     * Turn a turn's saved messages into long-term memory.
     *
     * For each message: gather a small slice of context, make one extraction
     * LLM call, then store entities, facts, and (only from the user's own
     * messages) preferences and ended facts. Then, once, resolve duplicate
     * entities. Each message costs one LLM call.
     *
     * @param messages The messages to learn from, already saved, e.g. [question, reply].
     * @return What was stored. If the LLM call fails for a message, that message
     *     is skipped and the reason is in [MemoryUpdate.errors].
     */
    suspend fun write(sessionId: String, messages: List<Message>): MemoryUpdate {
        val entities = memory.longTerm.entities
        val ontology = extractor.ontology
        val linked = mutableListOf<Entity>()
        val relations = mutableListOf<Relation>()
        val changes = mutableListOf<PreferenceChange>()
        val errors = mutableListOf<String>()
        val dropped = mutableListOf<Relation>()
        val unsupported = mutableListOf<String>()
        val ended = mutableListOf<EndedFact>()
        // A source's parts (a note, an email) say so to the extractor, and whose words they are.
        val source = memory.sources.ofSession(userId, sessionId)
        for (message in messages) {
            val found = extract(sessionId, message, errors, source) ?: continue // the LLM call failed (noted in errors)
            linked += entities.addMentions(message.id, found.entities)
            val stored = entities.addRelations(message.id, found.relations, ontology.symmetricTypes())
            relations += stored
            dropped += found.dropped
            unsupported += found.unsupported
            val (values, endedValues) = entities.addValues(
                message.id, found.values, endOld = message.role == "user",
                singleValued = ontology.singleValuedValueTypes(),
            )
            relations += values
            ended += endedValues
            if (message.role == "user") {
                // Only the user can end a fact; the assistant's words never do.
                ended += entities.endFacts(
                    message.id, found.ended, stored, ontology.singleValuedTypes(), ontology.symmetricTypes(),
                )
                for (p in found.preferences) {
                    changes += memory.longTerm.preferences.add(
                        userId, p.category, p.preference, context = p.context, confidence = p.confidence,
                        replaces = p.replaces, messageId = message.id, evidence = p.evidence,
                    )
                }
            }
        }
        val matches = memory.longTerm.resolver.resolveDuplicates(userId, symmetric = ontology.symmetricTypes())
        // Endings planned for a day that has now come (or just passed while nothing was learned).
        memory.longTerm.entities.settleEndings(userId)
        return MemoryUpdate(linked, relations, changes, matches, errors, dropped, unsupported, ended)
    }

    // Extract one message; null (and the reason added to errors) if the LLM call
    // fails. The reply was already given and saved, so a failed extraction only
    // means this message adds nothing to long-term memory. The memory reads come
    // first and are not caught: a database error is a bug to see, not a failed
    // extraction.
    private suspend fun extract(
        sessionId: String,
        message: Message,
        errors: MutableList<String>,
        source: Source? = null,
    ): Extraction? {
        val (earlier, known) = context(sessionId, message)
        val found = memory.longTerm.entities.search(userId, message.content, limit = candidates)
        val preferences = currentPreferences(message)
        val facts = currentFacts(message, found, known)
        return try {
            extractor.extract(
                message.content, role = message.role, earlier = earlier, known = known,
                preferences = preferences, candidates = found, facts = facts, writtenAt = message.createdAt,
                source = source,
            )
        } catch (error: CancellationException) {
            throw error
        } catch (error: Exception) { // any LLM client's error (LLMException or an on-device model's own)
            errors += "${message.role} message: ${error.message ?: error}"
            null
        }
    }

    // The current facts about the entities this message may be about, so the
    // extractor can say which one it changes or corrects. Only the user's own
    // messages can end facts, so only they need them.
    private fun currentFacts(message: Message, candidates: List<EntitySearchResult>, known: List<Entity>): List<Relation> {
        if (message.role != "user") return emptyList()
        // The user's own facts too: "I moved to Osaka" ends "user RESIDES_AT Tokyo"
        // without naming Tokyo, so no name in the message would find that fact.
        val names = (candidates.map { it.name } + known.map { it.name } + "user").distinct()
        return memory.longTerm.entities.currentFacts(userId, names)
    }

    // Recent context from this session, in two windows: the last few messages
    // as TEXT (only the end of each, where "it" usually points), and the
    // ENTITIES of a longer window, to reuse exact names.
    private fun context(sessionId: String, message: Message): Pair<List<Message>, List<Entity>> {
        val window = maxOf(contextMessages, entityWindow)
        // The messages just before this one, not the session's last ones: when
        // many messages are saved at once, later ones are already there.
        val before = memory.shortTerm.getBefore(userId, sessionId, message.position, window)
        val earlier = if (contextMessages > 0) {
            before.takeLast(contextMessages).map { it.copy(content = memory.tokens.keepLast(it.content, contextTokens)) }
        } else {
            emptyList()
        }
        // As in Python, a window of 0 means "all of them" (before[-0:]).
        val entityMessages = if (entityWindow > 0) before.takeLast(entityWindow) else before
        return earlier to memory.longTerm.entities.entitiesIn(entityMessages.map { it.id })
    }

    private fun currentPreferences(message: Message): List<Preference> =
        if (message.role == "user") memory.longTerm.preferences.active(userId) else emptyList()
}
