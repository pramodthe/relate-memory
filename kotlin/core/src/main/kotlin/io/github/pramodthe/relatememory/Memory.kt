package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.agent.Agent
import io.github.pramodthe.relatememory.agent.MemoryTools
import io.github.pramodthe.relatememory.agent.TOOL_SPECS
import io.github.pramodthe.relatememory.agent.ToolCall
import io.github.pramodthe.relatememory.agent.recordTurn
import io.github.pramodthe.relatememory.ingestion.MemoryUpdate
import io.github.pramodthe.relatememory.ingestion.MemoryWriter
import io.github.pramodthe.relatememory.memory.DuplicatePair
import io.github.pramodthe.relatememory.memory.EntityMatch
import io.github.pramodthe.relatememory.memory.EntitySearchResult
import io.github.pramodthe.relatememory.memory.KnowledgeGraph
import io.github.pramodthe.relatememory.memory.knowledgeGraph
import io.github.pramodthe.relatememory.memory.MemoryClient
import io.github.pramodthe.relatememory.memory.Message
import io.github.pramodthe.relatememory.memory.Preference
import io.github.pramodthe.relatememory.memory.Relation
import io.github.pramodthe.relatememory.memory.SearchResult
import io.github.pramodthe.relatememory.memory.SourceRemoval
import io.github.pramodthe.relatememory.memory.Source
import io.github.pramodthe.relatememory.memory.SOURCE_SESSION_PREFIX
import io.github.pramodthe.relatememory.memory.newSessionId
import io.github.pramodthe.relatememory.memory.outOfDateNote
import io.github.pramodthe.relatememory.ingestion.ConversationSummarizer
import io.github.pramodthe.relatememory.ontology.Ontology
import io.github.pramodthe.relatememory.ontology.loadDefaultOntology
import io.github.pramodthe.relatememory.providers.ChatModel
import io.github.pramodthe.relatememory.providers.Embedder
import io.github.pramodthe.relatememory.providers.OpenAICompatibleLLM
import io.github.pramodthe.relatememory.providers.OpenAIEmbedder
import io.github.pramodthe.relatememory.providers.TokenCounter
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.time.OffsetDateTime
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import io.github.pramodthe.relatememory.memory.graphData
import io.github.pramodthe.relatememory.memory.graphPage

/**
 * A message to save: [role] "user" or "assistant", and when it was written
 * ([createdAt], null = now; set it when importing older history).
 */
data class ChatTurn(val role: String, val content: String, val createdAt: OffsetDateTime? = null)

/**
 * What [Memory.add] saved and learned.
 *
 * @property sessionId The conversation the messages went to (new if none was given).
 * @property messages The saved messages, in order (their ids are needed for [Memory.recordTurn]).
 * @property update What long-term memory learned, and what was not stored and why.
 */
data class AddResult(val sessionId: String, val messages: List<Message>, val update: MemoryUpdate = MemoryUpdate())

/**
 * What [Memory.addSource] saved and learned.
 *
 * @property source The source as saved (its parts and how many wait to be learned).
 * @property parts Its new parts (empty when the text didn't change).
 * @property changed True if the text was new or changed (and so learned from).
 * @property update What was learned from the parts (empty with extract = false).
 * @property removed What forgetting the old text took out; null if there was none.
 */
data class SourceResult(
    val source: Source,
    val parts: List<Message>,
    val changed: Boolean,
    val update: MemoryUpdate = MemoryUpdate(),
    val removed: SourceRemoval? = null,
)

/**
 * What [Memory.search] found, best first.
 *
 * @property entities People, places and things whose names match, each with its main current facts.
 * @property messages Past messages that mean something similar, each with its neighbours.
 */
data class SearchResults(val entities: List<EntitySearchResult>, val messages: List<SearchResult>)

/** Memory tools for an LLM with tool calling: give [specs] to the LLM, run its calls with [run]. */
class ToolKit internal constructor(
    val specs: List<JsonObject>,
    private val tools: MemoryTools,
    private val dispatcher: CoroutineDispatcher,
) {
    /** Run one tool call (name, arguments JSON) and return it; send back its `result`. */
    suspend fun run(name: String, arguments: String): ToolCall = withContext(dispatcher) { tools.call(name, arguments) }
}

private val DAY = DateTimeFormatter.ofPattern("yyyy-MM-dd")

/**
 * Long-term memory for an agent, in one Relate file.
 *
 * Each user's memory is separate (`userId`); each conversation has a
 * `sessionId`. Long-term memory (facts, preferences) is shared across a
 * user's conversations. Every method is a `suspend` function that does its
 * work on [dispatcher] (the IO dispatcher by default), so it is safe to call
 * from Android's main thread.
 *
 *     val memory = Memory.open("memory.rl", llm = myLlm, embedder = myEmbedder)
 *     memory.add("I'm allergic to peanuts.", userId = "alice")
 *     val context = memory.getContext("Any food I should avoid?", userId = "alice")
 *     memory.close()
 *
 * @property client The lower-level MemoryClient (all memory layers).
 */
class Memory private constructor(
    val client: MemoryClient,
    private val llmOrNull: ChatModel?,
    private val ontology: Ontology,
    private val dispatcher: CoroutineDispatcher,
) : AutoCloseable {

    /** The LLM used for extraction. */
    val llm: ChatModel get() = llmOrNull ?: error("This Memory has no LLM: pass llm to Memory.open to learn facts.")

    /**
     * Save messages to a conversation and learn from them.
     *
     * Each message is saved in order (short-term memory). Then, unless
     * [extract] is false, one LLM call per message extracts people, places,
     * facts and preferences: a change or correction ends the old fact, and
     * every fact must quote the message.
     *
     * @param messages The messages, e.g. listOf(ChatTurn("user", "..."), ChatTurn("assistant", "...")).
     * @param userId Whose memory, e.g. "alice".
     * @param sessionId The conversation; null starts a new one.
     * @param extract False saves the messages without the LLM (no facts).
     * @return The session, the saved messages, and what was learned.
     * @throws IllegalArgumentException If a message's role is not "user" or "assistant".
     */
    suspend fun add(
        messages: List<ChatTurn>,
        userId: String,
        sessionId: String? = null,
        extract: Boolean = true,
    ): AddResult = withContext(dispatcher) {
        messages.forEach { require(it.role == "user" || it.role == "assistant") { "message role must be \"user\" or \"assistant\", not '${it.role}'" } }
        val session = sessionId ?: newSessionId()
        require(!session.startsWith(SOURCE_SESSION_PREFIX)) { "session '$session' holds a source's text: use addSource to change it" }
        val saved = messages.map { client.shortTerm.addMessage(userId, session, it.role, it.content, it.createdAt) }
        val update = if (extract && saved.isNotEmpty()) {
            MemoryWriter(client, llm, userId, ontology = ontology).write(session, saved)
        } else {
            MemoryUpdate()
        }
        AddResult(session, saved, update)
    }

    /** Save one user message, e.g. "I'm allergic to peanuts.", and learn from it. */
    suspend fun add(text: String, userId: String, sessionId: String? = null, extract: Boolean = true): AddResult =
        add(listOf(ChatTurn("user", text)), userId, sessionId, extract)

    /**
     * Find what memory knows about a question: matching entities with their facts, and messages.
     *
     * No LLM call: entity names are matched by word, messages by meaning.
     *
     * @param query What to look for, e.g. "which hotel did my sister recommend?".
     * @param sessionId Search messages of this conversation only; null searches all.
     * @param limit The most entities and the most messages, e.g. 5.
     * @return Both lists best first; both empty if nothing matches.
     */
    suspend fun search(query: String, userId: String, sessionId: String? = null, limit: Int = 5): SearchResults =
        withContext(dispatcher) {
            SearchResults(
                entities = client.longTerm.entities.search(userId, query, limit = limit),
                messages = client.shortTerm.search(userId, query, sessionId = sessionId, limit = limit),
            )
        }

    /**
     * Return a memory block to put in the LLM's prompt for this question.
     *
     * Sections, each left out when empty: with [longTerm], the current facts
     * about the entities the question names (`<known_facts>`) and relevant
     * messages from the user's OTHER conversations
     * (`<from_other_conversations>`, dated and marked when out of date); then
     * the user's preferences, similar past tasks, and this conversation's
     * relevant older and recent messages. No LLM call.
     *
     * @param query The user's new message, e.g. "Any food I should avoid?".
     * @param sessionId The current conversation; null means none yet.
     * @param maxTokens The budget for this conversation's recent messages, e.g. 1000.
     * @param longTerm False gives only what the ready-made Agent sees (it
     *     reaches other conversations through tools instead).
     * @param limit The most entities and other-conversation messages to add, e.g. 5.
     */
    suspend fun getContext(
        query: String,
        userId: String,
        sessionId: String? = null,
        maxTokens: Int = 1000,
        longTerm: Boolean = true,
        limit: Int = 5,
    ): String = withContext(dispatcher) {
        val session = sessionId ?: ""
        val parts = mutableListOf<String>()
        if (longTerm) {
            val facts = client.longTerm.entities.search(userId, query, limit = limit).flatMap { it.facts }.distinct()
            if (facts.isNotEmpty()) parts += "<known_facts>\n" + facts.joinToString("\n") { "- $it" } + "\n</known_facts>"
            val hits = client.shortTerm.search(userId, query, limit = limit, excludeSessionId = sessionId?.ifEmpty { null })
            if (hits.isNotEmpty()) {
                val ended = client.longTerm.entities.endedFactsStatedIn(hits.map { it.message.id })
                // A note's or an email's words are named by their source, e.g. `note "Kyoto trip"`.
                val sources = client.sources.labels(userId, hits.map { it.sessionId })
                val lines = hits.map { h ->
                    val m = h.message
                    val day = if (m.createdAt != null) "[${m.createdAt.format(DAY)}] " else ""
                    "- $day${sources[h.sessionId] ?: m.role}: ${m.content}${outOfDateNote(ended[m.id].orEmpty())}"
                }
                parts += "<from_other_conversations>\n" + lines.joinToString("\n") + "\n</from_other_conversations>"
            }
        }
        parts += client.getContext(userId, session, query, maxTokens = maxTokens)
        parts.filter { it.isNotEmpty() }.joinToString("\n\n")
    }

    /**
     * Return what memory holds as true (and, if asked, what used to be true).
     *
     * @param about Only facts about this entity, e.g. "Anna" or "sister"
     *     (aliases work); null returns all of the user's facts.
     * @param includeEnded Also facts that changed or were corrected.
     * @return Facts like "Anna RECOMMENDED Hotel Granvia", current first. Empty if none.
     */
    suspend fun facts(userId: String, about: String? = null, includeEnded: Boolean = false): List<Relation> =
        withContext(dispatcher) {
            if (!about.isNullOrEmpty()) {
                client.longTerm.entities.relationsOf(userId, about, includeEnded)
            } else {
                client.longTerm.entities.userFacts(userId, includeEnded)
            }
        }

    /** Return the user's preferences ("dislikes apples"); current only unless [includeHistory]. */
    suspend fun preferences(userId: String, includeHistory: Boolean = false): List<Preference> =
        withContext(dispatcher) {
            val prefs = client.longTerm.preferences
            if (includeHistory) prefs.history(userId) else prefs.active(userId)
        }

    /**
     * Return one user's knowledge graph (entities, facts, preferences) as nodes and relationships, to draw.
     *
     * @param includeEnded Also facts and preferences that are no longer true.
     * @param limit The most rows read per part, e.g. 300; a large memory is cut.
     * @param includeTraces Also the latest answers (reasoning traces), with the entities their tools looked up.
     * @return The graph; empty if this user's memory has nothing yet.
     */
    suspend fun knowledgeGraph(
        userId: String,
        includeEnded: Boolean = false,
        includePreferences: Boolean = true,
        includeMessages: Boolean = false,
        limit: Int = 300,
        includeTraces: Boolean = false,
    ): KnowledgeGraph = withContext(dispatcher) {
        knowledgeGraph(client.db, userId, includeEnded, includePreferences, includeMessages, limit, includeTraces)
    }

    /**
     * Return one user's memory as the graph viewer's data (what [graphHtml] draws).
     *
     * No LLM call. Reads all of the user's entities, facts (current and ended),
     * preferences and chats; see [io.github.pramodthe.relatememory.memory.graphData].
     *
     * @return The data as JSON; its lists are empty for an empty memory.
     */
    suspend fun graphData(userId: String): JsonObject = withContext(dispatcher) { graphData(client.db, userId) }

    /**
     * Return one user's memory as an interactive graph, in one web page.
     *
     * The page needs no network. Show it in a WebView with JavaScript on
     * (`loadDataWithBaseURL(null, html, "text/html", "utf-8", null)`) or save it
     * as a file. Tap a person, place or arrow to see what memory knows and the
     * words it came from; step the timeline back to see memory as it was after an earlier chat.
     *
     * @param title Shown top left, e.g. "Alice's memory".
     * @param theme "light" or "dark"; null follows the system setting.
     * @param embedded True hides the title (when the page sits inside an app).
     * @return The HTML page.
     * @throws IllegalArgumentException If [theme] is not "light", "dark" or null.
     */
    suspend fun graphHtml(userId: String, title: String = "Memory graph", theme: String? = null, embedded: Boolean = false): String =
        withContext(dispatcher) { graphPage(graphData(client.db, userId), title, theme, embedded) }

    /**
     * Return the "maybe the same" pairs waiting for the user's answer.
     *
     * Memory merges two entities on its own only when the evidence is clear.
     * When it isn't ("sister" next to two named sisters, or "my brother" next
     * to Anna) it flags the pair: show these to the user and pass the answer to
     * [settleDuplicate].
     *
     * @return The pairs, oldest first, each with a few current facts of both. Empty if none.
     */
    suspend fun duplicates(userId: String): List<DuplicatePair> =
        withContext(dispatcher) { client.longTerm.resolver.pending(userId) }

    /**
     * Answer a "maybe the same" pair: merge the two ([same] = true), or keep them
     * apart for good. Different is remembered: no automatic rule merges or flags
     * the pair again (only the user saying so explicitly still can).
     *
     * @return What was done ("merged" with the kept name, or "different"); null if the pair no longer exists.
     */
    suspend fun settleDuplicate(userId: String, pair: DuplicatePair, same: Boolean): EntityMatch? =
        withContext(dispatcher) { client.longTerm.resolver.settle(userId, pair.aId, pair.bId, same) }

    /** Return one conversation's messages in order (empty if it doesn't exist). */
    suspend fun conversation(userId: String, sessionId: String): List<Message> =
        withContext(dispatcher) { client.shortTerm.getConversation(userId, sessionId) }

    /**
     * Return memory tools for an LLM with tool calling.
     *
     * The tools only read memory. Give [ToolKit.specs] to the LLM; when it asks
     * for a tool, call [ToolKit.run] and send back the call's `result`. Keep
     * the ToolCalls for [recordTurn].
     *
     * The summary tool (summarize_conversation) needs this memory's LLM;
     * without one it is left out of the specs.
     *
     * @param skipMessageIds Messages search should not return, e.g. the question being answered.
     */
    fun tools(userId: String, sessionId: String, skipMessageIds: Set<String> = emptySet()): ToolKit {
        val summarizer = llmOrNull?.let { ConversationSummarizer(client, it) }
        val specs = if (summarizer != null) TOOL_SPECS else TOOL_SPECS.filter { it["function"]?.jsonObject?.get("name")?.jsonPrimitive?.content != "summarize_conversation" }
        return ToolKit(specs, MemoryTools(client, sessionId, userId, skipIds = skipMessageIds, summarizer = summarizer), dispatcher)
    }

    /**
     * Record how a question was answered (reasoning memory), so similar ones reuse it.
     *
     * @param question The saved question ([AddResult.messages]).
     * @param reply The answer given, or the error if it failed.
     * @param calls The ToolCalls from [ToolKit.run]; empty if none.
     * @param startedAt When the turn began; null = now.
     * @return The trace id (for [setFeedback]).
     */
    suspend fun recordTurn(
        userId: String,
        sessionId: String,
        question: Message,
        reply: String,
        calls: List<ToolCall>,
        startedAt: OffsetDateTime? = null,
        success: Boolean = true,
    ): String = withContext(dispatcher) {
        recordTurn(client, userId, sessionId, question, reply, calls, startedAt ?: OffsetDateTime.now(ZoneOffset.UTC), success)
    }

    /** Mark an answer right ("up"), wrong ("down"), or clear it (null); false if the trace isn't this user's. */
    suspend fun setFeedback(userId: String, traceId: String, feedback: String?): Boolean =
        withContext(dispatcher) { client.reasoning.setFeedback(userId, traceId, feedback) }

    /** Return the ready-made chat agent for one user; [chat] null uses the memory's LLM. */
    fun agent(userId: String, chat: ChatModel? = null): Agent = Agent(client, chat ?: llm, userId = userId, ontology = ontology)

    // --- sources: notes, documents, emails ------------------------------------------

    /**
     * Save a note, document or email to memory and learn from it.
     *
     * The text is split into parts (paragraphs, at most [partChars] characters
     * each), saved as the source's messages (searchable by meaning at once),
     * then learned from one part at a time, as chat messages are: people,
     * places, things and facts, each fact with the words of the part that
     * state it, in the same graph as the user's chats.
     *
     * Saving the same id again with the same text and author learns nothing
     * new (only the title, kind and metadata are updated). With new text, what
     * the old text taught is forgotten first (see [deleteSource]).
     *
     * Who wrote it matters: author null means the user did (a note): its words
     * count as the user's, so it can change or correct facts and add
     * preferences. With an author ("Anna"), "I" in it is Anna; its facts are
     * stored, but it never ends a fact or adds a preference of the user.
     *
     * @param sourceId The app's own id for it, e.g. "note-42" or "gmail:18c2f0".
     * @param text Its text. Not limited: a long document is many parts and one LLM call per part.
     * @param userId Whose memory, e.g. "alice".
     * @param kind What it is, e.g. "note", "document", "email".
     * @param title Its title, e.g. "Kyoto trip"; shown with its words.
     * @param author Who wrote it, e.g. "Anna"; null if the user did.
     * @param createdAt When it was written; null means now.
     * @param metadata Small extras kept with it, e.g. mapOf("url" to "https://...").
     * @param extract False saves it without the LLM; learn later with [learnSource].
     * @param partChars The most characters in a part, e.g. 1200.
     * @return The source, its new parts, what was learned, and what forgetting the old
     *     text took out. `changed` is false when the text was the same.
     * @throws IllegalArgumentException If the text is blank or kind is empty.
     * @throws SecurityException If the id belongs to another user.
     */
    suspend fun addSource(
        sourceId: String,
        text: String,
        userId: String,
        kind: String = "document",
        title: String? = null,
        author: String? = null,
        createdAt: OffsetDateTime? = null,
        metadata: Map<String, String> = emptyMap(),
        extract: Boolean = true,
        partChars: Int = 1200,
    ): SourceResult = withContext(dispatcher) {
        val saved = client.sources.save(userId, sourceId, text, kind, title, author, createdAt, metadata, partChars)
        val update = if (extract && saved.parts.isNotEmpty()) learnParts(userId, saved.source, saved.parts) else MemoryUpdate()
        val source = client.sources.get(userId, sourceId) ?: saved.source
        SourceResult(source, saved.parts, saved.parts.isNotEmpty(), update, saved.removed)
    }

    /**
     * Learn from a source's parts saved with extract = false, in order.
     *
     * For apps that learn later or a little at a time (e.g. one part per call
     * while the app is in the foreground). A part whose LLM call fails stays to
     * be learned next time.
     *
     * @param sourceId e.g. "note-42".
     * @param userId Whose memory, e.g. "alice".
     * @param limit The most parts to learn from now, e.g. 1; null for all.
     * @return What was learned; empty if nothing was waiting.
     * @throws NoSuchElementException If the user has no source with this id.
     */
    suspend fun learnSource(sourceId: String, userId: String, limit: Int? = null): MemoryUpdate = withContext(dispatcher) {
        val source = client.sources.get(userId, sourceId) ?: throw NoSuchElementException("no source '$sourceId'")
        learnParts(userId, source, client.sources.pendingParts(userId, sourceId, limit))
    }

    /** Learn from parts one at a time, marking each learned unless its LLM call failed. */
    private suspend fun learnParts(userId: String, source: Source, parts: List<Message>): MemoryUpdate {
        val writer = MemoryWriter(client, llm, userId, ontology = ontology)
        var total = MemoryUpdate()
        for (part in parts) {
            val update = writer.write(source.sessionId, listOf(part))
            if (update.errors.isEmpty()) client.sources.markLearned(listOf(part.id))
            total = MemoryUpdate(
                entities = total.entities + update.entities,
                relations = total.relations + update.relations,
                preferenceChanges = total.preferenceChanges + update.preferenceChanges,
                entityMatches = total.entityMatches + update.entityMatches,
                errors = total.errors + update.errors,
                dropped = total.dropped + update.dropped,
                unsupported = total.unsupported + update.unsupported,
                endedFacts = total.endedFacts + update.endedFacts,
            )
        }
        return total
    }

    /**
     * Ends the facts whose planned ending has come.
     *
     * A change announced for later ("From 9 January my address will be ...") keeps the old fact current until then;
     * learning a message settles any that are due, and this does it without learning anything (call it when the app
     * starts, say: a day can pass with nothing learned).
     *
     * @param userId Whose memory, e.g. "alice".
     * @return How many facts ended now. 0 if none were due.
     */
    suspend fun settleEndings(userId: String): Int = withContext(dispatcher) { client.longTerm.entities.settleEndings(userId) }

    /**
     * Delete a source and forget everything that only it taught.
     *
     * A fact only it stated is removed; a fact it changed or corrected is
     * current again (unless something else replaced it too); a preference it
     * stated is removed and the one it replaced is current again; people,
     * places and things nothing else mentions are removed (never the user).
     * Facts other messages also state stay.
     *
     * @param sourceId e.g. "note-42".
     * @param userId Whose memory, e.g. "alice".
     * @return What was taken out; all zero if there was no such source.
     */
    suspend fun deleteSource(sourceId: String, userId: String): SourceRemoval =
        withContext(dispatcher) { client.sources.delete(userId, sourceId) }

    /** The user's sources, most recently saved first, each with its parts and how many wait to be learned. */
    suspend fun sources(userId: String): List<Source> = withContext(dispatcher) { client.sources.list(userId) }

    /**
     * Delete one conversation: its messages, summary and reasoning traces.
     *
     * Facts and preferences learned from it stay (preferences lose the quote of
     * the user's words). Limit: tool results recorded with answers in OTHER
     * conversations may still quote it; [forget] removes everything.
     */
    suspend fun deleteSession(userId: String, sessionId: String) = withContext(dispatcher) {
        client.shortTerm.deleteConversation(userId, sessionId)
        client.reasoning.deleteSessionTraces(userId, sessionId)
    }

    /** Delete everything of one user: conversations, facts, preferences, traces. Can't be undone. */
    suspend fun forget(userId: String) = withContext(dispatcher) { client.deleteUser(userId) }

    /** Close the memory file. Safe to call more than once. */
    override fun close() = client.close()

    companion object {
        /**
         * Open (or create) a memory file.
         *
         * @param path The memory file, e.g. a path in the app's files folder,
         *     or ":memory:" for a throwaway memory. Ignored if [config] is given.
         * @param llm The LLM that extracts facts; null means [add] only works with extract = false.
         * @param embedder Turns text into vectors; a file stays tied to the embedder it was first opened with.
         * @param tokens Null uses ApproxTokenCounter (about 4 characters per token).
         * @param ontology The allowed entity and fact types; null uses the built-in one.
         * @param dispatcher Where the work runs, e.g. Dispatchers.IO (the default).
         * @throws IllegalArgumentException If the file was made with a different embedder.
         * @throws ai.relatedb.RelateException If another program has the file open for writing.
         */
        suspend fun open(
            path: String = "memory.rl",
            llm: ChatModel? = null,
            embedder: Embedder,
            tokens: TokenCounter? = null,
            config: MemoryConfig? = null,
            ontology: Ontology? = null,
            dispatcher: CoroutineDispatcher = Dispatchers.IO,
        ): Memory = withContext(dispatcher) {
            val client = MemoryClient.open(config ?: MemoryConfig(databasePath = path), embedder, tokens)
            Memory(client, llm, ontology ?: loadDefaultOntology(), dispatcher)
        }

        /**
         * Open memory set up from environment variables (desktop and server use).
         *
         * Reads RELATE_DATABASE and VALUE_FACTS, the LLM from OPENAI_BASE_URL /
         * OPENAI_API_KEY / LLM_MODEL, and the embedder from EMBEDDING_MODEL
         * (default "text-embedding-3-small"), EMBEDDING_BASE_URL and
         * EMBEDDING_API_KEY (both default to the LLM's).
         *
         * @param path The memory file; null uses RELATE_DATABASE or "memory.rl".
         * @param env Where to read the variables, e.g. a map loaded from a .env file.
         */
        suspend fun fromEnv(path: String? = null, env: (String) -> String? = System::getenv): Memory {
            val embedder = OpenAIEmbedder(
                model = env("EMBEDDING_MODEL") ?: "text-embedding-3-small",
                apiKey = env("EMBEDDING_API_KEY") ?: env("OPENAI_API_KEY"),
                baseUrl = env("EMBEDDING_BASE_URL") ?: env("OPENAI_BASE_URL") ?: "https://api.openai.com/v1",
            )
            return open(config = MemoryConfig.fromEnv(path, env), embedder = embedder, llm = OpenAICompatibleLLM.fromEnv(env))
        }
    }
}
