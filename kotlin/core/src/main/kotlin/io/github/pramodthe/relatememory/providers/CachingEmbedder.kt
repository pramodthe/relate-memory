package io.github.pramodthe.relatememory.providers

/**
 * An embedder that remembers recent vectors, so the same text is embedded once.
 *
 * One chat turn embeds the same text several times: the question for past
 * tasks, for search and for its trace, and a one-sentence message again as its
 * own chunk. With an embeddings API each call can take seconds, so memory wraps
 * every embedder in this cache ([io.github.pramodthe.relatememory.memory.MemoryClient.open]).
 * The vectors are the same as without it; only repeated calls are saved.
 *
 * @param inner The embedder that makes the vectors.
 * @param maxEntries How many texts to remember, e.g. 512; the least recently used go first.
 */
class CachingEmbedder(val inner: Embedder, private val maxEntries: Int = 512) : Embedder {
    override val name: String get() = inner.name
    override val separateQueries: Boolean get() = inner.separateQueries

    private val cache = object : LinkedHashMap<String, List<Double>>(64, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, List<Double>>) = size > maxEntries
    }

    override suspend fun dimensions(): Int = inner.dimensions()

    /** Return the vector of a question: the inner model's question mode if it has one, cached apart from stored texts. */
    override suspend fun embedQuery(text: String): List<Double> {
        if (!inner.separateQueries) return embed(text)
        val key = QUERY_KEY + text
        synchronized(cache) { cache[key] }?.let { return it }
        val vector = inner.embedQuery(text)
        synchronized(cache) { cache[key] = vector }
        return vector
    }

    /** Return the vectors of [texts], asking [inner] only for texts not seen recently (in one request). */
    override suspend fun embedMany(texts: List<String>): List<List<Double>> {
        if (texts.isEmpty()) return emptyList()
        val found = HashMap<String, List<Double>>()
        synchronized(cache) { texts.forEach { text -> cache[text]?.let { found[text] = it } } }
        val missing = texts.distinct().filter { it !in found }
        if (missing.isNotEmpty()) {
            val vectors = inner.embedMany(missing)
            missing.zip(vectors).forEach { (text, vector) -> found[text] = vector }
            synchronized(cache) { missing.zip(vectors).forEach { (text, vector) -> cache[text] = vector } }
        }
        return texts.map { found.getValue(it) }
    }
}

// Questions are cached under this prefix, apart from the same text stored (a control character, so no text clashes).
private const val QUERY_KEY = "\u0001query:"
