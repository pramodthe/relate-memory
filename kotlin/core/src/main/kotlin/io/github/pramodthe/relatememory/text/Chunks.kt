package io.github.pramodthe.relatememory.text

// Sentence ends (. ! ? followed by space) and line breaks.
private val SENTENCE_END = Regex("""(?<=[.!?])\s+|\n+""")
private val WHITESPACE = Regex("""\s+""")

internal fun wordCount(text: String): Int = text.trim().split(WHITESPACE).count { it.isNotEmpty() }

/**
 * Split text into chunks of whole sentences, each about [maxWords] words or less.
 *
 * One embedding for a whole message blends everything it talks about, so a
 * detail mentioned in passing is diluted; a vector per chunk keeps each detail
 * findable. Short sentences next to each other are joined, so a chunk has
 * enough words to mean something ("Thanks!" alone carries nothing). A sentence
 * longer than [maxWords] stays whole: it is never cut mid-sentence.
 *
 * @param text The message text.
 * @param maxWords The most words a chunk collects from several sentences, e.g. 40.
 * @return The chunks in order. One chunk (the whole text, trimmed) for a short
 *     message; empty only for an empty text.
 */
fun splitIntoChunks(text: String, maxWords: Int = 40): List<String> {
    val sentences = text.split(SENTENCE_END).map { it.trim() }.filter { it.isNotEmpty() }
    val chunks = mutableListOf<String>()
    for (sentence in sentences) {
        if (chunks.isNotEmpty() && wordCount(chunks.last()) + wordCount(sentence) <= maxWords) {
            chunks[chunks.size - 1] = chunks.last() + " " + sentence
        } else {
            chunks.add(sentence)
        }
    }
    return chunks
}
