package io.github.pramodthe.relatememory.providers

/**
 * What memory needs from a token counter: how much text fits in the LLM's prompt.
 *
 * LLMs read text as tokens (word pieces), and their limits are in tokens.
 * Memory uses a counter to size the recent-messages window and to decide when
 * a conversation summary needs several parts.
 */
interface TokenCounter {
    /** Return the number of tokens in [text] (0 for empty text). */
    fun count(text: String): Int

    /** Return about the last [maxTokens] tokens of [text], with "..." in front if cut. */
    fun keepLast(text: String, maxTokens: Int): String
}

/**
 * Estimates tokens as characters / 4: no download, good for English text.
 *
 * Numbers, code, Japanese or emoji use more tokens per character, so an exact
 * tokenizer of the LLM's family is better there.
 */
class ApproxTokenCounter : TokenCounter {
    override fun count(text: String): Int = (text.length + CHARS_PER_TOKEN - 1) / CHARS_PER_TOKEN

    /**
     * Return about the last [maxTokens] tokens of [text], with "..." in front if cut.
     *
     * @param text Any text.
     * @param maxTokens The most tokens to keep, e.g. 200.
     * @return [text] unchanged if it fits, else its end, starting at a word boundary.
     */
    override fun keepLast(text: String, maxTokens: Int): String {
        val limit = maxTokens * CHARS_PER_TOKEN
        if (text.length <= limit) return text
        val tail = text.substring(text.length - limit)
        val space = tail.indexOf(' ')
        return "..." + (if (space in 0 until 20) tail.substring(space + 1) else tail).trimStart()
    }

    companion object {
        const val CHARS_PER_TOKEN = 4
    }
}
