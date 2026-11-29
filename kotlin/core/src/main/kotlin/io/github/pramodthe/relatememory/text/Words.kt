package io.github.pramodthe.relatememory.text

/**
 * Words of a text, in any language, for name matching and search.
 *
 * A word is a run of letters, digits and combining marks (the vowel signs of
 * Hindi, the accents of decomposed Latin letters), so names in any script keep
 * their words. Lowercased like the full-text index. Text without spaces
 * between words (Japanese, Chinese) comes out as one word per run. The same
 * rules as the Python package's text/words.py (checked by the parity tests).
 */

/** The words the full-text index's English analyzer ignores; dropped before searching. */
val STOPWORDS: Set<String> = (
    "a an and are as at be but by for if in into is it no not of on or such that the their then " +
        "there these they this to was will with"
    ).split(" ").toSet()

private val WORD = Regex("[\\p{L}\\p{N}\\p{M}]+")

private fun isWordChar(codePoint: Int): Boolean = when (Character.getType(codePoint).toByte()) {
    Character.UPPERCASE_LETTER, Character.LOWERCASE_LETTER, Character.TITLECASE_LETTER,
    Character.MODIFIER_LETTER, Character.OTHER_LETTER,
    Character.DECIMAL_DIGIT_NUMBER, Character.LETTER_NUMBER, Character.OTHER_NUMBER,
    Character.NON_SPACING_MARK, Character.ENCLOSING_MARK, Character.COMBINING_SPACING_MARK -> true
    else -> false
}

/**
 * Split a text into lowercase words, in order (repeats kept).
 *
 * @param text Any text, e.g. "The Hotel-Granvia!".
 * @return Its words, e.g. ["the", "hotel", "granvia"]. Empty if it has none.
 */
fun words(text: String): List<String> = WORD.findAll(text.lowercase()).map { it.value }.toList()

/**
 * Is [phrase] in [text], not as part of a longer word?
 *
 * "anna" is in "ask anna." but not in "annabelle"; a phrase that starts or
 * ends with a symbol ("c++", "c#") needs no word break on that side. Both are
 * compared as given: lowercase them first to ignore case.
 *
 * @param text Where to look, e.g. "you could try c++ or rust".
 * @param phrase What to find, e.g. "c++".
 * @return True if it occurs as whole words. False for an empty phrase.
 */
fun hasWord(text: String, phrase: String): Boolean {
    if (phrase.isEmpty()) return false
    val first = isWordChar(phrase.codePointAt(0))
    val last = isWordChar(phrase.codePointBefore(phrase.length))
    var start = text.indexOf(phrase)
    while (start >= 0) {
        val end = start + phrase.length
        val before = start == 0 || !isWordChar(text.codePointBefore(start)) || !first
        val after = end == text.length || !isWordChar(text.codePointAt(end)) || !last
        if (before && after) return true
        start = text.indexOf(phrase, start + 1)
    }
    return false
}
