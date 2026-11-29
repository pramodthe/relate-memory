package io.github.pramodthe.relatememory.text

import java.util.PriorityQueue

/**
 * A SentencePiece BPE tokenizer: text in, token ids out, as Google's
 * sentencepiece library encodes it, for running an embedding model on the
 * device (EmbeddingGemma reads Gemma's `sentencepiece.model`).
 *
 * What it does, in sentencepiece's order: spaces become "▁" (and a "▁" is put
 * first if the model asks for it); the model's user-defined pieces
 * (`<start_of_turn>`...) are kept whole; every other character starts as its
 * own piece, and the pair whose joined text is in the vocabulary with the best
 * score is joined, again and again (on a tie, the leftmost); a piece not in the
 * vocabulary becomes its UTF-8 bytes ("<0xC3>"), or the unknown id.
 *
 * Limits: BPE models with no text normalization only (Gemma's); a model with
 * another normalizer or a unigram model is refused, since its tokens would
 * differ. Checked token for token against sentencepiece (tests).
 *
 * @property bosId The start-of-text id (Gemma: 2); -1 if the model has none.
 * @property eosId The end-of-text id (Gemma: 1); -1 if none.
 * @property padId The padding id (Gemma: 0); -1 if none.
 */
class SentencePiece private constructor(
    private val ids: Map<String, Int>,
    private val scores: FloatArray,
    private val mergeable: BooleanArray,
    private val userDefined: Map<String, Int>,
    private val longestUserDefined: Int,
    private val byteIds: IntArray,
    private val unkId: Int,
    private val addDummyPrefix: Boolean,
    private val escapeWhitespace: Boolean,
    val bosId: Int,
    val eosId: Int,
    val padId: Int,
) {
    /** How many pieces the vocabulary has, e.g. 262144. */
    val size: Int get() = scores.size

    /**
     * Encode a text into token ids, without the start and end marks.
     *
     * @param text Any text, e.g. "Which hotel did my sister recommend?".
     * @return The ids, in order. Empty for an empty text.
     */
    fun encode(text: String): IntArray {
        if (text.isEmpty()) return IntArray(0)
        var normalized = if (escapeWhitespace) text.replace(" ", SPACE) else text
        if (addDummyPrefix) normalized = SPACE + normalized

        // 1. The first pieces: user-defined pieces whole, otherwise one character each.
        val pieces = ArrayList<String>()
        val fixed = ArrayList<Boolean>() // user-defined: never joined with a neighbour
        var i = 0
        while (i < normalized.length) {
            val match = longestUserDefinedAt(normalized, i)
            if (match != null) {
                pieces += match; fixed += true; i += match.length
            } else {
                val end = i + Character.charCount(normalized.codePointAt(i))
                pieces += normalized.substring(i, end); fixed += false; i = end
            }
        }

        // 2. Join the best-scoring pair again and again (a linked list, and a queue of candidate pairs).
        val n = pieces.size
        val text0 = arrayOfNulls<String>(n).also { for (k in 0 until n) it[k] = pieces[k] }
        val prev = IntArray(n) { it - 1 }
        val next = IntArray(n) { if (it + 1 < n) it + 1 else -1 }
        val queue = PriorityQueue<Pair>(compareByDescending<Pair> { it.score }.thenBy { it.left })
        fun propose(left: Int, right: Int) {
            if (left < 0 || right < 0 || fixed[left] || fixed[right]) return
            val joined = text0[left] + text0[right]
            val id = ids[joined] ?: return
            if (!mergeable[id]) return
            queue += Pair(left, right, scores[id], joined)
        }
        for (k in 0 until n - 1) propose(k, k + 1)
        while (queue.isNotEmpty()) {
            val top = queue.poll()
            // Skip pairs whose pieces changed since they were proposed.
            if (text0[top.left] == null || text0[top.right] == null || next[top.left] != top.right ||
                text0[top.left] + text0[top.right] != top.joined
            ) continue
            text0[top.left] = top.joined
            text0[top.right] = null
            val after = next[top.right]
            next[top.left] = after
            if (after >= 0) prev[after] = top.left
            propose(prev[top.left], top.left)
            propose(top.left, after)
        }

        // 3. Ids: a piece in the vocabulary, else its bytes, else the unknown id.
        val out = ArrayList<Int>()
        var k = 0
        while (k >= 0 && k < n) {
            val piece = text0[k]!!
            val id = if (fixed[k]) userDefined.getValue(piece) else ids[piece]
            when {
                id != null && (fixed[k] || mergeable[id]) -> out += id
                byteIds.isNotEmpty() -> piece.toByteArray(Charsets.UTF_8).forEach { b -> out += byteIds[b.toInt() and 0xFF] }
                else -> out += unkId
            }
            k = next[k]
        }
        return out.toIntArray()
    }

    private fun longestUserDefinedAt(s: String, start: Int): String? {
        if (userDefined.isEmpty()) return null
        for (length in minOf(longestUserDefined, s.length - start) downTo 1) {
            val candidate = s.substring(start, start + length)
            if (candidate in userDefined) return candidate
        }
        return null
    }

    private class Pair(val left: Int, val right: Int, val score: Float, val joined: String)

    companion object {
        private const val SPACE = "▁" // "▁", sentencepiece's mark for a space

        // Piece types in the model file (sentencepiece_model.proto).
        private const val NORMAL = 1
        private const val UNKNOWN = 2
        private const val USER_DEFINED = 4
        private const val BYTE = 6

        /**
         * Read a tokenizer from a `sentencepiece.model` file's bytes.
         *
         * @throws IllegalArgumentException If the model isn't BPE, or normalizes text
         *     (its tokens would not match).
         */
        fun load(bytes: ByteArray): SentencePiece {
            val pieces = ArrayList<String>()
            val scores = ArrayList<Float>()
            val types = ArrayList<Int>()
            var modelType = 1
            var bos = -1; var eos = -1; var pad = -1; var unk = 0
            var addDummyPrefix = true
            var escapeWhitespace = true
            var charsmap = 0
            val model = Proto(bytes, 0, bytes.size)
            while (model.more()) {
                val (field, wire) = model.tag()
                when {
                    field == 1 && wire == 2 -> { // a piece: {1: text, 2: score, 3: type}
                        val p = model.message()
                        var text = ""; var score = 0f; var type = NORMAL
                        while (p.more()) {
                            val (f, w) = p.tag()
                            when {
                                f == 1 && w == 2 -> text = p.string()
                                f == 2 && w == 5 -> score = p.float()
                                f == 3 && w == 0 -> type = p.varint().toInt()
                                else -> p.skip(w)
                            }
                        }
                        pieces += text; scores += score; types += type
                    }
                    field == 2 && wire == 2 -> { // trainer spec: model type and special ids
                        val t = model.message()
                        while (t.more()) {
                            val (f, w) = t.tag()
                            when {
                                f == 3 && w == 0 -> modelType = t.varint().toInt()
                                f == 40 && w == 0 -> unk = t.varint().toInt()
                                f == 41 && w == 0 -> bos = t.varint().toInt()
                                f == 42 && w == 0 -> eos = t.varint().toInt()
                                f == 43 && w == 0 -> pad = t.varint().toInt()
                                else -> t.skip(w)
                            }
                        }
                    }
                    field == 3 && wire == 2 -> { // normalizer spec
                        val nm = model.message()
                        while (nm.more()) {
                            val (f, w) = nm.tag()
                            when {
                                f == 2 && w == 2 -> charsmap = nm.bytes().size
                                f == 3 && w == 0 -> addDummyPrefix = nm.varint() != 0L
                                f == 5 && w == 0 -> escapeWhitespace = nm.varint() != 0L
                                else -> nm.skip(w)
                            }
                        }
                    }
                    else -> model.skip(wire)
                }
            }
            require(modelType == 2) { "only BPE sentencepiece models are supported (this one is type $modelType)" }
            require(charsmap == 0) { "only models without text normalization are supported" }
            val ids = HashMap<String, Int>(pieces.size * 2)
            val userDefined = HashMap<String, Int>()
            val byteIds = IntArray(256) { -1 }
            pieces.forEachIndexed { id, text ->
                when (types[id]) {
                    NORMAL -> ids.putIfAbsent(text, id)
                    USER_DEFINED -> { userDefined[text] = id; ids.putIfAbsent(text, id) }
                    BYTE -> Regex("<0x([0-9A-Fa-f]{2})>").matchEntire(text)?.let { byteIds[it.groupValues[1].toInt(16)] = id }
                    UNKNOWN -> unk = id
                }
            }
            return SentencePiece(
                ids = ids,
                scores = scores.toFloatArray(),
                // A join may form a normal or a user-defined piece (as in sentencepiece).
                mergeable = BooleanArray(pieces.size) { types[it] == NORMAL || types[it] == USER_DEFINED },
                userDefined = userDefined,
                longestUserDefined = userDefined.keys.maxOfOrNull { it.length } ?: 0,
                byteIds = if (byteIds.all { it >= 0 }) byteIds else IntArray(0),
                unkId = unk, addDummyPrefix = addDummyPrefix, escapeWhitespace = escapeWhitespace,
                bosId = bos, eosId = eos, padId = pad,
            )
        }
    }

    /** A minimal protocol-buffers reader: just what the model file needs. */
    private class Proto(private val b: ByteArray, private var pos: Int, private val end: Int) {
        fun more() = pos < end
        fun varint(): Long {
            var result = 0L; var shift = 0
            while (true) {
                val byte = b[pos++].toInt() and 0xFF
                result = result or ((byte and 0x7F).toLong() shl shift)
                if (byte and 0x80 == 0) return result
                shift += 7
            }
        }
        fun tag(): kotlin.Pair<Int, Int> { val t = varint().toInt(); return (t ushr 3) to (t and 7) }
        fun bytes(): ByteArray { val n = varint().toInt(); return b.copyOfRange(pos, pos + n).also { pos += n } }
        fun string(): String { val n = varint().toInt(); return String(b, pos, n, Charsets.UTF_8).also { pos += n } }
        fun message(): Proto { val n = varint().toInt(); return Proto(b, pos, pos + n).also { pos += n } }
        fun float(): Float {
            val bits = (b[pos].toInt() and 0xFF) or ((b[pos + 1].toInt() and 0xFF) shl 8) or
                ((b[pos + 2].toInt() and 0xFF) shl 16) or ((b[pos + 3].toInt() and 0xFF) shl 24)
            pos += 4
            return java.lang.Float.intBitsToFloat(bits)
        }
        fun skip(wire: Int) {
            when (wire) {
                0 -> varint()
                1 -> pos += 8
                2 -> { val length = varint().toInt(); pos += length } // read the length first: it moves pos
                5 -> pos += 4
                else -> error("unsupported protobuf wire type $wire")
            }
        }
    }
}
