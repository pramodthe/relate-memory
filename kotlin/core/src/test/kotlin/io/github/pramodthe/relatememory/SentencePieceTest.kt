package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.text.SentencePiece
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * The Kotlin tokenizer gives sentencepiece's ids, token for token
 * (expected ids from kotlin/scripts/make_spm_golden.py).
 */
class SentencePieceTest {
    internal fun check(model: SentencePiece, cases: List<kotlinx.serialization.json.JsonElement>) {
        for (case in cases) {
            val (text, expected) = case.jsonArray.let { it[0].jsonPrimitive.content to it[1].jsonArray.map { id -> id.jsonPrimitive.int } }
            assertEquals(expected, model.encode(text).toList(), "text: \"$text\"")
        }
    }

    @Test
    fun aTinyGemmaLikeModelMatchesSentencepiece() {
        val model = SentencePiece.load(javaClass.getResourceAsStream("/spm/tiny.model")!!.readBytes())
        val cases = Json.parseToJsonElement(javaClass.getResourceAsStream("/spm/tiny.json")!!.bufferedReader().readText()).jsonArray
        assertEquals(Triple(2, 1, 0), Triple(model.bosId, model.eosId, model.padId))
        check(model, cases)
    }
}
