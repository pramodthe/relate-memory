package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.text.SentencePiece
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * Gemma's real tokenizer gives sentencepiece's ids too. Runs only where
 * make_spm_golden.py was given Gemma's sentencepiece.model (GEMMA_SPM): the
 * model can't be in the repo. Mac only (not copied to the phone tests).
 */
class SentencePieceGemmaTest {
    @Test
    fun gemmasTokenizerMatchesSentencepiece() {
        // Only where Gemma's tokenizer was given to make_spm_golden.py (it can't be in the repo).
        val golden = File("build/spm-gemma.json")
        assumeTrue(golden.exists(), "run make_spm_golden.py with GEMMA_SPM to check Gemma's tokenizer")
        val data = Json.parseToJsonElement(golden.readText()).jsonObject
        val modelFile = File(data["model"]!!.jsonPrimitive.content)
        assumeTrue(modelFile.exists())
        val model = SentencePiece.load(modelFile.readBytes())
        assertEquals(262144, model.size)
        assertEquals(Triple(2, 1, 0), Triple(model.bosId, model.eosId, model.padId))
        SentencePieceTest().check(model, data["cases"]!!.jsonArray)
    }
}
