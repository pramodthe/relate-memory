package io.github.pramodthe.relatememory.demo

import android.content.Context
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import io.github.pramodthe.relatememory.providers.Embedder
import io.github.pramodthe.relatememory.text.SentencePiece
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlin.math.sqrt

/**
 * EmbeddingGemma 300M running on the phone's GPU (LiteRT), as memory's embedder.
 *
 * No network and no cost per call: about 115 ms a text on a Snapdragon 8 Elite's
 * GPU at full precision (the CPU, used where there is no usable GPU, about 0.25 s
 * with 6 threads). Vectors match Google's MediaPipe pipeline for this model
 * (cosine 0.999 on the GPU, 1.000 on the CPU). The model
 * reads a window of 512 tokens, made by Gemma's own tokenizer
 * ([SentencePiece]); a longer text is cut to fit (memory also embeds each
 * message's sentence-sized chunks, so the rest can still be found). Questions
 * and stored texts get the model's prompts ("task: search result | query: ...",
 * "title: none | text: ..."), so [separateQueries] is true. The 768 numbers are
 * cut to the first 256 (the model is trained so a prefix still works:
 * Matryoshka) and scaled to length 1.
 */
class GemmaEmbedder(private val context: Context) : Embedder {
    override val name = "embeddinggemma-300m@$DIMENSIONS"
    override val separateQueries = true

    private val lock = Mutex() // one run at a time: the model's buffers are shared
    private var loaded: Loaded? = null
    private var timedCalls = 0
    private var totalMs = 0L

    /** "GPU" or "CPU": where the model runs, once loaded. */
    var accelerator: String? = null; private set

    /** The average time of one embedding so far, in milliseconds; null before the first. */
    val averageMs: Double? get() = if (timedCalls == 0) null else totalMs.toDouble() / timedCalls

    override suspend fun dimensions() = DIMENSIONS

    override suspend fun embedMany(texts: List<String>): List<List<Double>> = texts.map { vectorOf(DOCUMENT + it) }

    override suspend fun embedQuery(text: String): List<Double> = vectorOf(QUERY + text)

    private class Loaded(
        val env: Environment, val model: CompiledModel, val tokenizer: SentencePiece,
        val inputs: List<TensorBuffer>, val outputs: List<TensorBuffer>,
    )

    private fun load(): Loaded {
        val (modelFile, tokenizerFile) = EmbeddingModel.unpacked(context)
        val tokenizer = SentencePiece.load(tokenizerFile.readBytes())
        // The GPU at full precision (in half precision this model overflows: NaN), if it
        // gives sound numbers on this phone; else the CPU.
        gpu(modelFile.path, tokenizer)?.let { return it }
        val env = Environment.create()
        val threads = minOf(6, Runtime.getRuntime().availableProcessors())
        val options = CompiledModel.Options(Accelerator.CPU).apply { cpuOptions = CompiledModel.CpuOptions(numThreads = threads) }
        val model = CompiledModel.create(modelFile.path, options, env)
        accelerator = "CPU"
        return Loaded(env, model, tokenizer, model.createInputBuffers(0), model.createOutputBuffers(0))
    }

    // The model on the GPU, or null if this phone has no usable GPU or its numbers are not sound.
    private fun gpu(path: String, tokenizer: SentencePiece): Loaded? {
        val env = Environment.create()
        return try {
            val options = CompiledModel.Options(Accelerator.GPU).disableAutoFallbackToCpu().apply {
                gpuOptions = CompiledModel.GpuOptions(precision = CompiledModel.GpuOptions.Precision.FP32)
            }
            val model = CompiledModel.create(path, options, env)
            val loaded = Loaded(env, model, tokenizer, model.createInputBuffers(0), model.createOutputBuffers(0))
            loaded.inputs[0].writeInt(tokens(tokenizer, DOCUMENT + "A short test sentence."))
            model.run(loaded.inputs, loaded.outputs, 0)
            if (loaded.outputs[0].readFloat().all { it.isFinite() }) {
                accelerator = "GPU"
                loaded
            } else {
                Log.i("RelateMemory", "EmbeddingGemma: the GPU gives NaN on this phone; using the CPU")
                model.close(); env.close(); null
            }
        } catch (error: Exception) {
            Log.i("RelateMemory", "EmbeddingGemma: no usable GPU (${error.message}); using the CPU")
            env.close()
            null
        }
    }

    /** The model's input for a text: start mark, its tokens (cut to fit), end mark, then padding. */
    internal fun tokens(tokenizer: SentencePiece, text: String): IntArray {
        val ids = tokenizer.encode(text)
        val kept = minOf(ids.size, WINDOW - 2)
        return IntArray(WINDOW) { i ->
            when {
                i == 0 -> tokenizer.bosId
                i <= kept -> ids[i - 1]
                i == kept + 1 -> tokenizer.eosId
                else -> tokenizer.padId
            }
        }
    }

    // The vector of a text that already has its prompt.
    private suspend fun vectorOf(text: String): List<Double> = withContext(Dispatchers.Default) {
        lock.withLock {
            val m = loaded ?: load().also { loaded = it }
            val started = System.nanoTime()
            m.inputs[0].writeInt(tokens(m.tokenizer, text))
            m.model.run(m.inputs, m.outputs, 0)
            val full = m.outputs[0].readFloat()
            totalMs += (System.nanoTime() - started) / 1_000_000
            timedCalls++
            unit(full.copyOf(DIMENSIONS))
        }
    }

    /** Free the model's memory (it loads again on the next call). */
    fun close() {
        loaded?.let { it.model.close(); it.env.close() }
        loaded = null
    }

    companion object {
        /** How many of the model's numbers are kept per vector. */
        const val DIMENSIONS = 256

        /** The model's window, in tokens. */
        const val WINDOW = 512

        /** EmbeddingGemma's prompts for a search question and a stored text. */
        const val QUERY = "task: search result | query: "
        const val DOCUMENT = "title: none | text: "

        private fun unit(v: FloatArray): List<Double> {
            val length = sqrt(v.sumOf { it.toDouble() * it })
            return if (length == 0.0) v.map { it.toDouble() } else v.map { it / length }
        }
    }
}
