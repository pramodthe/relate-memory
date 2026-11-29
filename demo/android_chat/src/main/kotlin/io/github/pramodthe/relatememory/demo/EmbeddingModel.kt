package io.github.pramodthe.relatememory.demo

import android.content.Context
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.io.RandomAccessFile

/**
 * The EmbeddingGemma model file: where it lives on the phone, and its download.
 *
 * 184 MB from Google's MediaPipe model storage, under the Gemma terms of use
 * (ai.google.dev/gemma/terms). Downloaded only when the user asks; never in the app.
 */
object EmbeddingModel {
    const val URL_STR = "https://storage.googleapis.com/mediapipe-models/text_embedder/embedding_gemma/int4int8/latest/embedding_gemma.task"
    const val SIZE_BYTES = 183_816_181L
    /** The SHA-256 of the version this app was tested with; "latest" may move on. */
    const val SHA256 = "913b7a1edc7c7c3d1da3979ec1d0648ed9e0a370f181bb59ab177ca4b97707ad"

    fun file(context: Context) = File(File(context.filesDir, "models").apply { mkdirs() }, "embedding_gemma.task")

    fun isReady(context: Context) = file(context).length() > 0

    /**
     * The model and its tokenizer, unpacked from the downloaded bundle (a zip:
     * gemma.tflite and sentencepiece.model) the first time they are needed.
     *
     * @return (the model file, the tokenizer file).
     */
    fun unpacked(context: Context): Pair<File, File> {
        val dir = File(File(context.filesDir, "models"), "embeddinggemma").apply { mkdirs() }
        val model = File(dir, "gemma.tflite")
        val tokenizer = File(dir, "sentencepiece.model")
        if (model.length() == 0L || tokenizer.length() == 0L) {
            for ((name, target) in listOf("gemma.tflite" to model, "sentencepiece.model" to tokenizer)) {
                val part = File(target.path + ".part")
                extract(file(context), name, part)
                check(part.renameTo(target)) { "could not unpack $name" }
            }
        }
        return model to tokenizer
    }

    /**
     * Copy one stored (uncompressed) file out of a zip, by its table of contents.
     *
     * The bundle starts with two zero bytes before its first zip header, which
     * Android's ZipFile refuses; its table of contents gives every file's
     * position, so the files are read from there.
     */
    private fun extract(zip: File, name: String, target: File) {
        RandomAccessFile(zip, "r").use { f ->
            fun u16(at: Long): Int { f.seek(at); return f.read() or (f.read() shl 8) }
            fun u32(at: Long): Long = u16(at).toLong() or (u16(at + 2).toLong() shl 16)
            // The end record: the last 22+ bytes, found by its signature.
            val tail = minOf(f.length(), 65_557L)
            val end = (f.length() - 22 downTo f.length() - tail).firstOrNull { u32(it) == 0x06054b50L }
                ?: error("not a zip file")
            var entry = u32(end + 16)
            repeat(u16(end + 10)) {
                check(u32(entry) == 0x02014b50L) { "broken zip table of contents" }
                val method = u16(entry + 10)
                val size = u32(entry + 20)
                val nameLength = u16(entry + 28)
                val skip = nameLength + u16(entry + 30) + u16(entry + 32)
                val header = u32(entry + 42)
                val entryName = ByteArray(nameLength).also { f.seek(entry + 46); f.readFully(it) }.toString(Charsets.UTF_8)
                if (entryName == name) {
                    check(method == 0) { "$name is compressed: only stored files are read" }
                    check(u32(header) == 0x04034b50L) { "broken zip entry for $name" }
                    val data = header + 30 + u16(header + 26) + u16(header + 28)
                    target.outputStream().use { out ->
                        f.seek(data)
                        val buffer = ByteArray(1 shl 16)
                        var left = size
                        while (left > 0) {
                            val n = f.read(buffer, 0, minOf(buffer.size.toLong(), left).toInt())
                            check(n > 0) { "$name is cut short" }
                            out.write(buffer, 0, n)
                            left -= n
                        }
                    }
                    return
                }
                entry += 46 + skip
            }
            error("$name is missing from the model bundle")
        }
    }

    /**
     * Download the model into the app's storage, then check it.
     *
     * @param onProgress Called with 0..1 as it downloads.
     * @return True if it matches the tested version; false if it is a newer one (kept anyway).
     * @throws java.io.IOException If the download fails; nothing is kept.
     */
    suspend fun download(context: Context, onProgress: (Float) -> Unit): Boolean = withContext(Dispatchers.IO) {
        val target = file(context)
        val part = File(target.path + ".part")
        try {
            val connection = (URL(URL_STR).openConnection() as HttpURLConnection).apply {
                connectTimeout = 15_000
                readTimeout = 30_000
            }
            val total = connection.contentLengthLong.takeIf { it > 0 } ?: SIZE_BYTES
            val digest = MessageDigest.getInstance("SHA-256")
            connection.inputStream.use { input ->
                part.outputStream().use { out ->
                    val buffer = ByteArray(1 shl 16)
                    var read = 0L
                    var shown = 0f
                    while (true) {
                        val n = input.read(buffer)
                        if (n < 0) break
                        out.write(buffer, 0, n)
                        digest.update(buffer, 0, n)
                        read += n
                        val progress = read.toFloat() / total
                        if (progress - shown >= 0.01f) { shown = progress; onProgress(progress) }
                    }
                }
            }
            check(part.renameTo(target)) { "could not save the model" }
            onProgress(1f)
            val sha = digest.digest().joinToString("") { "%02x".format(it) }
            Log.i("RelateMemory", "EmbeddingGemma downloaded: ${target.length()} bytes, sha256 $sha")
            sha == SHA256
        } finally {
            part.delete()
        }
    }
}
