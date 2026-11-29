package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.memory.MIN_SCORE

import java.io.File

/**
 * Where memory is stored, and memory options.
 *
 * The embedder and token counter are objects, passed to [Memory] directly;
 * see the `providers` package.
 *
 * @property databasePath The Relate file holding the memory graph, e.g.
 *     "memory.rl" (created on first use). A relative path is made absolute
 *     from the working folder; ":memory:" is a throwaway in-memory database.
 *     On Android, pass a path inside the app's files folder.
 * @property valueFacts Also store times, dates, amounts and counts as facts
 *     ("meeting SCHEDULED_AT 2024-03-22 16:30"). Experimental, off by default.
 * @property searchMinScore How similar a message must be to come back from
 *     search, 0 to 1 ((1 + cosine) / 2), e.g. 0.6. Each embedding model uses
 *     the scale differently: 0.6 was measured for all-MiniLM-L6-v2; measure
 *     again for another model.
 */
data class MemoryConfig(
    val databasePath: String = "memory.rl",
    val valueFacts: Boolean = false,
    val searchMinScore: Double = MIN_SCORE,
) {
    /** The path as the database opens it: "~" expanded, relative paths made absolute. */
    val resolvedPath: String
        get() {
            if (databasePath == ":memory:") return databasePath
            val expanded = if (databasePath == "~" || databasePath.startsWith("~/")) {
                System.getProperty("user.home") + databasePath.substring(1)
            } else {
                databasePath
            }
            return File(expanded).absoluteFile.normalize().path
        }

    companion object {
        /**
         * Read the settings from environment variables.
         *
         * RELATE_DATABASE is the memory file (default memory.rl in the working
         * folder); VALUE_FACTS "true" turns value facts on.
         *
         * @param databasePath Use this file instead of RELATE_DATABASE, e.g. a test file.
         * @return The settings. Nothing is required.
         */
        fun fromEnv(databasePath: String? = null, env: (String) -> String? = System::getenv): MemoryConfig =
            MemoryConfig(
                databasePath = databasePath ?: env("RELATE_DATABASE") ?: "memory.rl",
                valueFacts = env("VALUE_FACTS")?.lowercase() == "true",
                searchMinScore = env("SEARCH_MIN_SCORE")?.toDoubleOrNull() ?: MIN_SCORE,
            )
    }
}

/**
 * An OpenAI-compatible LLM server.
 *
 * @property baseUrl The API address, e.g. "https://api.openai.com/v1" or
 *     "http://10.0.2.2:11434/v1".
 * @property apiKey The key, e.g. from the app's settings; null sends none.
 * @property model The model name, e.g. "gpt-4o-mini".
 * @property temperature The default randomness, 0 to 2, e.g. 0.3.
 */
data class LLMSettings(
    val baseUrl: String = "https://api.openai.com/v1",
    val apiKey: String?,
    val model: String,
    val temperature: Double = 0.3,
) {
    override fun toString(): String =
        "LLMSettings(baseUrl=$baseUrl, apiKey=${if (apiKey == null) "null" else "***"}, model=$model, temperature=$temperature)"

    companion object {
        /**
         * Read OPENAI_BASE_URL, OPENAI_API_KEY, LLM_MODEL and LLM_TEMPERATURE.
         *
         * @throws IllegalStateException If OPENAI_API_KEY or LLM_MODEL is not set.
         */
        fun fromEnv(env: (String) -> String? = System::getenv): LLMSettings {
            val apiKey = env("OPENAI_API_KEY")
            val model = env("LLM_MODEL")
            check(!apiKey.isNullOrEmpty() && !model.isNullOrEmpty()) {
                "Set OPENAI_API_KEY and LLM_MODEL (e.g. in a .env file). See .env.example."
            }
            return LLMSettings(
                baseUrl = env("OPENAI_BASE_URL") ?: "https://api.openai.com/v1",
                apiKey = apiKey,
                model = model,
                temperature = env("LLM_TEMPERATURE")?.toDouble() ?: 0.3,
            )
        }
    }
}
