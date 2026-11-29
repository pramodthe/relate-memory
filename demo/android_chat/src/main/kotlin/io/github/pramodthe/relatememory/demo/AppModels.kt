package io.github.pramodthe.relatememory.demo

import io.github.pramodthe.relatememory.providers.ChatModel
import io.github.pramodthe.relatememory.providers.Embedder
import io.github.pramodthe.relatememory.providers.OpenAICompatibleLLM
import io.github.pramodthe.relatememory.providers.OpenAIEmbedder

/** The LLM and the embedder the app uses, from the settings built into the app (see build.gradle.kts). */
object AppModels {
    /**
     * Return the chat model, which also learns facts.
     *
     * @throws IllegalStateException If the app was built without OPENAI_API_KEY and LLM_MODEL.
     */
    fun llm(): ChatModel {
        check(BuildConfig.LLM_API_KEY.isNotEmpty() && BuildConfig.LLM_MODEL.isNotEmpty()) {
            "No LLM settings: put OPENAI_API_KEY and LLM_MODEL in the repo's .env and build again."
        }
        return OpenAICompatibleLLM(BuildConfig.LLM_MODEL, BuildConfig.LLM_API_KEY, BuildConfig.LLM_BASE_URL)
    }

    /** Return the embedder; a known vector size saves a slow size check at every start. */
    fun embedder(): Embedder = OpenAIEmbedder(
        BuildConfig.EMBEDDING_MODEL, BuildConfig.EMBEDDING_API_KEY, BuildConfig.EMBEDDING_BASE_URL,
        knownDimensions = BuildConfig.EMBEDDING_DIMENSIONS.takeIf { it > 0 },
    )
}
