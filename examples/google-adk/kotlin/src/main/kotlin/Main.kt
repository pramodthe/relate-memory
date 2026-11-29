/*
 * A Google ADK (for Kotlin) agent with relate-memory: it learns in one chat and remembers in the next.
 *
 *     ./gradlew run      (or, from this repo: ../../../kotlin/gradlew -p . run)
 *
 * The model: any OpenAI-compatible API from OPENAI_API_KEY, OPENAI_BASE_URL and
 * LLM_MODEL (ADK's own ChatCompletions). Memory is set up from the environment
 * too (Memory.fromEnv): the same LLM learns facts, and EMBEDDING_MODEL,
 * EMBEDDING_BASE_URL and EMBEDDING_API_KEY choose the embeddings. Memory goes
 * to adk_example.rl.
 */
import com.google.adk.kt.models.openai.ChatCompletions
import com.google.adk.kt.runners.InMemoryRunner
import com.google.adk.kt.sessions.SessionKey
import com.google.adk.kt.types.Content
import com.google.adk.kt.types.HttpOptions
import com.google.adk.kt.types.Part
import io.github.pramodthe.relatememory.Memory
import io.github.pramodthe.relatememory.adk.RelateMemoryService
import kotlinx.coroutines.runBlocking
import kotlin.system.exitProcess

const val APP = "travel_assistant"
const val USER = "alice"

fun main() {
    runBlocking {
        Memory.fromEnv("adk_example.rl").use { memory ->
            val memoryService = RelateMemoryService(memory)
            val model = ChatCompletions(
                name = System.getenv("LLM_MODEL"), apiKey = System.getenv("OPENAI_API_KEY"),
                httpOptions = HttpOptions(baseUrl = System.getenv("OPENAI_BASE_URL")),
            )
            // An LlmAgent with memory in its prompt, memory's tools, and learning after each turn.
            val agent = memoryService.agent(model, instruction = "You are a friendly travel assistant.")
            val runner = InMemoryRunner(agent = agent, appName = APP, memoryService = memoryService)

            for (text in listOf(
                "My sister Anna recommended Hotel Granvia in Kyoto.", // chat 1: something to remember
                "Which hotel did my sister recommend?",               // chat 2: a new conversation
            )) {
                val session = runner.sessionService.createSession(SessionKey(APP, USER, null))
                println("\nYou: $text")
                runner.runAsync(userId = USER, sessionId = session.key.id!!, newMessage = Content(role = "user", parts = listOf(Part(text = text))))
                    .collect { event ->
                        val reply = event.content?.parts.orEmpty().filter { it.thought != true }.mapNotNull { it.text }.joinToString(" ")
                        if (event.author != "user" && !event.partial && reply.isNotBlank()) println("Agent: $reply")
                    }
            }
            println("\nWhat memory learned: ${memory.facts(memoryService.memoryUserId(APP, USER))}")
        }
    }
    exitProcess(0) // the model's HTTP client keeps threads alive
}
