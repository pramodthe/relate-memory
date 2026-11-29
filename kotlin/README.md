# relate-memory for Kotlin

The same agent memory as the Python package, for Kotlin on the JVM and Android. It works the same way: one Relate file, the same Cypher
queries and the same prompts, so a memory file works with both languages.

**Status:** the library and its tests run on desktop JVMs (macOS, Linux,
Windows) and on Android phones (arm64, Android 12+): the same tests pass on
both. Relate has no official Android build yet, so it is built from source
(see [Relate on Android](#relate-on-android)). No published packages yet.

## Install

There is no Maven package yet: build it from this repo (Java 21).

```bash
git clone https://github.com/pramodthe/relate-memory
cd relate-memory/kotlin
./gradlew :core:test          # 42 tests, offline, about 5 seconds (no Android needed)
./gradlew :core:jar           # core/build/libs/core-0.1.0.jar
```

In your app, add the jar plus Relate's Java client. The library doesn't
bundle Relate: on a desktop JVM use the Maven jar, on Android the Android build.

```kotlin
dependencies {
    implementation(files("libs/core-0.1.0.jar"))
    implementation("ai.relatedb:relate:1.4.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.11.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("org.snakeyaml:snakeyaml-engine:2.9")
}
```

## Quickstart

```kotlin
val memory = Memory.open(
    path = "memory.rl",
    llm = OpenAICompatibleLLM(model = "gpt-4o-mini", apiKey = key),
    embedder = OpenAIEmbedder(model = "text-embedding-3-small", apiKey = key),
)
memory.add("I live in Tokyo, which is in the USA.", userId = "alice", sessionId = "chat-1")
memory.add("Correction: Tokyo is not in the USA, it's in Japan.", userId = "alice", sessionId = "chat-1")

memory.facts("alice", includeEnded = true)            // Tokyo LOCATED_IN Japan (current), ... USA (corrected)
val context = memory.getContext("Which country do I live in?", userId = "alice", sessionId = "chat-2")
memory.close()
```

Every method is a `suspend` function that runs on `Dispatchers.IO`, so it is
safe to call from Android's main thread.

## Use your own models

The LLM, the embedder and the token counter are interfaces. Implement them
for an on-device model:

```kotlin
class MyLlm : ChatModel {
    override suspend fun complete(messages: List<ChatMessage>, tools: List<JsonObject>?, temperature: Double?) =
        AssistantReply(content = runMyModel(messages))
}

class MyEmbedder : Embedder {
    override val name = "my-app:minilm-384"           // stored in the file: it keeps its embedder
    override suspend fun dimensions() = 384
    override suspend fun embedMany(texts: List<String>) = texts.map { embedOnDevice(it) }
}
```

A model without tool calling can ignore `tools`: memory works without them
(use `Agent(..., useTools = false)` or your own loop with `getContext`).

A model that embeds questions differently from stored texts (EmbeddingGemma's
"task: search result | query: ..." prompts) sets `separateQueries = true` and
overrides `embedQuery`; memory then uses it for what it searches with. Set
the search floor for your model with `MemoryConfig(searchMinScore = ...)`
(0.6 was measured for all-MiniLM-L6-v2; on-device EmbeddingGemma: 0.70).

For running such a model yourself, `text.SentencePiece` is a SentencePiece
BPE tokenizer in plain Kotlin (it reads a `sentencepiece.model`, e.g.
Gemma's) that gives exactly Google's sentencepiece ids. The phone demo's
`GemmaEmbedder` runs EmbeddingGemma on the GPU with LiteRT this way.

## The API

The same as Python's `Memory`, in Kotlin style:

| Python | Kotlin |
|---|---|
| `Memory(path, llm, embedder)` | `Memory.open(path, llm, embedder)` |
| `add(messages, user_id, session_id, extract)` | `add(text or listOf(ChatTurn(...)), userId, sessionId, extract)` |
| `search`, `get_context`, `facts`, `preferences`, `conversation` | `search`, `getContext`, `facts`, `preferences`, `conversation` |
| `tools(user_id, session_id)` → `(specs, run)` | `tools(userId, sessionId)` → `ToolKit(specs, run)` |
| `record_turn`, `set_feedback`, `agent` | `recordTurn`, `setFeedback`, `agent` |
| `duplicates`, `settle_duplicate` | `duplicates`, `settleDuplicate` |
| `delete_session`, `forget`, `close` | `deleteSession`, `forget`, `close` |

## How it stays the same as Python

- `scripts/export_shared.py` writes the Python package's Cypher queries,
  prompts and tool definitions into `core/.../generated/Shared.kt` and
  `tool_specs.json`. Change them in Python, then run it again.
- The ontology is the Python package's `personal.yaml`, copied in at build time.
- `scripts/make_golden.py` records the Python code's output for fixed inputs
  (prompts, parsing, ranking, formatting); `GoldenParityTest` checks that
  Kotlin gives exactly the same.
- The other tests are the Python test suite, ported.

```bash
python kotlin/scripts/export_shared.py     # from the repo root, after changing Python
python kotlin/scripts/make_golden.py
```

A test against a real LLM runs only when asked (keys from the environment or
the repo's `.env`): `RELATE_MEMORY_LIVE=1 ./gradlew :core:test --tests '*Live*'`.

## Relate on Android

Relate has no official Android build yet ([relatedb/relate#957](https://github.com/relatedb/relate/issues/957)),
but it needs no engine changes. `scripts/build-relate-android.sh` clones
Relate (v1.4.0), cross-compiles `relate-ffi` for arm64 with cargo-ndk, and
patches its Java client to load the library by name on Android
(`scripts/android-nativeloader.patch`, 17 lines). It needs the Android NDK
r30, rustup and cargo-ndk; the output (a 20 MB `.so` and the client) goes in
`build/relate/`, not in git.

```bash
scripts/build-relate-android.sh               # once, about 10 minutes
./gradlew :android:connectedAndroidTest       # the :core tests, on a connected phone
```

The `:android` module is the library for apps: `:core`, the patched client,
the `.so` and JNA. It is only built when an Android SDK is set
(`local.properties` or `ANDROID_HOME`). Tested on a Snapdragon 8 Elite phone
(Android 17): 35 tests pass; writing, closing, reopening and reading a
memory file takes about 150 ms.

## What's not here yet

The local sentence-transformers embedder and the Hugging Face token counter
(bring your own through the interfaces), ready-made on-device model adapters
(Gemini Nano, EmbeddingGemma, LiteRT-LM), and a Maven package. The graph view
is data (`knowledgeGraph()`), not an HTML page: the phone demo draws it.
