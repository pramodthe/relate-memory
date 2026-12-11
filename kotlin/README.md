# relate-memory for Kotlin

The same agent memory as the Python package, for Kotlin on the JVM and Android. It works the same way: one Relate file, the same Cypher
queries and the same prompts, so a memory file works with both languages.

**Status:** the library and its tests run on desktop JVMs (macOS, Linux,
Windows) and on Android phones (arm64, Android 12+): the same tests pass on
both. Relate has no official Android build yet, so it is built from source
(see [Relate on Android](#relate-on-android)). The packages come from this repo on GitHub (see [Install](#install)).

## Install

Three packages (Java 21), group `io.github.pramodthe`, version `0.3.1`:

| Package | What it is |
|---|---|
| `relate-memory-core` | the memory (JVM); add Relate's client `ai.relatedb:relate` next to it |
| `relate-memory-android` | core plus Relate built for Android (arm64, Android 12+), in one package |
| `relate-memory-adk` | memory for Google ADK for Kotlin (brings core and ADK; see [Google ADK](#google-adk)) |

They come from this repo on GitHub (its `maven` branch is a Maven folder), so
add it to your repositories, in `settings.gradle.kts`:

```kotlin
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven("https://raw.githubusercontent.com/pramodthe/relate-memory/maven") // relate-memory
    }
}
```

Then, in the app's `build.gradle.kts`:

```kotlin
dependencies {
    // A desktop or server JVM:
    implementation("io.github.pramodthe:relate-memory-core:0.3.1")
    implementation("ai.relatedb:relate:1.4.0")
    // Or an Android app (no separate Relate):
    implementation("io.github.pramodthe:relate-memory-android:0.3.1")
    // With Google ADK, add:
    implementation("io.github.pramodthe:relate-memory-adk:0.3.1")
}
```

To build them yourself (e.g. to try a change in your app), put them in your
local Maven repository and add `mavenLocal()` to your app's repositories:

```bash
git clone https://github.com/pramodthe/relate-memory
cd relate-memory/kotlin
./gradlew :core:test :adk:test               # offline, no Android needed
./gradlew publishToMavenLocal                # all three into ~/.m2 (Android: build Relate first, below)
RELATE_MEMORY_JVM_ONLY=1 ./gradlew publishToMavenLocal   # core and adk only
```

[examples/google-adk](../examples/google-adk/) has separate apps (desktop and Android) that use
only the packages.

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
| `graph_html`, `graph_data` | `graphHtml`, `graphData` (the memory graph viewer) |
| `duplicates`, `settle_duplicate` | `duplicates`, `settleDuplicate` |
| `add_source`, `learn_source`, `delete_source`, `sources` | `addSource`, `learnSource`, `deleteSource`, `sources` (notes, documents, emails: see the [main README](../README.md#notes-documents-and-emails)) |

Notes, documents and emails, from your app's own connectors:

```kotlin
memory.addSource("note-42", noteText, userId = "alice", kind = "note", title = "Kyoto trip")
memory.addSource("gmail:18c2f0", emailText, userId = "alice", kind = "email", author = "Anna", createdAt = sentAt)
memory.deleteSource("gmail:18c2f0", userId = "alice")    // forgets what only it taught

// On a phone: save now (searchable at once), learn a part at a time later.
memory.addSource("doc-7", pdfText, userId = "alice", kind = "document", extract = false)
memory.learnSource("doc-7", userId = "alice", limit = 1)
```
| `delete_session`, `forget`, `close` | `deleteSession`, `forget`, `close` |

## Memory graph viewer

`memory.graphHtml(userId)` returns the memory graph viewer, the same offline
page as Python's `graph_html`, filled with this user's memory. On Android,
show it in a WebView:

```kotlin
val html = memory.graphHtml(userId, theme = if (dark) "dark" else "light", embedded = true)
WebView(context).apply {
    // Full size: with "wrap content" the page collapses to nothing.
    layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
    settings.javaScriptEnabled = true
    loadDataWithBaseURL(null, html, "text/html", "utf-8", null)
}
```

On a phone the details open as a sheet when you tap something. The phone
demo's Graph tab is exactly this ([GraphScreen.kt](../demo/android_chat/src/main/kotlin/io/github/pramodthe/relatememory/demo/GraphScreen.kt)).

## Google ADK

With Google's Agent Development Kit for Kotlin (`com.google.adk:google-adk-kotlin-core`,
JVM and Android), relate-memory is an ADK memory service: the `:adk` module
(`./gradlew :adk:test`, `./gradlew :adk:jar`). It is the same integration as
Python's `relate_memory.integrations.adk`:

```kotlin
val memoryService = RelateMemoryService(Memory.open("memory.rl", llm = myLlm, embedder = myEmbedder))
val agent = memoryService.agent(
    // Any OpenAI-compatible API (ADK's own ChatCompletions), or a Gemini model.
    model = ChatCompletions(name = "my-model", apiKey = key, httpOptions = HttpOptions(baseUrl = url)),
    instruction = "You are a helpful assistant.",
)
val runner = InMemoryRunner(agent = agent, appName = "my_app", memoryService = memoryService)
```

`agent()` is a plain ADK `LlmAgent` with three things added: ADK's
`PreloadMemoryTool`, memory's tools, and `rememberTurn` as its after-agent
callback. To build your own `LlmAgent`, add those three yourself (`tools()`,
`agentInstruction(...)`, `rememberTurn`). A complete app:
[examples/google-adk](../examples/google-adk/) (a desktop app and a small Android app).

- **Recall:** ADK's `PreloadMemoryTool` and `LoadMemoryTool` get the current
  facts and preferences that match, how similar questions were answered
  before, and the matching messages from earlier chats, dated. A message is
  marked when what it said, or what an answer relied on, has since changed;
  an answer the user marked 👍 says so, and one marked 👎 is never shown
  again. `tools()` adds memory's own tools.
- **Learning:** `rememberTurn` saves each turn, learns facts and preferences
  from it, and records how it was answered (reasoning memory, 👍/👎 with
  `setFeedback`). `addSessionToMemory(session)` works too.
- Each ADK user has their own memory, per app (`shareAcrossApps = true` for
  one memory across apps). `deleteMemory(appName, userId, id)` removes a
  message (ADK for Kotlin's memory interface has no delete of its own).
- `agent(..., onRemembered = { turn -> })` is called after each turn with what
  was saved and learned and the turn's trace id (for 👍/👎).
  `openSession(sessions, appName, userId, sessionId)` starts an ADK session
  with a chat's earlier messages from memory (ADK's in-memory sessions are
  gone after a restart; memory keeps every chat).
- **Android:** an app that depends on `:adk` gets ADK's Android build (it keeps
  sessions with Room and AppSearch). Two of Google's libraries ship the same
  metadata file, so add `packaging { resources.excludes += listOf("META-INF/INDEX.LIST",
  "META-INF/DEPENDENCIES") }` to the app.
- The live evaluation runs the 15 evaluation scenarios through an ADK agent
  on a real LLM: `RELATE_MEMORY_LIVE=1 ./gradlew :adk:test --tests '*LiveAdkEvaluation*'`
  (the LLM from `.env`; embeddings from `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL`).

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
(Gemini Nano, EmbeddingGemma, LiteRT-LM), the graph analytics (PageRank and
topics: the memory graph viewer works them out in the page instead), and a
package on Maven Central (the packages come from this repo on GitHub).
