# relate-memory with Google ADK

Three small apps that give a [Google ADK](https://google.github.io/adk-docs/)
agent long-term memory with relate-memory: one in Python, one in Kotlin on a
desktop JVM, one on an Android phone. Each is its own project and installs
relate-memory from GitHub, the way your app would.

All three do the same thing: in a first chat you tell the agent something,
then in a new chat (where the agent can't see the first one) you ask about
it, and the agent answers from memory.

| Folder | Runs on | What it is |
|---|---|---|
| [python/](python/) | Python 3.11+ | a script: two chats, then what memory learned |
| [kotlin/](kotlin/) | a desktop JVM (Java 21) | the same, as a Gradle app |
| [android/](android/) | an Android 12+ phone (arm64) | a chat app: send messages, start a new chat, see what memory learned and knows |

## What the integration adds

The agent is a normal ADK `LlmAgent`. relate-memory adds what memory knows to
its prompt each turn, gives it memory's tools, and saves and learns from each
turn:

```python
memory_service = RelateMemoryService(Memory.from_env("memory.rl"))
agent = memory_service.agent(model, instruction="You are a friendly travel assistant.")
runner = Runner(agent=agent, app_name="my_app", session_service=InMemorySessionService(),
                memory_service=memory_service)
```

```kotlin
val memoryService = RelateMemoryService(memory)
val agent = memoryService.agent(model, instruction = "You are a friendly travel assistant.")
val runner = InMemoryRunner(agent = agent, appName = "my_app", memoryService = memoryService)
```

More: [Google ADK in Python](../../README.md#google-adk) ·
[Google ADK in Kotlin](../../kotlin/README.md#google-adk).

## Settings

All three use any OpenAI-compatible API, from these settings:

| Setting | What it is |
|---|---|
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL` | the LLM: it answers, and learns facts from each turn |
| `EMBEDDING_MODEL`, `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY` | the embeddings memory searches with; by default OpenAI's `text-embedding-3-small`, with the LLM's base URL and key |

Python and the desktop app read them from the environment. The Android app
reads them when it is built (from the environment, or the repo's `.env`),
and they end up inside the app, so keep the built app to yourself.

## Python

```bash
cd examples/google-adk/python
pip install "relate-memory[adk] @ git+https://github.com/pramodthe/relate-memory@v0.3.0"
python agent.py
```

With `GOOGLE_API_KEY` set, it uses Gemini instead of the OpenAI-compatible
LLM. Output:

```
You: My sister Anna recommended Hotel Granvia in Kyoto.
Agent: Noted: your sister Anna recommends Hotel Granvia in Kyoto. ...

You: Which hotel did my sister recommend?
Agent: Your sister Anna recommended **Hotel Granvia** in Kyoto.

What memory learned: ['Anna SIBLING_OF user', 'Anna RECOMMENDED Hotel Granvia', 'Hotel Granvia LOCATED_IN Kyoto']
```

## Kotlin on a desktop JVM

```bash
cd examples/google-adk/kotlin
../../../kotlin/gradlew -p . run        # or your own Gradle 9
```

The same two chats and output as the Python script.

## Android

With a phone connected (USB debugging on) and the Android SDK set in
`local.properties` (`sdk.dir=...`) or `ANDROID_HOME`:

```bash
cd examples/google-adk/android
../../../kotlin/gradlew -p . :app:installDebug
```

Open **ADK + Memory**, tell it something, tap **New chat**, and ask about it.
After each answer, *Memory learned* shows the facts memory stored from that
turn; **Memory** lists everything it knows. The whole integration is in
[ChatViewModel.kt](android/app/src/main/kotlin/io/github/pramodthe/relatememory/adkexample/ChatViewModel.kt);
[MainActivity.kt](android/app/src/main/kotlin/io/github/pramodthe/relatememory/adkexample/MainActivity.kt)
is the screen.

A model server on your computer (for example a local embedding server) can
be reached from the phone with `adb reverse tcp:8765 tcp:8765` and
`EMBEDDING_BASE_URL=http://127.0.0.1:8765/v1`: the app allows plain HTTP to
`127.0.0.1` only.

## Tested

With DeepSeek-V4.1-Flash as the LLM and a local all-MiniLM-L6-v2 embedding
server, each app installed from GitHub only: all three learned *Anna
RECOMMENDED Hotel Granvia* in the first chat and answered "Your sister Anna
recommended Hotel Granvia in Kyoto" in the second. The Android app ran on a
Snapdragon 8 Elite phone.
