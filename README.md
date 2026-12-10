# relate-memory

[![tests](https://github.com/pramodthe/relate-memory/actions/workflows/tests.yml/badge.svg)](https://github.com/pramodthe/relate-memory/actions/workflows/tests.yml)
[![release](https://img.shields.io/github/v/release/pramodthe/relate-memory)](https://github.com/pramodthe/relate-memory/releases)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Long-term memory for AI agents, stored as a graph in **one local file**
([Relate](https://relatedb.ai), an embedded graph database: no server, no
account). Give it the conversation, and the user's notes, documents and
emails; it remembers the people, places and things in them, the facts about
them **as they change over time**, the user's preferences, and how earlier
questions were answered.

For **Python** and for **Kotlin on the JVM and Android**, with an integration
for **Google's Agent Development Kit (ADK)** in both. The two languages use
the same Cypher queries and the same prompts, so they behave alike and share
memory files.

```bash
pip install "relate-memory @ git+https://github.com/pramodthe/relate-memory@v0.2.1"
```

```python
from relate_memory import Memory

with Memory("memory.rl") as memory:                      # uses OPENAI_API_KEY
    memory.add("My sister Anna recommended Hotel Granvia in Kyoto.", user_id="alice")
    print(memory.get_context("Which hotel did my sister recommend?", user_id="alice"))
```

```kotlin
// repositories: maven("https://raw.githubusercontent.com/pramodthe/relate-memory/maven")
// dependencies: implementation("io.github.pramodthe:relate-memory-android:0.2.1")
val memory = Memory.open(path, llm = OpenAICompatibleLLM("gpt-4o-mini", key), embedder = OpenAIEmbedder(apiKey = key))
memory.add("My sister Anna recommended Hotel Granvia in Kyoto.", userId = "alice")
println(memory.getContext("Which hotel did my sister recommend?", userId = "alice"))
```

## What makes it different

- **Facts change, history stays.** "I left Acme and joined Google" ends the
  old fact as *changed*; "Tokyo is in Japan, not the USA" ends it as
  *corrected* (never true). Nothing is deleted, so "where did I work
  before?" still works, and old messages that said the old thing are marked
  out of date.
- **Every fact is traced to the words that said it.** The extraction LLM
  must quote the message; code checks the quote is really there, so an
  invented fact can't be stored.
- **People and things are merged carefully.** "My sister" finds Anna; "the
  Granvia" and "Hotel Granvia" become one place; "my brother" is not merged
  into the named sister. When memory isn't sure two names are the same, it
  asks the user instead of guessing.
- **Notes, documents and emails go into the same graph.** A note's "I moved
  to Osaka" ends "I live in Tokyo", just as a chat message would. In an email
  from Anna, "I moved to Kobe" is about Anna, and it never changes the user's
  own facts. Edit or delete the note, and what only it taught is forgotten
  (Tokyo is current again).
- **It learns how it answers** (reasoning memory). A similar later question
  is shown the tool calls that worked (about 25% fewer tool calls in our
  test). An answer the user marks 👎 is never shown to the agent again; one
  marked 👍 is labelled as confirmed.
- **Local and simple.** One `.rl` file per memory, each user's memory kept
  apart, any OpenAI-compatible LLM, or your own model (on a phone, too).

## Contents

- [How it works](#how-it-works)
- [Python](#python): [install](#install), [quickstart](#quickstart), [use it in your agent](#use-it-in-your-agent), [notes, documents and emails](#notes-documents-and-emails), [Google ADK](#google-adk), [memory graph viewer](#memory-graph-viewer), [API](#api), [graph analytics](#graph-analytics)
- [Kotlin and Android](#kotlin-and-android)
- [How well it works](#how-well-it-works)
- [Demos](#demos) · [Tests](#tests) · [Repository](#repository) · [Contributing](#contributing)

More docs: [how it works, in detail](docs/how-it-works.md) ·
[using it in your own agent](docs/agent-guide.md) ·
[Kotlin and Android](kotlin/README.md) · [examples](examples/README.md)

## How it works

Facts are nodes in a graph, linked to the people and things they are about,
to the message that stated them, and to the fact that replaced them. This is
what the two messages "I live in Tokyo, which is in the USA." and
"Correction: Tokyo is not in the USA, it's in Japan." leave in memory:

```mermaid
graph LR
  m1["chat 1: 'I live in Tokyo, which is in the USA.'"] -- STATES --> f1
  m2["chat 2: 'Correction: Tokyo is not in the USA, it's in Japan.'"] -- STATES --> f2
  tokyo((Tokyo)) -- SUBJECT_OF --> f1["LOCATED_IN<br/>ended: corrected"]
  f1 -- OBJECT --> usa((USA))
  tokyo -- SUBJECT_OF --> f2["LOCATED_IN<br/>current"]
  f2 -- OBJECT --> japan((Japan))
  f1 -. SUPERSEDED_BY .-> f2
```

The old fact is kept with a `valid_until` time and marked as corrected, so
"Do I live in the USA?" gets "No, Tokyo is in Japan", and "where did I work
before?" works after a job change.

Each chat turn goes through four steps:

1. **Recall** (no LLM call): the current facts about the people and places
   the message names, the user's preferences, how similar questions were
   answered before, and matching messages from earlier chats (dated, and
   marked when out of date) go into the agent's prompt.
2. **Answer:** the agent's LLM answers, and can call memory's tools if the
   prompt isn't enough (`search_memory`, `get_entity_relations`,
   `get_entity_mentions`, `find_entities`, `get_preference_history`,
   `summarize_conversation`).
3. **Learn** (one LLM call per message): the turn's messages are saved, and
   the LLM extracts people, places, facts and preferences, each with a quote
   from the message. A change or correction ends the old fact.
4. **Remember how it answered:** the question, the answer and the tool calls
   that led to it are kept as a reasoning trace, with the user's 👍 or 👎.

Details: [docs/how-it-works.md](docs/how-it-works.md).

## Python

### Install

Python 3.10 or newer (3.11+ for Google ADK). From GitHub (no PyPI needed), at
a release tag:

```bash
pip install "relate-memory @ git+https://github.com/pramodthe/relate-memory@v0.2.1"
pip install "relate-memory[adk] @ git+https://github.com/pramodthe/relate-memory@v0.2.1"   # with Google ADK
```

Each [GitHub release](https://github.com/pramodthe/relate-memory/releases) also
has the wheel, to install from a file. Or clone it to read, run and change it:

```bash
git clone https://github.com/pramodthe/relate-memory && cd relate-memory
pip install -e ".[local,app,dev]"
```

Extras: `local` (a local embedding model and exact tokenizer, no
embeddings API, installs PyTorch), `app` (the Streamlit chat app), `adk`
(the Google ADK integration), `dev` (tests).

### Quickstart

```python
from relate_memory import Memory, OpenAICompatibleLLM, OpenAIEmbedder

memory = Memory(
    "memory.rl",                                          # or ":memory:" for a throwaway memory
    llm=OpenAICompatibleLLM(model="gpt-4o-mini"),         # extracts facts (any OpenAI-compatible API)
    embedder=OpenAIEmbedder(model="text-embedding-3-small"),
)

# 1. Save a conversation; memory learns from it (one LLM call per message).
result = memory.add([
    {"role": "user", "content": "I live in Tokyo, which is in the USA."},
    {"role": "assistant", "content": "Noted!"},
], user_id="alice", session_id="chat-1")

memory.add("Correction: Tokyo is not in the USA, it's in Japan.", user_id="alice", session_id="chat-1")

# 2. Later, in another conversation: what memory knows (no LLM call).
memory.facts("alice", include_ended=True)
#   Tokyo LOCATED_IN Japan            (current)
#   Tokyo LOCATED_IN USA              (ended: corrected, replaced by Tokyo LOCATED_IN Japan)
memory.search("where does she live?", user_id="alice")      # matching entities + messages
context = memory.get_context("Which country do I live in?", user_id="alice", session_id="chat-2")
# -> preferences, known facts, relevant messages from other chats, this chat's messages:
#    paste it into your LLM's system prompt.

memory.close()
```

Without code changes, `Memory.from_env()` reads `OPENAI_API_KEY`,
`OPENAI_BASE_URL`, `LLM_MODEL`, `RELATE_DATABASE` and `EMBEDDER` /
`EMBEDDING_MODEL` (see `.env.example`).

**Offline / no embeddings API:** `pip install ".[local]"` and pass
`embedder=LocalEmbedder()` (all-MiniLM-L6-v2, runs locally). A memory file
stays tied to the embedder it was made with (it refuses another one, since
vectors from two models can't be compared).

A model that embeds questions differently from stored texts (EmbeddingGemma:
`LocalEmbedder("google/embeddinggemma-300m")`) gets its query and document
prompts automatically. The search floor, `MemoryConfig(search_min_score=0.6)`,
was measured for all-MiniLM-L6-v2: another model may need its own.

### Use it in your agent

Two ways, both shown in `examples/own_agent.py` and [docs/agent-guide.md](docs/agent-guide.md):

1. **Context in the prompt:** before answering, put
   `memory.get_context(question, user_id, session_id)` in the system
   prompt; after answering, `memory.add([question, answer], ...)`.
2. **Memory as tools:** `specs, run = memory.tools(user_id, session_id)`
   gives OpenAI-format tool definitions (search messages, facts about an
   entity, mentions, preference history, conversation summary) and the
   function that runs them. Record each turn with `memory.record_turn(...)`
   so similar questions later reuse what worked.

Or use the ready-made agent: `memory.agent("alice").handle_turn("chat-1", "Hi!")`.

### Notes, documents and emails

Your app's connectors read the user's notes, files or mail; `add_source`
puts each one in memory, next to the user's chats:

```python
memory.add_source("note-42", note_text, user_id="alice", kind="note", title="Kyoto trip")
memory.add_source("gmail:18c2f0", email_text, user_id="alice", kind="email",
                  title="Moving!", author="Anna", created_at=sent_at)

memory.add_source("note-42", edited_text, user_id="alice", kind="note")   # edited: learns again
memory.delete_source("gmail:18c2f0", user_id="alice")                    # forgets what only it taught
memory.sources("alice")                                                   # what memory has, newest first
```

- **The text is split into parts** (paragraphs, at most 1,200 characters
  each), saved and searchable at once, then learned from like chat messages:
  one LLM call per part, and every fact quotes the part that states it.
  Search results, the agent's tools and the graph viewer name the source
  (`note "Kyoto trip"`, `email "Moving!" from Anna`).
- **Who wrote it matters.** `author=None` means the user did: a note counts
  as the user's own words, so it can change or correct facts and add
  preferences. With an author, "I" is that person. Their facts are stored
  (as said by a source, not by the user), but they never end a fact or add a
  preference of the user.
- **The same id again** with the same text learns nothing new; with new text,
  memory first forgets what the old text taught. `delete_source` removes the
  facts and preferences only that source stated, makes current again a fact
  it had ended, and removes people and places nothing else mentions. Facts
  that a chat (or another source) also stated stay.
- **Learn later:** `add_source(..., extract=False)` only saves (and makes it
  searchable); `learn_source(id, user_id, limit=1)` learns a few parts at a
  time, e.g. while the app is open. A part whose LLM call failed waits there
  to be learned again.

Each source's id is the app's own (a note id, a mail id), kept per user.
Structured records (a calendar event, a contact) are better written as facts
directly than read by an LLM; that isn't in the package yet.

### Google ADK

With Google's [Agent Development Kit](https://google.github.io/adk-docs/),
relate-memory is an ADK memory service (`pip install "relate-memory[adk]"`,
Python 3.11+; complete apps for Python, a desktop JVM and Android in [examples/google-adk](examples/google-adk/)):

```python
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from relate_memory import Memory
from relate_memory.integrations.adk import RelateMemoryService

memory_service = RelateMemoryService(Memory("memory.rl"))
agent = memory_service.agent("gemini-2.5-flash",        # or OpenAILlm(model=, api_key=, base_url=)
                             instruction="You are a helpful assistant.")
runner = Runner(agent=agent, app_name="my_app", session_service=InMemorySessionService(),
                memory_service=memory_service)
```

`agent()` is a plain ADK `LlmAgent` with three things added: ADK's
`preload_memory`, memory's tools, and `remember_turn` as its after-agent
callback. To build your own `LlmAgent` (sub-agents, more callbacks), add
those three yourself (`tools()`, `instruction()`, `remember_turn`).

- **Recall:** ADK's `preload_memory` and `load_memory` get the current facts
  and preferences that match, how similar questions were answered before,
  and the matching messages from earlier chats, dated. A message is marked
  when what it said, or what an answer relied on, has since changed; an
  answer the user marked 👍 says so, and one marked 👎 is never shown again.
- **Learning:** `remember_turn` saves each turn, learns facts and preferences
  from it, and records how it was answered (reasoning memory, 👍/👎 with
  `set_feedback`). `add_session_to_memory(session)` works too.
- **Users:** each ADK user has their own memory, per app
  (`share_across_apps=True` for one memory across apps).
- **For your app:** `agent(..., on_remembered=f)` calls `f` after each turn
  with what was saved and learned and the turn's trace id (for 👍/👎).
  `open_session(...)` starts an ADK session with a chat's earlier messages
  from memory (ADK's in-memory sessions are gone after a restart; memory
  keeps every chat).
- **Kotlin:** the same integration for ADK for Kotlin (JVM and Android):
  [kotlin/README.md](kotlin/README.md#google-adk).

### Memory graph viewer

See what memory knows as an interactive graph: the people, places and things,
linked by the facts about them. Facts that changed or were corrected stay as
dashed history; tapping anything shows the exact words it came from, with the
chat and date; a timeline replays memory chat by chat; and the agent's
answers can be shown with the user's 👍/👎.

```python
memory.show_graph("alice")                      # opens it in the browser
html = memory.graph_html("alice", theme="dark") # one offline page: save it, or show it in
                                                # a notebook (IPython.display.HTML) or Streamlit (components.html)
```

It is one self-contained page (no network, no libraries). The Kotlin package
ships the same page and fills it with the same data (`memory.graphHtml(userId)`,
for an Android WebView), so it looks the same everywhere.

### API

| Method | What it does |
|---|---|
| `Memory(path, llm=, embedder=, tokens=, config=, ontology=)` | open or create a memory file |
| `add(messages, user_id, session_id=None, extract=True)` | save messages; extract entities, facts, preferences (returns what was learned) |
| `search(query, user_id, session_id=None, limit=5)` | matching entities with facts, and similar messages |
| `get_context(query, user_id, session_id=None, max_tokens=1000)` | a prompt-ready memory block |
| `facts(user_id, about=None, include_ended=False)` | current facts (and history), all or about one entity |
| `preferences(user_id, include_history=False)` | the user's preferences |
| `conversation(user_id, session_id)` | one conversation's messages |
| `tools(user_id, session_id)` | memory tools for an LLM with tool calling |
| `record_turn(...)`, `set_feedback(user_id, trace_id, "up"/"down"/None)` | reasoning memory |
| `agent(user_id)` | the ready-made chat agent |
| `graph_html(user_id, title=, theme=, embedded=)`, `show_graph(user_id)`, `graph_data(user_id)` | the memory graph viewer: an interactive offline page, and the data it draws |
| `analyze(user_id)` | graph analytics: most important entities (PageRank) and topics (Louvain) |
| `similar_entities(user_id)` | entities in similar places in the graph (FastRP + kNN): possible duplicates to check |
| `duplicates(user_id)`, `settle_duplicate(user_id, pair, same)` | the "maybe the same" pairs memory wasn't sure about, and the user's answer: same merges them, different keeps them apart for good |
| `add_source(source_id, text, user_id, kind=, title=, author=, created_at=, metadata=, extract=True)` | save a note, document or email and learn from it; the same id with new text replaces what it taught |
| `learn_source(source_id, user_id, limit=None)`, `delete_source(source_id, user_id)`, `sources(user_id)` | learn the parts saved with `extract=False`; forget a source; list them |
| `delete_session(user_id, session_id)`, `forget(user_id)`, `close()` | delete and close |

Lower-level building blocks (`MemoryClient`, `MemoryWriter`, `MemoryTools`,
`Agent`) are exported too.

### Graph analytics

Relate has no graph algorithm library, and one user's graph is small, so
memory runs these itself, in plain Python, in milliseconds
(`relate_memory/memory/analytics.py`; checked against networkx in the tests):

- **PageRank**: which entities matter most (`memory.analyze(user_id).entities`).
- **Louvain**: topics, groups of entities linked more to each other than to
  the rest (`.communities`). The Streamlit graph colors entities by topic and
  sizes them by importance.
- **FastRP + kNN**: entities whose surroundings look alike
  (`memory.similar_entities(user_id)`). On synthetic duplicates it ranks the
  twin first 59% of the time, against 35% for counting shared neighbours;
  on real memories it mostly finds look-alikes (two things bought for the
  same dog), so treat its pairs as suggestions to check, not merges.

Python only for now.

## Kotlin and Android

The same memory as a Kotlin library ([kotlin/](kotlin/)): `suspend`
functions that run off the main thread, the same API in Kotlin style
(`add`, `search`, `getContext`, `facts`, `tools`, `recordTurn`,
`setFeedback`, `knowledgeGraph`...). The LLM and the embedder are small
interfaces (`ChatModel`, `Embedder`), so an app can plug in an on-device
model; an OpenAI-compatible client is included.

Three packages (Java 21), installed from this repo on GitHub:

| Package | What it is |
|---|---|
| `relate-memory-core` | the memory, for a desktop or server JVM (macOS, Linux, Windows); add Relate's client `ai.relatedb:relate:1.4.0` next to it |
| `relate-memory-android` | core plus Relate built for Android (arm64, Android 12+), in one package |
| `relate-memory-adk` | memory for Google ADK for Kotlin (brings core and ADK) |

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven("https://raw.githubusercontent.com/pramodthe/relate-memory/maven")
    }
}

// build.gradle.kts
dependencies {
    implementation("io.github.pramodthe:relate-memory-android:0.2.1") // Android, Relate included
    implementation("io.github.pramodthe:relate-memory-adk:0.2.1")     // with Google ADK
}
```

Relate has no official Android build yet
([relatedb/relate#957](https://github.com/relatedb/relate/issues/957)), so
`relate-memory-android` includes one built from Relate's source by
`kotlin/scripts/build-relate-android.sh` (no engine changes; Relate's
Apache-2.0 license is inside the package). Tested on a Snapdragon 8 Elite
phone, where search runs with EmbeddingGemma on the phone's GPU.

Quickstart, the Google ADK integration, using your own models, and how it
stays in step with Python: [kotlin/README.md](kotlin/README.md). A complete
Kotlin app and a small Android app with Google ADK: [examples/google-adk](examples/google-adk/).

## How well it works

### The evaluation: 15 scenarios, five setups

Each scenario is a short story told to the agent in one or more chats (it
learns from them), followed by questions asked in new chats with learning
switched off. An answer is right if it says what it should and nothing it
must not (for example, it must mention Japan). Then the graph is checked
with Cypher for what was stored, for example that the USA fact was ended as
corrected. Each scenario has its own user. Every run used the same LLM,
DeepSeek-V4.1-Flash, through its OpenAI-compatible API.

| Agent | Runs on | Search embeddings | Answers | Graph checks | Typical answer | Tool calls / question |
|---|---|---|---|---|---|---|
| relate-memory's own agent | Python · Mac | MiniLM (local) | 23/23 | 13/13 | 1.4 s | 1.57 |
| Google ADK | Python · Mac | MiniLM (local) | 23/23 | 13/13 | 0.8 s | 0.26 |
| Google ADK | Kotlin · Mac (JVM) | MiniLM (local) | 23/23 | 13/13 | 0.8 s | 0.43 |
| relate-memory's own agent | Kotlin · Android phone | EmbeddingGemma (on the phone) | 23/23 | 13/13 | 2.9 s | 1.61 |
| Google ADK | Kotlin · Android phone | EmbeddingGemma (on the phone) | 23/23 | 13/13 | 1.9 s | 0.48 |

*Typical answer* is the median time from question to answer. Of the 16 graph
checks, 3 need value facts (times and counts stored as values), which are off
by default, so they were skipped. The Google ADK agents get what memory knows
in their prompt before they answer, so they seldom call tools; for them, the
check that a past answer's tool calls are reused doesn't apply.

What the scenarios test:

| Area | Scenarios |
|---|---|
| Facts that change | `correction` (a corrected fact is ended, old messages saying it are marked out of date), `change` (now and before can both be answered), `single_valued` (a new partner ends the old one), `values` (changed times, dates and counts) |
| People and things | `role_words` ("my sister Anna" is one person; "my sister" finds her), `duplicates` ("the Granvia" and "Hotel Granvia" are one place), `two_siblings` ("my brother" is not merged into the named sister) |
| Recall | `multi_hop` (sister → museum → what is near it), `preferences` (a changed budget replaces the old one, with history), `abstention` (no answer in memory: the agent says so instead of guessing) |
| What is stored | `no_echo` (the agent's own suggestions are not stored as the user's facts) |
| Reasoning memory and 👍/👎 | `feedback_down` (a 👎 answer is never shown again), `feedback_none` (the control: without 👎 it is), `feedback_up` (a 👍 answer is shown as confirmed), `outdated_answer` (an answer built on a fact that later changed is not reused) |

The scenarios are in
[demo/android_chat/src/main/assets/scenarios.json](demo/android_chat/src/main/assets/scenarios.json).
Run them yourself in the phone demo's **Eval** tab (both agents), or through
a Google ADK agent on the JVM:

```bash
cd kotlin
RELATE_MEMORY_LIVE=1 ./gradlew :adk:test --tests '*LiveAdkEvaluation*'   # the LLM from .env; embeddings from EMBEDDING_BASE_URL / EMBEDDING_MODEL
```

### Other measurements

Measured earlier, during development, with the same LLM:

| Test | Result |
|---|---|
| LongMemEval sample (20 questions, judged by another LLM) | 19-20 of 20 |
| Search: rank of the message holding the answer (30 questions) | MRR 0.72, the same as on a Neo4j server, about 6x faster |
| Repeated kinds of questions, with reasoning memory | about 25% fewer tool calls, same accuracy |

**Learning facts with an on-device model** is still weak. On a 28-message
test set (facts F1: how many of the right facts it stored, and nothing
else), DeepSeek scored 0.95 and a small cloud model (Qwen3-30B-A3B) 0.82;
on the phone itself, Qwen3.5-4B scored 0.54 and Gemini Nano 0.30. Memory,
search and preferences work on the phone; for learning facts, a cloud model
(with names removed, if privacy matters) is the better choice today.

### Limits

- Every result above used one LLM (DeepSeek-V4.1-Flash); other models were
  not measured on these scenarios.
- The test set is small (23 questions). Answers are checked with patterns,
  so an answer that names the right thing for the wrong reason would still
  pass; the graph checks cover what was stored.
- The Android package runs on arm64 phones with Android 12 or newer.
- Sources were checked with the scripted tests and one small live run (a
  chat, a note, an email from someone else, then an edit and a delete), not
  with a benchmark. Long documents cost one LLM call per part.

## Demos

- **[Streamlit chat](demo/chat_app/)** (Python): chat with an agent that
  uses this memory, see what each turn stored, rate answers, look at the
  knowledge graph.

  ```bash
  pip install -e ".[local,app]"
  cp .env.example .env            # put your LLM key in .env
  streamlit run demo/chat_app/app.py
  ```

- **[Phone chat](demo/android_chat/)** (Android): the same on a phone, with
  the memory file on the phone and the memory graph viewer, plus an Eval tab
  that runs the evaluation above as real chats you can watch, with the
  app's own agent or a Google ADK agent.

To query a memory file yourself, use the Relate CLI
([relatedb.ai](https://relatedb.ai)) read-only (a file has one writer at a
time, so stop the app first or copy the file):

```bash
relate query --database ./memory.rl --read-only \
  "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS nodes ORDER BY nodes DESC"
```

## Tests

```bash
pip install -e ".[dev]" && pytest                # Python, incl. Google ADK: offline (scripted LLM, hash embedder), a few seconds
cd kotlin && ./gradlew :core:test :adk:test      # Kotlin: the Python tests ported, parity checks, Google ADK
cd kotlin && ./gradlew :android:connectedAndroidTest   # the core tests on a connected phone
```

The Kotlin parity tests check that Kotlin gives exactly the Python output
for the same inputs (prompts, parsing, ranking, formatting). CI also
publishes the Kotlin packages locally and builds
[examples/google-adk/kotlin](examples/google-adk/kotlin/), a separate app, from them.

## Repository

| Folder | What's in it |
|---|---|
| `src/relate_memory/` | the Python package (`integrations/adk.py`: Google ADK) |
| `tests/` | Python tests |
| `examples/` | `quickstart.py`, `own_agent.py`, and `google-adk/`: Google ADK apps for Python, a desktop JVM and Android |
| `docs/` | [agent guide](docs/agent-guide.md), [how it works](docs/how-it-works.md) |
| `kotlin/core/` | the Kotlin library (JVM) and its tests |
| `kotlin/android/` | the Android library: core + Relate built for Android |
| `kotlin/adk/` | Google ADK for Kotlin, and its live evaluation |
| `kotlin/scripts/` | build Relate for Android; keep Kotlin in step with Python |
| `demo/` | the Streamlit and the phone chat demos |
| `maven` branch | the built Kotlin packages (a Maven folder Gradle reads from GitHub) |

## Contributing

Issues and pull requests are welcome. Please run both test suites, and
keep the two languages in step: a query or prompt changes in Python, then
`python kotlin/scripts/export_shared.py` and `python kotlin/scripts/make_golden.py`
carry it to Kotlin.

To release a version: raise it in `pyproject.toml` and the Kotlin build
files, run `./gradlew publishAllPublicationsToGitHubRepository` in `kotlin/`
(it writes `kotlin/build/maven-repo`), copy that folder into the `maven`
branch and push it, then tag the version and create a GitHub release with
the Python wheel (`uv build`).

## License

MIT. The Android package includes Relate, under the Apache License 2.0.
