# relate-memory

[![tests](https://github.com/pramodthe/relate-memory/actions/workflows/tests.yml/badge.svg)](https://github.com/pramodthe/relate-memory/actions/workflows/tests.yml)

Long-term memory for AI agents, stored as a graph in **one local file**
([Relate](https://relatedb.ai), an embedded graph database: no server, no
account). Give it the conversation; it remembers the people, places and
things in it, the facts about them **as they change over time**, the user's
preferences, and how earlier questions were answered.

For **Python** and for **Kotlin on the JVM and Android**: the same design,
the same Cypher queries and the same prompts, so both behave alike.

```python
from relate_memory import Memory

with Memory("memory.rl") as memory:                      # uses OPENAI_API_KEY
    memory.add("My sister Anna recommended Hotel Granvia in Kyoto.", user_id="alice")
    print(memory.get_context("Which hotel did my sister recommend?", user_id="alice"))
```

```kotlin
val memory = Memory.open(path, llm = OpenAICompatibleLLM("gpt-4o-mini", key), embedder = OpenAIEmbedder(apiKey = key))
memory.add("My sister Anna recommended Hotel Granvia in Kyoto.", userId = "alice")
println(memory.getContext("Which hotel did my sister recommend?", userId = "alice"))
```

What makes it different:

- **Facts change, history stays.** "I left Acme and joined Google" ends the
  old fact as *changed*; "Tokyo is in Japan, not the USA" ends it as
  *corrected* (never true). Nothing is deleted, so "where did I work
  before?" still works, and old messages that said the old thing are marked
  out of date.
- **Every fact is traced to the words that said it.** The extraction LLM
  must quote the message; code checks the quote is really there, so an
  invented fact can't be stored.
- **Facts are nodes in a graph:** `(Anna)-[:SUBJECT_OF]->(RECOMMENDED)-[:OBJECT]->(Hotel Granvia)`,
  linked to the messages that stated them, the fact that replaced them and
  the answers that used them. "My sister" finds Anna; "the Granvia" and
  "Hotel Granvia" are merged.
- **It learns how it answers** (reasoning memory): a similar later question
  is shown the tool calls that worked (about 25% fewer tool calls in our
  test), and a 👎 keeps a wrong answer from being reused.
- **Local and simple:** one `.rl` file per memory, each user's memory kept
  apart, any OpenAI-compatible LLM, or your own model (on a phone, too).

## Python

### Install

Python 3.10 or newer. From GitHub (no PyPI needed), at a release tag:

```bash
pip install "relate-memory @ git+https://github.com/pramodthe/relate-memory@v0.1.0"
pip install "relate-memory[adk] @ git+https://github.com/pramodthe/relate-memory@v0.1.0"   # with Google ADK
```

Each [GitHub release](https://github.com/pramodthe/relate-memory/releases) also
has the wheel, to install from a file.

or clone it to read, run and change it:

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

### Google ADK

With Google's [Agent Development Kit](https://google.github.io/adk-docs/),
relate-memory is an ADK memory service (`pip install "relate-memory[adk]"`,
Python 3.11+; full example in `examples/adk_agent.py`):

```python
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
  `tools()` adds memory's own tools (facts about an entity, mentions,
  preference history...).
- **Learning:** `remember_turn` saves each turn, learns facts and preferences
  from it, and records how it was answered (reasoning memory, 👍/👎 with
  `set_feedback`). `add_session_to_memory(session)` works too.
- Each ADK user has their own memory, per app (`share_across_apps=True` for
  one memory across apps). `instruction()` tells the model how to read what
  memory shows and when its tools are worth calling.
- `agent(..., on_remembered=f)` calls `f` after each turn with what was saved
  and learned and the turn's trace id (for 👍/👎). `open_session(...)` starts
  an ADK session with a chat's earlier messages from memory (ADK's in-memory
  sessions are gone after a restart; memory keeps every chat).
- **Kotlin:** the same integration for ADK for Kotlin (JVM and Android), in
  the `:adk` module: [kotlin/README.md](kotlin/README.md#google-adk).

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
| `analyze(user_id)` | graph analytics: most important entities (PageRank) and topics (Louvain) |
| `similar_entities(user_id)` | entities in similar places in the graph (FastRP + kNN): possible duplicates to check |
| `duplicates(user_id)`, `settle_duplicate(user_id, pair, same)` | the "maybe the same" pairs memory wasn't sure about, and the user's answer: same merges them, different keeps them apart for good |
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

- **JVM** (macOS, Linux, Windows): add the library and Relate's Java client
  (`ai.relatedb:relate` on Maven Central).
- **Android** (arm64, Android 12+): Relate has no official Android build
  yet ([relatedb/relate#957](https://github.com/relatedb/relate/issues/957)),
  so `kotlin/scripts/build-relate-android.sh` builds it from source (no
  engine changes). Tested on a Snapdragon 8 Elite phone.

The packages (`relate-memory-core`, `relate-memory-android`, `relate-memory-adk`)
come from this repo on GitHub: add `maven("https://raw.githubusercontent.com/pramodthe/relate-memory/maven")`
to your repositories. Setup, quickstart and how it stays in step with Python:
[kotlin/README.md](kotlin/README.md).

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
  the memory file on the phone and a drawn knowledge graph, plus an Eval tab
  that runs the memory evaluation as real chats you can watch, with the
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
pip install -e ".[dev]" && pytest                # Python: offline (scripted LLM, hash embedder), ~1 s
cd kotlin && ./gradlew :core:test               # Kotlin: the Python tests ported + parity checks, ~5 s
cd kotlin && ./gradlew :android:connectedAndroidTest   # the same tests on a connected phone
```

The Kotlin parity tests check that Kotlin gives exactly the Python output
for the same inputs (prompts, parsing, ranking, formatting).

## How well it works

Measured during development with a real LLM (DeepSeek-V4.1-Flash):

| Test | Result |
|---|---|
| 10 scenario conversations (corrections, changes, role words, duplicates, preferences, ...) | 18/18 answers right, 10/10 checks of what was stored |
| LongMemEval sample (20 questions, judged by another LLM) | 19-20 of 20 |
| Search: rank of the message holding the answer (30 questions) | MRR 0.72, the same as on a Neo4j server, about 6x faster |
| Repeated kinds of questions, with reasoning memory | about 25% fewer tool calls, same accuracy |

**Learning facts with an on-device model** is still weak. On a 28-message
test set (facts F1: how many of the right facts it stored, and nothing
else), DeepSeek scored 0.95 and a small cloud model (Qwen3-30B-A3B) 0.82;
on the phone itself, Qwen3.5-4B scored 0.54 and Gemini Nano 0.30. Memory,
search and preferences work on the phone; for learning facts, a cloud model
(with names removed, if privacy matters) is the better choice today.

## Repository

| Folder | What's in it |
|---|---|
| `src/relate_memory/` | the Python package |
| `tests/` | Python tests |
| `examples/` | `quickstart.py`, `own_agent.py`, `adk_agent.py` (Google ADK), `kotlin-adk/` (Google ADK for Kotlin, a separate app) |
| `docs/` | [agent guide](docs/agent-guide.md), [how it works](docs/how-it-works.md) |
| `kotlin/core/` | the Kotlin library (JVM) and its tests |
| `kotlin/android/` | the Android library: core + Relate built for Android |
| `kotlin/scripts/` | build Relate for Android; keep Kotlin in step with Python |
| `demo/` | the Streamlit and the phone chat demos |

## Contributing

Issues and pull requests are welcome. Please run both test suites, and
keep the two languages in step: a query or prompt changes in Python, then
`python kotlin/scripts/export_shared.py` and `python kotlin/scripts/make_golden.py`
carry it to Kotlin.

## License

MIT
