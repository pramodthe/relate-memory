# relate-memory

Long-term memory for AI agents, stored as a graph in **one local file**
([Relate](https://relatedb.ai), an embedded graph database: no server, no
account). Give it the conversation; it remembers the people, places and
things in it, the facts about them **as they change over time**, the user's
preferences, and how earlier questions were answered.

```python
from relate_memory import Memory

with Memory("memory.rl") as memory:                      # uses OPENAI_API_KEY
    memory.add("My sister Anna recommended Hotel Granvia in Kyoto.", user_id="alice")
    print(memory.get_context("Which hotel did my sister recommend?", user_id="alice"))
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
  apart, any OpenAI-compatible LLM.

## Install

Python 3.10 or newer. From GitHub (no PyPI needed):

```bash
pip install "git+https://github.com/pramodthe/relate-memory"
```

or clone it to read, run and change it:

```bash
git clone https://github.com/pramodthe/relate-memory && cd relate-memory
pip install -e ".[local,app,dev]"
```

Extras: `local` (a local embedding model and exact tokenizer, no
embeddings API, installs PyTorch), `app` (the Streamlit chat app), `dev`
(tests).

## Quickstart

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

## Use it in your agent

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

## API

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
| `delete_session(user_id, session_id)`, `forget(user_id)`, `close()` | delete and close |

Lower-level building blocks (`MemoryClient`, `MemoryWriter`, `MemoryTools`,
`Agent`) are exported too.

## The chat app

A Streamlit app to chat with an agent that uses this memory, see what each
turn stored, rate answers, and look at the knowledge graph:

```bash
pip install -e ".[local,app]"
cp .env.example .env            # put your LLM key in .env
streamlit run examples/chat_app.py
```

Try: tell it *"My sister Anna recommended Hotel Granvia in Kyoto."* and *"I
live in Tokyo, which is in the USA."*, then *"Correction: Tokyo is not in the
USA, it's in Japan."*; start a **New chat** and ask *"Which hotel did my
sister recommend?"* and *"Which country do I live in?"*; switch **View** to
**Knowledge graph**. The app uses the local embedder, and keeps its memory in
`memory.rl` next to it.

To query a memory file yourself, use the Relate CLI
([relatedb.ai](https://relatedb.ai)) read-only (a file has one writer at a
time, so stop the app first or copy the file):

```bash
relate query --database ./memory.rl --read-only \
  "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS nodes ORDER BY nodes DESC"
```

## Tests

```bash
pip install -e ".[dev]"
pytest            # offline: a scripted LLM, a hash embedder, in-memory Relate; about 1 second
```

## How well it works

Measured during development with a real LLM (DeepSeek-V4.1-Flash):

| Test | Result |
|---|---|
| 10 scenario conversations (corrections, changes, role words, duplicates, preferences, ...) | 18/18 answers right, 10/10 checks of what was stored |
| LongMemEval sample (20 questions, judged by another LLM) | 19-20 of 20 |
| Search: rank of the message holding the answer (30 questions) | MRR 0.72, the same as on a Neo4j server, about 6x faster |
| Repeated kinds of questions, with reasoning memory | about 25% fewer tool calls, same accuracy |

## Learn more

- [docs/agent-guide.md](docs/agent-guide.md): memory in your own agent, three ways
- [docs/how-it-works.md](docs/how-it-works.md): the graph, facts that change, reasoning memory, storage
- `examples/`: `own_agent.py` (your own agent loop) and `chat_app.py` (the Streamlit app)

## License

MIT
