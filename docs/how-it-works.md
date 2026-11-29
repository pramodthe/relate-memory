# How relate-memory works

The ideas and the graph behind the library. For installing and using it, see
the [README](../README.md).

## One chat turn, step by step

| Step | What happens | Where |
|---|---|---|
| 1 | Pick what the LLM should know: current preferences, relevant older messages, the recent messages | `memory/client.py` `get_context`, `memory/context.py` |
| 2 | Save the user's message | `memory/conversations.py` `add_message` |
| 3 | The chat LLM answers. It may call memory tools to look further | `agent/agent.py` `_answer`, `agent/tools.py` |
| 4 | Save the reply | same as step 2 |
| 5 | Record how it answered: tool rounds, calls, touched entities | `agent/agent.py` `record_turn`, `memory/reasoning.py` |
| 6 | Write long-term memory from both messages (below) | `ingestion/writer.py` |

Step 6, for each message:

1. Look up a little context: the last messages of this session, their
   entities, and entities from any session that share a word with the message
   (full-text index).
2. One extraction LLM call returns entities, relations and preferences as JSON
   (`ingestion/extractor.py`, `ingestion/prompts.py`), at temperature 0 so it
   gives the same answer every time. Every fact, ended fact and preference
   must quote the message (`"evidence": "I hate apples"`); code checks the
   quote really is in the message (case, spacing and punctuation aside) and
   drops what has none, shown in the app as "Not stored (no words in the
   message say it)". This catches invented facts, not a real quote misread.
3. Store them (`memory/entities.py`, `memory/preferences.py`). The quote is
   kept on the message's link to the fact, `(:Message)-[:STATES {evidence}]->(:Fact)`,
   and on the preference, so every stored fact can be traced to the words that said it.

Then, once per turn, look for duplicate entities and merge or flag them
(`memory/resolution.py`): names inside each other with shared neighbours
("Granvia" / "Hotel Granvia"), role words ("sister" merges into Anna only
when Anna already has the alias "sister"; "my brother" next to Anna, both
the user's siblings, is only flagged), and "another name for" facts the user
stated ("Bob is Robert"). Pairs memory isn't sure about are flagged and
wait for the user's answer (`Memory.duplicates`, `Memory.settle_duplicate`;
a Same/Different box in both demos): same merges them, different is kept on
the pair so no rule merges or flags it again. A merged-away name becomes an alias, and every
lookup by name also matches aliases, so "sister" finds Anna. The extraction
prompt prevents most role-word persons in the first place: "my sister Anna"
is one person, Anna, with the alias "sister".

So one turn costs at least 3 LLM calls: the chat answer, plus one extraction
per message.

## Reasoning memory (how the agent answered)

Short-term memory keeps what was said, long-term memory what is true. Reasoning
memory keeps the agent's work, one trace per answered question:

```
(:User)-[:HAS_TRACE]->(:ReasoningTrace {task, outcome, success})
    -[:INITIATED_BY]->(:Message)                  the question
    -[:HAS_STEP]->(:ReasoningStep)                one round of the tool loop
        -[:USES_TOOL]->(:ToolCall {arguments, result, status, found, useful, duration_ms})
            -[:INSTANCE_OF]->(:Tool {total_calls, empty_calls, ...})
        -[:TOUCHED]->(:Entity)                    memory the step used
```

It costs no LLM call (graph writes and a local embedding of the question).
Failed turns are recorded too (`success: false`). Tool nodes are per user, so
there is still no path between two users. Read it back with
`client.reasoning`: `recent_traces`, `trace_steps` ("why did it say that?"),
`similar_traces` (similar past questions), `tool_stats`, `most_touched`. The
app's sidebar shows tool usage, including how often each tool found something
(`found` is false when a tool ran fine but found nothing).

Each call is also marked `useful` when it led to the answer: it brought in
an entity whose name is in the answer but not in the question. ("Found
something" isn't enough: a search for "sister" can find the user's own
earlier question.) Under every reply, the app shows its tool calls from the
graph: ✗ found nothing, ✓ found something, ★ led to the answer.

The agent uses it too. `get_context` adds `<similar_past_tasks>`: earlier
questions like the new one, from other chats, with only their useful calls
(`client.reasoning.past_tasks`). The agent goes straight to the call that
worked instead of searching from scratch. Turns with no useful call are left
out, so it doesn't learn dead ends.

**Your verdict, 👍 / 👎.** Under every reply the app shows thumbs. 👎 means
"this answer was wrong": it is never reused as a past task, and the app lists
the stored facts its tools relied on, so you can correct the wrong one in the
chat ("Actually, ..."). 👍 means "right": among similar past tasks it comes
first, and the agent is told the user confirmed it. No click changes nothing,
and memory itself is never changed by a thumb (👎 doesn't say which fact was
wrong). Stored as `feedback` on the answer's `ReasoningTrace`
(`client.reasoning.set_feedback`); the sidebar counts your verdicts.

## Facts are nodes

A fact is a node between its two entities, not a relationship:

```
(Anna)-[:SUBJECT_OF]->(:Fact {type: "RECOMMENDED"})-[:OBJECT]->(Hotel Granvia)
(:Message)-[:STATES]->(:Fact)              the messages that said it (and who: their role)
(:Fact)-[:SUPERSEDED_BY]->(:Fact)          the fact that replaced it
(:ReasoningStep)-[:USED_FACT]->(:Fact)     answers that relied on it
```

Why: a relationship can only connect its two entities, but a fact needs more
links. With them, an old message knows which of its facts have since ended
(below), a merge can combine two copies of a fact with all their sources,
and an answer can be recognized as out of date by the exact facts it used.
This is called reification; the price is one more hop (Anna -> Fact -> Hotel).
Why nodes and not relationships: a relationship can only connect its two
entities, while a node can also link to the messages that stated it, the
fact that replaced it and the answers that used it.

## Facts that change (temporal facts)

A fact is current while `valid_until` is empty. When the user changes or
corrects it, it is ended, not deleted:

```
"I live in Tokyo, which is in the USA."  -> (Tokyo LOCATED_IN USA)
"Correction: Tokyo is in Japan."          -> (Tokyo LOCATED_IN USA {ended: "corrected"})
                                                 -[:SUPERSEDED_BY]->(Tokyo LOCATED_IN Japan)
"I left Acme and joined Google."          -> (user EMPLOYED_BY Acme {ended: "changed"})
                                                 -[:SUPERSEDED_BY]->(user EMPLOYED_BY Google)
```

- **How a fact ends:** the extraction LLM sees the current facts about the
  message's entities and lists the ones the message ends (`ended`), as a
  *correction* (never true: it isn't history) or a *change* (true until now:
  "where did I work before?" can answer it).
- **Safety net:** relations marked `single_valued` in the ontology (e.g.
  `PARTNER_OF`) end the old value automatically. Not `LOCATED_IN` or
  `RESIDES_AT`: places are nested (a hotel is in Kyoto Station *and* Kyoto).
- **Only the user** can end a fact, and stating an ended fact again makes it
  current again. The assistant's words never end or revive one.
- **Reads** use current facts; `get_entity_relations` lists ended ones under
  "No longer true". Past tasks that used a fact which changed afterwards are
  not shown, so an out-of-date answer doesn't come back.
- **Old messages are marked.** An old message keeps its words ("I live in
  Tokyo, which is in the USA"). Wherever it is shown (search results, entity
  mentions, the prompt's excerpts), our code follows Message -[:STATES]->
  Fact -[:SUPERSEDED_BY]-> Fact and adds `[out of date: "Tokyo LOCATED_IN USA"
  was corrected, now "Tokyo LOCATED_IN Japan"]`. Without it, the agent found
  the old message and answered "USA" even after the correction.
- **Who said it:** each fact counts `user_support` and `assistant_support`;
  the tools show "you said 1x" / "assistant said 2x", and the user's words win.

**Value facts (experimental, off).** Facts whose object is a value (a time,
date, amount or count: "meeting SCHEDULED_AT 2024-03-22 16:30") are built
(`values:` in the ontology) but switched off: on the development questions
they did not beat memory without them in our tests. `MemoryConfig(value_facts=True)`
(or `VALUE_FACTS=true`) switches them on.

## The ontology (allowed facts)

`ontology/personal.yaml` is the rulebook for what the graph may contain: five
entity types (Person, Organization, Location, Event, Object), each with a
description, and the allowed relationships as typed triples, e.g.
`Person -[ALLERGIC_TO]-> Object`. The extraction prompt is generated from it,
and every extracted fact is checked against it: a fact with an invented name
(`ATTACHED_TO`) or the wrong entity types (a hotel `ALLERGIC_TO` something) is
not stored, and the app shows it as "Not stored". To change the rules, edit
the YAML file and restart the app.

## Conversation summaries (on demand)

The prompt never grows (a recent window + search excerpts), so nothing is
summarized automatically. For questions about the conversation as a whole
("what have we discussed?", "where did we leave off?"), which search can't
answer, the chat LLM calls the `summarize_conversation` tool. The summary is
a separate LLM call with only a system prompt and the conversation, saved
on the conversation with the last message it covers, so asking again costs
nothing until there are new messages. Two ways, chosen by size:

- **It fits in one call** (almost always): the whole conversation, from the
  original messages. The most accurate.
- **It doesn't fit:** summary 2 = summary 1 + the messages after it, so the
  input stays small however long the chat grows. The last 2 messages the
  summary covers are repeated as context, so meaning isn't split where old
  meets new; a long backlog is sent in parts, split only between turns.

## Who does what

- **Our code writes all the Cypher.** The LLMs never touch the database.
- **The chat LLM** answers the user, and may call tools (fixed, read-only queries).
- **The extraction LLM** reads one message and returns JSON. It has no tools;
  our code gives it the context it needs.
- **The database** decides whether an entity already exists (`MERGE` on its key).

## Users

Each user's memory is separate, by the shape of the graph:

- A conversation belongs to one user: `(:User)-[:HAS_CONVERSATION]->(:Conversation)`.
  Session ids are random UUIDs (`new_session_id()`), and writing to another
  user's session raises `PermissionError`.
- Entities are per user: an entity is unique by `(user_id, name)`, so two
  users' "Anna" are two nodes. A message's entities take the owner of the message.
- Every read starts at the user (`MATCH (:User {id: $user_id})-...`), so no
  query can reach another user's data. In graph terms, each user is an island:
  there is no path between two users.

Data saved before users existed belongs to the user `default`
(upgraded automatically by `graph/schema.py` at startup).

## The graph

```
(:User {id})-[:HAS_CONVERSATION]->(:Conversation {session_id})   who owns it
(:Conversation {summary, summary_until})                         on-demand summary (properties)
(:Conversation)-[:FIRST_MESSAGE]->(:Message)
(:Conversation)-[:HAS_MESSAGE]->(:Message)
(:Message)-[:NEXT_MESSAGE]->(:Message)                 the conversation, in order
(:Message)-[:HAS_CHUNK]->(:Chunk {text, embedding})     sentence-size pieces, for search

(:Message)-[:MENTIONS]->(:Entity {user_id, name, type}) who/what a message talks about
(:Entity)-[:SUBJECT_OF]->(:Fact {type: "RECOMMENDED", valid_from, valid_until, ended})
     -[:OBJECT]->(:Entity)                              a fact
(:Message)-[:STATES]->(:Fact)                           who said it, and where
(:Fact)-[:SUPERSEDED_BY]->(:Fact)                       a changed or corrected fact (old -> new)
(:ReasoningStep)-[:USED_FACT]->(:Fact)                  an answer relied on it
(:Entity)-[:MERGED_INTO]->(:Entity)                     a duplicate, merged
(:Entity)-[:SAME_AS {status: "pending"}]-(:Entity)      maybe a duplicate

(:User {id})-[:HAS_PREFERENCE]->(:Preference)           likes, dislikes, needs
(:Preference)-[:SUPERSEDED_BY]->(:Preference)           a change of mind (old -> new)
```

Indexes: vector indexes on message and chunk embeddings (search by meaning)
and a full-text index on entity names (search by word). Message search scores
each candidate by its whole text and by its best chunk, and combines the two
rankings (reciprocal rank fusion): chunks find a detail inside a long message,
the whole-message rank stops long messages winning on a lucky chunk. Measured
in our retrieval test.

## Where things live

```
src/relate_memory/          the package (pip install .)
    __init__.py               the public names: Memory, providers, building blocks
    memory_api.py             Memory: add / search / get_context / facts / tools / forget
    config.py                 MemoryConfig (file, options), LLMSettings; from_env() helpers

    providers/                the pluggable parts
        llm.py                  ChatModel, OpenAICompatibleLLM
        embeddings.py           Embedder, OpenAIEmbedder, LocalEmbedder
        tokens.py               TokenCounter, ApproxTokenCounter, HFTokenCounter

    ontology/                 the rulebook: allowed entity types and facts (personal.yaml)

    graph/                    graph database plumbing (Relate); knows nothing about chats
        database.py             the connection (one worker thread owns it); run a query
        schema.py               constraints, indexes, the embedder check

    memory/                   what is remembered, and how to read it back
        client.py               MemoryClient: all memory layers of one file
        conversations.py        short-term: messages in order, sliding window, search
        context.py              the conversation part of the prompt block
        entities.py             long-term: entities and the facts between them
        resolution.py           long-term: duplicate entities (merge / flag)
        preferences.py          long-term: preferences over time
        reasoning.py            how each question was answered; feedback
        graph_view.py           draw a user's knowledge graph (the app's view)
        *_cypher.py             the Cypher each of the above runs

    ingestion/                writes memory from messages
        writer.py               for each message: extract -> store; then resolve duplicates
        extractor.py            one LLM call: message in, JSON out; the quote check
        prompts.py              the extraction prompt
        summarizer.py           a summary of a whole conversation, on demand

    agent/                    the ready-made chat agent and the memory tools
        agent.py                one turn; record_turn
        tools.py                what runs when the LLM calls a tool
        tool_specs.py           what the LLM is told about each tool

    text/chunks.py            a message -> sentence-size pieces for search

examples/                   small scripts: quickstart.py, own_agent.py (memory in your own agent loop)
demo/chat_app/              the Streamlit chat app
docs/                       agent-guide.md, how-it-works.md
tests/                      offline unit tests (pytest)
```

Each folder only uses the ones below it, never the other way round:

```
memory_api -> agent -> ingestion -> memory -> graph, providers
```

Data classes live with the code that returns them: `Message` in
`conversations.py`, `Entity` and `Relation` in `entities.py`, and so on.

## Storage: Relate (embedded)

The memory first ran on Neo4j Aura (a cloud server). It now runs on Relate,
which speaks the same Cypher but runs inside the Python process and keeps
the graph in one file. What changed, and why:

- **One file per use**, because a Relate file has one writer at a time: the
  app uses `memory.rl`, the example `examples/demo.rl`. They never lock
  each other.
- **One worker thread owns the connection** (`graph/database.py`): a Relate
  connection works only on the thread that opened it, while Streamlit and the
  evaluations call memory from many threads. Queries run one at a time; LLM
  calls, the slow part, still run in parallel.
- **Search ranks only the asking user's data.** Each search first matches
  the user's own messages (or traces, or entities), then runs `SEARCH` on
  those, so other users' data can never crowd a match out (on Aura the index
  searched everyone first and filtered after; with many users a match could
  be missed).
- **Search uses Relate's `SEARCH` clause** instead of
  `db.index.vector.queryNodes` / `db.index.fulltext.queryNodes` (deprecated
  in Relate). Tested to return the same nodes, order and scores. Relate's
  vector top-k is an exact scan, not Aura's approximate (HNSW) search.
- **`FINISH` at the end of four subqueries** (`RECORD_TRACE`, three blocks of
  `MERGE_ENTITIES`): in Relate 1.3.0 a subquery that ends with another `CALL`
  passes on the inner rows instead of the one outer row, so with nothing to
  move a whole chain of steps was skipped. Found by the hand-built checks.
- Dates come back as Python `datetime`, so no driver types are left.

The same tests pass on both.

## Known limitations

Plans for these, and for larger next steps (shared catalogue, more uses of reasoning memory,
Text2Cypher), are not built yet.

- **Extraction on every message** (user and reply) costs an LLM call each.
- **Duplicate detection scans all of the user's entities each turn**, which
  gets slower as a user's memory grows.
- **Facts saved before the ontology** may use names outside it (old data).
- **A fact ends "now", not when it really changed.** "I left Acme last week"
  ends the Acme fact today. One time per fact, not two.
- **The no-echo rule is followed by the LLM most of the time, not always**:
  an agent's reply can still add a vague fact now and then.
- **Extraction mistakes aren't caught.** If the LLM misreads a message ("I
  hate apples" saved as "loves apples"), the wrong fact is stored and reused.
  The ontology checks types, not content. Each fact keeps its source
  messages, so it can be traced back.
