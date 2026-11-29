# Using relate-memory in your own agent

This memory can sit behind any agent: it remembers conversations, the people,
places and facts in them (including changes and corrections), the user's
preferences, and how earlier questions were answered. Three ways to plug it
in, from simplest to most control. A complete, runnable example of level C is
`examples/own_agent.py` (`python -m examples.own_agent`).

## Setup

```bash
pip install "git+https://github.com/pramodthe/relate-memory"        # add [local] for offline embeddings
```

```python
from relate_memory import Memory, OpenAICompatibleLLM, OpenAIEmbedder

memory = Memory(
    "my_agent.rl",
    llm=OpenAICompatibleLLM(model="gpt-4o-mini", api_key="..."),   # extracts facts
    embedder=OpenAIEmbedder(model="text-embedding-3-small"),        # or LocalEmbedder()
)
```

Any OpenAI-compatible server works for the LLM (OpenAI, Azure, Nebius,
Ollama, LM Studio: pass `base_url`). `Memory.from_env()` builds the same from
environment variables (`.env.example`).

## Two ids decide whose memory it is

- **`user_id`: one per person** (or one per agent, if an agent has its own
  memory). Each user's memory is separate: searches rank only that user's
  data, and no query reads another user's. Never let two people share a
  `user_id`.
- **`session_id`: one per conversation.** Omit it in `add()` to start a new
  one (the result tells you its id), or make one with `new_session_id()`.
  Long-term memory (facts, preferences) is shared across all of a user's
  conversations; the recent-messages window is per conversation.

## Level A: the ready-made agent (simplest)

```python
agent = memory.agent("alice")                     # uses the memory's LLM
turn = agent.handle_turn("chat-1", "My sister Anna recommended Hotel Granvia.")
print(turn.reply)
```

Everything is included: memory in the prompt, the memory tools, saving the
turn, extracting facts, and reasoning memory (similar past questions are
shown with the tool calls that worked: about 25% fewer tool calls on
repeated kinds of questions in our test).

## Level B: your own agent loop, memory in the prompt

Keep your own LLM client, prompt and loop; add memory around it:

```python
def answer(user_id, session_id, text):
    # Before answering: what memory knows that is relevant (no LLM call).
    context = memory.get_context(text, user_id=user_id, session_id=session_id)

    reply = my_llm(system=MY_PROMPT.format(memory=context), user=text)   # your code

    # After answering: save both messages and learn from them.
    memory.add([{"role": "user", "content": text}, {"role": "assistant", "content": reply}],
               user_id=user_id, session_id=session_id)
    return reply
```

`get_context` returns tagged sections: the user's current preferences,
similar past tasks, the current facts about the entities the question names,
relevant messages from the user's other conversations (dated, marked when
what they said has since changed), and this conversation's messages. Put it
in your system prompt as it is.

## Level C: give your agent the memory tools

Level B gives the agent what is *likely* relevant. With tools, it can look
further when it needs to (another conversation, a two-hop question):

```python
from datetime import datetime, timezone

started = datetime.now(timezone.utc)
question = memory.add(text, user_id=user_id, session_id=session_id).messages[0]   # save + learn
specs, run = memory.tools(user_id, session_id, skip_message_ids={question.id})    # don't find the question itself

calls = []
response = client.chat.completions.create(model=..., messages=messages, tools=specs)
for tool_call in response.choices[0].message.tool_calls or []:
    calls.append(run(tool_call.function.name, tool_call.function.arguments))
    messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": calls[-1].result})
# ... after the reply:
memory.add([{"role": "assistant", "content": reply}], user_id=user_id, session_id=session_id)
trace_id = memory.record_turn(user_id, session_id, question, reply, calls, started)
```

The tools only read memory: `search_memory` (messages by meaning, any
conversation), `get_entity_relations` (facts about a person, place or thing,
with history), `get_entity_mentions`, `find_entities`,
`get_preference_history`, `summarize_conversation`. `record_turn` is
optional: it records how the turn was answered, so a similar question later
is shown the tool calls that worked. `memory.set_feedback(user_id, trace_id,
"down")` keeps a wrong answer from being reused.

Frameworks with another tool format (LangChain, Strands, ...) can wrap
`run(name, arguments_json)`.

## What happens in `add()`

One extraction LLM call per message (at temperature 0):
- people, places and things are found and linked; "my sister Anna" is one
  person, and "sister" finds her; "the Granvia" and "Hotel Granvia" merge;
- every fact must quote the message; facts without a real quote are not
  stored (`result.update.unsupported` lists them);
- facts are stored with who said them; the assistant's own suggestions and
  echoes are not stored as facts;
- a change or correction ("I left Acme and joined Google", "Tokyo is in
  Japan, not the USA") ends the old fact instead of deleting it, so history
  stays (`memory.facts(user_id, include_ended=True)`);
- preferences are kept with their history ("budget $150 -> $200").

## Cost and speed (measured)

- **Writing:** about one LLM call per stored message. To answer faster, call
  `add()` after sending the reply (for example in a background thread).
- **Reading:** `search`, `get_context` and `facts` make no LLM call
  (embeddings + the local graph file).
- **Quality:** LongMemEval sample 19-20/20; BEAM (long histories) 0.71
  against 0.76 for pasting the whole history, with 9x fewer prompt tokens.

## Deleting

`memory.delete_session(user_id, session_id)` deletes one conversation, its
summary and its reasoning traces. Facts and preferences learned from it stay
(preferences lose the quote of the user's words); tool results recorded with
answers in other conversations may still quote it. `memory.forget(user_id)`
deletes everything of one user; no other user is touched. Neither can be undone.

## Limits to know

- **One writer per file.** A Relate file can be open for writing in one
  program at a time. Use one `Memory` per process (it is safe to share across
  threads), or give each program its own file.
- **A file keeps its embedder.** Opening it with a different embedder raises
  an error, since vectors from two models can't be compared.
- The extraction LLM can still occasionally miss a fact or read a real quote
  too far; the original messages are always kept and searchable.
- Times, dates, amounts and counts are not stored as facts by default
  (`MemoryConfig(value_facts=True)` turns the experiment on).
- No login: whoever chooses the `user_id` decides whose memory is used. Check
  identity in your own application before calling the memory.
