# Phone chat demo

The Streamlit chat demo as an Android app, on the Kotlin library: chat with an
agent that remembers, see how each answer was found, mark answers 👍/👎, and
look at the knowledge graph.

- **Chat**: each answer shows how long it took, "🔧 How this was answered"
  (the memory tools it called), what memory learned from the turn (learned in
  the background, after the answer is shown), and 👍/👎. After 👎 it lists the
  stored facts the answer relied on.
- **Graph**: relate-memory's memory graph viewer (`memory.graphHtml`) in a
  WebView. Pinch to zoom, drag to move; tap a person, place or arrow to see
  what memory knows and the words it came from. History shows changed and
  corrected facts as dashed lines, Answers the agent's answers with your
  👍/👎, and the timeline replays memory chat by chat.
- **Memory**: facts, what used to be true, preferences, tool use, the chats;
  delete a chat or forget everything.
- **Eval**: the memory evaluation (15 scenarios, the same ones used to
  test the Python package), run as real chats you can watch. Each scenario tells
  the agent a short story (corrections, changes, role words, duplicates,
  preferences...), then asks questions in new chats; each answer is marked ✅
  or ❌ in the chat, with what was wrong, and the graph is checked for what was
  stored. Each scenario has its own user, so they never mix; open a
  scenario's chats, graph or memory from its card, and "My memory" goes back
  to yours. Results are kept on the phone (`eval_results.json`).
  **Agent** picks who answers, in the evaluation and the chat: the app's own
  agent, or one built with Google ADK for Kotlin (ADK's `LlmAgent` with ADK's
  OpenAI-compatible model, `PreloadMemoryTool`, memory's tools and its
  learning callback, from the `:adk` module). Both use the same memory; each
  keeps its own results.

The memory is a Relate file in the app's own storage (`memory.rl`).

## Run it

Needs an arm64 phone with Android 12 or newer, connected with USB debugging,
and Relate built for Android once (see [kotlin/README.md](../../kotlin/README.md)).

```bash
cd kotlin
scripts/build-relate-android.sh          # once
./gradlew :demo:installDebug
```

The LLM and the embedder come from the repo's `.env` (or environment
variables) **when the app is built**: OPENAI_BASE_URL, OPENAI_API_KEY,
LLM_MODEL, and EMBEDDING_MODEL / EMBEDDING_BASE_URL / EMBEDDING_API_KEY
(defaulting to the LLM's server and key). Set EMBEDDING_DIMENSIONS (e.g. 4096
for Qwen/Qwen3-Embedding-8B) to skip a size check at every start. The key ends
up inside the app, so don't share the built app.

**Speed:** most of the wait is the embedder, not the LLM or the phone. A
large embedding model over the internet can take seconds per call (Nebius
Qwen3-Embedding-8B: 1.5 to 11 s). Memory embeds each text once per turn, but
a turn still needs a few calls.

**On-device search:** the Memory tab offers EmbeddingGemma 300M on the phone
(184 MB from Google's MediaPipe model storage, under the Gemma terms,
downloaded only when you tap Download). It runs on the GPU with LiteRT at
full precision (half precision gives NaN for this model): about 115 ms a text
on a Snapdragon 8 Elite, against 0.8 s on MediaPipe's CPU and 1–12 s for the
cloud model; where there is no usable GPU, the CPU (about 0.25 s). Its
vectors match Google's own pipeline (cosine 0.999), questions and stored
texts get the model's prompts, and its search floor is 0.70, measured on the
phone: every answer kept and no unrelated question finding anything, on 20
LongMemEval questions. On the evaluation it answered 23/23 with 13/13 graph
checks, in 2.9 s a typical answer (cloud embeddings: 10 s). It has its own
memory file, chats and evaluation results; switch between "On this phone"
and "Cloud" at any time.

The phone's NPU would be faster still (Google measures 8–18 ms on this chip),
but LiteRT needs Qualcomm's NPU libraries 1.16 or newer, which no public
package ships yet (GenieX 0.12.0 has 1.15).

Try: "My sister Anna recommended Hotel Granvia in Kyoto.", then **New chat**
and "Which hotel did my sister recommend?". Or open **Eval** and run one
scenario (about 3 minutes with the slow embedder above; all ten take about
30), then look at its graph.

The scenarios are in `src/main/assets/scenarios.json`: for each, the setup
messages, the questions with the patterns a right answer must and must not
contain, and the graph checks (Cypher). Edit it to add your own.
