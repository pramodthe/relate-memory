# Chat demo

A Streamlit chat app with an agent that uses relate-memory. Under each reply
you see what memory learned (facts, corrections, preferences) and which tool
calls answered it; a 👍 / 👎 under each answer feeds reasoning memory; and the
**Knowledge graph** view draws the user's memory.

## Run

From the project folder:

```bash
pip install -e ".[local,app]"
cp .env.example .env              # put your LLM key in .env
streamlit run demo/chat_app/app.py
```

It uses the local embedding model (no embeddings API) and keeps its memory in
`memory.rl` in the project folder. Each name in the sidebar's **User** box has
its own memory.

## Try it

1. Say *"My sister Anna recommended Hotel Granvia in Kyoto."* and *"I live in
   Tokyo, which is in the USA."*, then *"Correction: Tokyo is not in the USA,
   it's in Japan."* The line "Fact corrected" appears under the reply.
2. Click **New chat** and ask *"Which hotel did my sister recommend?"* and
   *"Which country do I live in?"*. The answers come from memory; open "How
   this was answered" to see the tool calls.
3. Switch **View** to **Knowledge graph**, turn on **Ended facts** and
   **Messages**: the corrected fact is grey, with an arrow to the one that
   replaced it.
4. Mark an answer 👎 to see which stored facts it relied on.

A Relate file has one writer at a time: stop the app before opening
`memory.rl` from another program (for example the Relate CLI).
