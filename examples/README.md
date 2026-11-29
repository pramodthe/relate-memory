# Examples

Small, runnable scripts that show the API. Run them from the project folder,
after `pip install -e ".[local]"` and filling in `.env` (see `.env.example`).

| Example | What it shows | Run |
|---|---|---|
| [quickstart.py](quickstart.py) | save a conversation, a correction ending an old fact, facts with history, the prompt context | `python examples/quickstart.py` |
| [own_agent.py](own_agent.py) | memory inside your own agent loop: context in the prompt, the memory tools, recording turns for reasoning memory | `python -m examples.own_agent` |
| [google-adk/](google-adk/) | a Google ADK agent with memory, as three small apps (Python, a desktop JVM, Android) that install relate-memory from GitHub: learns in one chat, remembers in the next | see [google-adk/README.md](google-adk/README.md) |

For a full app, see the [chat demo](../demo/chat_app/).
