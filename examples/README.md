# Examples

Small, runnable scripts that show the API. Run them from the project folder,
after `pip install -e ".[local]"` and filling in `.env` (see `.env.example`).

| Example | What it shows | Run |
|---|---|---|
| [quickstart.py](quickstart.py) | save a conversation, a correction ending an old fact, facts with history, the prompt context | `python examples/quickstart.py` |
| [own_agent.py](own_agent.py) | memory inside your own agent loop: context in the prompt, the memory tools, recording turns for reasoning memory | `python -m examples.own_agent` |
| [adk_agent.py](adk_agent.py) | a Google ADK agent with memory (`pip install "relate-memory[adk]"`): learns in one chat, remembers in the next | `python examples/adk_agent.py` |
| [kotlin-adk/](kotlin-adk/) | the same in Kotlin, as its own app that uses only the packages (ADK for Kotlin) | `../kotlin/gradlew -p examples/kotlin-adk run` |

For a full app, see the [chat demo](../demo/chat_app/).
