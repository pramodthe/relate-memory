# Examples

Small, runnable scripts that show the API. Run them from the project folder,
after `pip install -e ".[local]"` and filling in `.env` (see `.env.example`).

| Example | What it shows | Run |
|---|---|---|
| [quickstart.py](quickstart.py) | save a conversation, a correction ending an old fact, facts with history, the prompt context | `python examples/quickstart.py` |
| [own_agent.py](own_agent.py) | memory inside your own agent loop: context in the prompt, the memory tools, recording turns for reasoning memory | `python -m examples.own_agent` |

For a full app, see the [chat demo](../demo/chat_app/).
