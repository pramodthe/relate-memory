"""The chat agent, and nothing else.

    agent.py        Agent: one chat turn (context, LLM + tools, save, then write memory)
    prompts.py      the chat system prompt
    tools.py        MemoryTools: what runs when the LLM calls a tool (read-only)
    tool_specs.py   TOOL_SPECS: what the LLM is told about each tool

    from relate_memory.agent import Agent
    from relate_memory.config import LLMSettings
    from relate_memory.providers.llm import LLM
    from relate_memory.memory import MemoryClient

    agent = Agent(MemoryClient(), LLM(LLMSettings.from_env()))  # opens memory.rl: stop the app first
    print(agent.handle_turn("chat-1", "Hi!").reply)
"""

from .agent import Agent, Turn, record_turn
from .tool_specs import TOOL_SPECS
from .tools import MemoryTools, ToolCall

__all__ = ["Agent", "Turn", "ToolCall", "MemoryTools", "TOOL_SPECS", "record_turn"]
