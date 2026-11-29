"""A Google ADK agent with relate-memory: it learns in one chat and remembers in the next.

    pip install "relate-memory[adk]"
    python examples/adk_agent.py

The model: Gemini if GOOGLE_API_KEY is set, else any OpenAI-compatible API
from OPENAI_API_KEY, OPENAI_BASE_URL and LLM_MODEL (ADK's own OpenAILlm).
Memory is set up from the environment too (Memory.from_env): the same
OpenAI-compatible LLM learns facts, and EMBEDDER / EMBEDDING_MODEL choose the
embeddings (EMBEDDER=local runs one on this machine, with the `local` extra).
Memory goes to adk_example.rl.
"""

from __future__ import annotations

import asyncio
import os

from google.adk.agents import LlmAgent
from google.adk.integrations.openai import OpenAILlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import preload_memory
from google.genai import types

from relate_memory import Memory
from relate_memory.integrations.adk import RelateMemoryService

APP, USER = "travel_assistant", "alice"


def model():
    """Gemini, or the OpenAI-compatible API in the environment."""
    if os.getenv("GOOGLE_API_KEY"):
        return "gemini-2.5-flash"
    return OpenAILlm(model=os.environ["LLM_MODEL"], api_key=os.environ["OPENAI_API_KEY"], base_url=os.getenv("OPENAI_BASE_URL"))


async def main() -> None:
    with Memory.from_env("adk_example.rl") as memory:
        memory_service = RelateMemoryService(memory)
        agent = LlmAgent(
            name="assistant",
            model=model(),
            instruction=lambda ctx: "You are a friendly travel assistant.\n\n" + memory_service.instruction(),
            tools=[preload_memory, *memory_service.tools()],     # recall: memory in the prompt, and its tools
            after_agent_callback=memory_service.remember_turn,   # learning: save each turn, learn facts
        )
        sessions = InMemorySessionService()
        runner = Runner(agent=agent, app_name=APP, session_service=sessions, memory_service=memory_service)

        for text in ["My sister Anna recommended Hotel Granvia in Kyoto.",   # chat 1: something to remember
                     "Which hotel did my sister recommend?"]:                  # chat 2: a new conversation
            session = await sessions.create_session(app_name=APP, user_id=USER)
            print(f"\nYou: {text}")
            message = types.Content(role="user", parts=[types.Part.from_text(text=text)])
            async for event in runner.run_async(user_id=USER, session_id=session.id, new_message=message):
                if event.is_final_response() and event.content and event.content.parts:
                    print("Agent:", " ".join(p.text for p in event.content.parts if p.text))

        print("\nWhat memory learned:", [str(f) for f in memory.facts(memory_service.user_id(APP, USER))])


if __name__ == "__main__":
    asyncio.run(main())
