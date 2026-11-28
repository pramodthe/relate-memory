"""Use the memory in your own agent: three calls around your own LLM loop.

Run:  .venv/bin/python -m examples.own_agent

Your agent keeps its own LLM client, prompt and loop (here: the plain OpenAI
client). The memory adds three steps to each turn:

    1. before answering   context = memory.get_context(user_id, session_id, text)
    2. save the turn      memory.short_term.add_message(...) for the question and the reply
    3. after answering    writer.write(session_id, [question, reply])   -> long-term memory

Optional: give the LLM the memory tools (TOOL_SPECS + MemoryTools.call), so
it can look further than the context when it needs to ("what did my sister
recommend last month?"), and record the turn (record_turn), so a similar
question later is shown the tool calls that worked (reasoning memory).

The demo tells the agent a few things in one conversation, then asks about
them in a new one, so the answers have to come from memory. It uses its own
user, deleted at the end (use --keep to look at the graph afterwards).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from relate_memory.agent import TOOL_SPECS, MemoryTools, record_turn
from relate_memory.config import LLMSettings, Settings
from relate_memory.ingestion import MemoryWriter
from relate_memory.providers.llm import LLM
from relate_memory.memory import MemoryClient, new_session_id
from relate_memory.providers import LocalEmbedder

USER_ID = "example_user"
# The demo keeps its memory in its own file, so it never touches the app's memory.rl.
DEMO_DATABASE = Path(__file__).parent / "demo.rl"

# Your own system prompt: anything you like, plus a place for the memory block.
SYSTEM = """You are a friendly assistant.

What you remember about this user (selected for their message):
{memory}

If you need more than this, use the memory tools. If memory doesn't have the
answer, say so instead of guessing."""


class MyAgent:
    """A minimal agent of your own, with memory added in three places."""

    def __init__(self, memory: MemoryClient, user_id: str, use_tools: bool = True) -> None:
        settings = LLMSettings.from_env()
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key)  # your own client
        self.model = settings.model
        self.memory = memory
        self.user_id = user_id
        self.use_tools = use_tools
        # Writing long-term memory needs an LLM for extraction (any OpenAI-compatible one).
        self.writer = MemoryWriter(memory, LLM(settings), user_id)

    def ask(self, session_id: str, text: str) -> str:
        """Answer one user message, using and updating memory."""
        started_at = datetime.now(timezone.utc)
        # 1. Before answering: what memory knows that is relevant to this message.
        context = self.memory.get_context(self.user_id, session_id, text)

        # 2a. Save the question (short-term memory: the conversation, in order).
        question = self.memory.short_term.add_message(self.user_id, session_id, "user", text)

        # Your own LLM loop. With tools, the LLM may ask to search memory first.
        messages = [{"role": "system", "content": SYSTEM.format(memory=context)}, {"role": "user", "content": text}]
        tools = MemoryTools(self.memory, session_id, self.user_id, skip_ids={question.id})
        calls = []  # every tool call, for reasoning memory
        for step in range(1, 4):  # at most 3 rounds of tool calls
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, **({"tools": TOOL_SPECS} if self.use_tools else {}),
            ).choices[0].message
            if not response.tool_calls:
                break
            messages.append({"role": "assistant", "content": response.content or "", "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in response.tool_calls
            ]})
            for call in response.tool_calls:  # run each memory tool, give the result back
                calls.append(tools.call(call.function.name, call.function.arguments, step=step))
                messages.append({"role": "tool", "tool_call_id": call.id, "content": calls[-1].result})
        else:  # out of rounds: answer with what it has
            response = self.client.chat.completions.create(model=self.model, messages=messages).choices[0].message
        reply = response.content or "I couldn't find that in my memory."

        # 2b. Save the reply, then 3. update long-term memory from both messages.
        answer = self.memory.short_term.add_message(self.user_id, session_id, "assistant", reply)
        self.writer.write(session_id, [question, answer])
        # Optional: record how it was answered, so similar questions reuse it.
        record_turn(self.memory, self.user_id, session_id, question, reply, calls, started_at)
        self.last_tool_calls = len(calls)
        return reply


def main() -> None:
    """Run the demo: teach in one conversation, ask in another."""
    parser = argparse.ArgumentParser(description="Memory in your own agent: a demo.")
    parser.add_argument("--keep", action="store_true", help="keep the demo user's memory afterwards")
    args = parser.parse_args()
    load_dotenv(Path(__file__).parent.parent / ".env")
    with MemoryClient(Settings.from_env(database_path=DEMO_DATABASE), embedder=LocalEmbedder()) as memory:
        memory.delete_user(USER_ID)  # start clean
        agent = MyAgent(memory, USER_ID)
        try:
            first, later = new_session_id(), new_session_id()
            for text in ["My sister Anna recommended Hotel Granvia in Kyoto.",
                         "I'm allergic to peanuts.",
                         "I work at Acme as an engineer."]:
                print(f"[chat 1] you: {text}\n          agent: {agent.ask(first, text)[:120]}")
            agent.ask(first, "Actually I left Acme last week and joined Google.")
            for text in ["Which hotel did my sister recommend?", "Where do I work now?", "Any food I should avoid?"]:
                print(f"[chat 2] you: {text}\n          agent: {agent.ask(later, text)[:160]}")
            # The same kind of question again, in a third chat: reasoning memory shows
            # the agent which tool calls answered it before.
            text = "What hotel did Anna suggest?"
            print(f"[chat 3] you: {text}\n          agent: {agent.ask(new_session_id(), text)[:160]}")
            past = agent.memory.reasoning.past_tasks(USER_ID, text)
            print(f"          (similar past task found: {bool(past)}; tool calls this time: {agent.last_tool_calls})")
        finally:
            if not args.keep:
                memory.delete_user(USER_ID)


if __name__ == "__main__":
    main()
