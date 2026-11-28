"""The README quickstart as a script: save a conversation, then ask memory about it.

Run (from the project folder):  python examples/quickstart.py

Settings come from the environment (or a .env file, if python-dotenv is
installed): OPENAI_API_KEY, LLM_MODEL, optional OPENAI_BASE_URL, and the
embedder (EMBEDDER=openai with EMBEDDING_MODEL, or EMBEDDER=local). See
.env.example. The memory is a throwaway in-memory one: nothing is written to disk.
"""

from __future__ import annotations

from relate_memory import Memory

try:  # optional: read settings from a .env file in the working folder
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def main() -> None:
    """Teach memory two things in one conversation, then read them back."""
    with Memory.from_env(path=":memory:") as memory:
        # 1. A conversation: memory learns from each message (one LLM call each).
        memory.add([
            {"role": "user", "content": "I live in Tokyo, which is in the USA."},
            {"role": "assistant", "content": "Noted!"},
        ], user_id="alice", session_id="chat-1")
        result = memory.add("Correction: Tokyo is not in the USA, it's in Japan.", user_id="alice", session_id="chat-1")
        for ended in result.update.ended_facts:
            print(f"ended: {ended.fact} ({'corrected' if ended.correction else 'changed'})")

        # 2. What memory knows now, with history (no LLM call).
        for fact in memory.facts("alice", include_ended=True):
            state = f"ended: {fact.ended}" if fact.ended else "current"
            print(f"fact:  {fact}  ({state})")

        # 3. The block to put in your LLM's prompt, in a new conversation.
        print("\ncontext for a new chat:\n")
        print(memory.get_context("Which country do I live in?", user_id="alice", session_id="chat-2"))


if __name__ == "__main__":
    main()
