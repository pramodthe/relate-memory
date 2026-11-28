"""Conversation summaries, made only when asked for (on demand).

Our prompt never grows (a recent window + search excerpts), so there is no
need to summarize every turn. A summary is for questions about the whole
conversation ("what have we discussed?", "where did we leave off?"), which
search can't answer: no single old message looks like those questions.

A summary is a separate LLM call with only a system prompt and the
conversation (no tools, no memory). Two ways, chosen by size:

1. The whole conversation fits in one call (almost always): send all the
   original messages. The most accurate, nothing is summarized twice.
2. It doesn't fit (a conversation longer than the model can read): update
   instead. Send the saved summary + the messages after it, so the input
   stays small however long the conversation grows:

       summary 2 = LLM(summary 1 + messages after summary 1)

   Where the summary meets the new messages, meaning can be split ("I love
   apple" | "pie, but I hate plain apples"). So the call also gets the last
   messages the summary already covers, marked as context only. If even the
   new messages don't fit, they are sent in parts, split between turns
   (never between a question and its answer), each part updating the
   summary in turn.

The summary is saved on the Conversation node with the position of the last
message it covers, so asking again costs nothing until there are new
messages. The original messages are never changed or deleted.
"""

from __future__ import annotations

from relate_memory.providers.llm import LLM
from relate_memory.memory import MemoryClient, Message

SUMMARY_PROMPT = """Summarize this conversation between a user and an assistant.
Capture the key points, decisions and open questions. When a later message
corrects or changes something said earlier, keep only the latest version.
Keep names, dates and numbers exactly as written. Call the user "the user"
and don't guess their gender. Write plain prose, at most about 200 words.
Answer with the summary only."""

UPDATE_PROMPT = """You keep the summary of a long conversation between a user and an assistant.
You get the summary so far, the last messages it already covers (for context
only: they are in the summary), and the new messages. Write the summary of the
whole conversation including the new messages. Capture the key points,
decisions and open questions. When a new message corrects or changes
something, keep only the latest version. Keep names, dates and numbers exactly
as written. Call the user "the user" and don't guess their gender. Write plain
prose, at most about 300 words. Answer with the summary only."""

NOTHING_YET = "This conversation has no earlier messages to summarize yet."

# Already-summarized messages repeated before the new ones, so meaning isn't
# split where the summary meets them.
OVERLAP_MESSAGES = 2
# Room kept in each update call for the summary so far and the overlap.
UPDATE_RESERVE_TOKENS = 3_000


class ConversationSummarizer:
    """Makes and saves whole-conversation summaries.

    Attributes:
        memory: Where the messages and the saved summary are read and written.
        llm: The LLM that writes the summary.
        max_input_tokens: The most conversation text sent in one call.
    """

    def __init__(self, memory: MemoryClient, llm: LLM, max_input_tokens: int = 60_000) -> None:
        self.memory = memory
        self.llm = llm
        # A safety limit, kept well below the chat model's context window
        # (check your model's limit), leaving room for the prompt and the answer.
        self.max_input_tokens = max_input_tokens

    def summarize(self, user_id: str, session_id: str, exclude_ids: set[str] | None = None) -> str:
        """Return a summary of the whole conversation, making a new one if needed.

        If the saved summary already covers every message, it is returned
        with no LLM call. Otherwise, if the conversation fits in one call,
        the summary is made again from all the original messages. If it
        doesn't fit, the saved summary is updated with the newer messages
        (in several calls if they are many). The new summary is saved.

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation.
            exclude_ids: Messages to leave out, e.g. the question being
                answered right now ("summarize our chat" isn't worth summarizing).

        Returns:
            The summary text, or a short note if the conversation has nothing
            to summarize yet.

        Raises:
            ValueError: If a single message is too long for one call; the
                saved summary is unchanged.
            LLMError: If an LLM call fails; the saved summary is unchanged.
        """
        skip = exclude_ids or set()
        messages = [m for m in self.memory.short_term.get_conversation(user_id, session_id) if m.id not in skip]
        if not messages:
            return NOTHING_YET

        saved = self.memory.short_term.get_summary(user_id, session_id)
        if saved and saved.covers_up_to >= messages[-1].position:
            return saved.text

        if self._tokens(messages) <= self.max_input_tokens:
            summary = self._summarize_all(messages)
        else:
            summary = self._update(saved.text if saved else "", messages, saved.covers_up_to if saved else -1)
        self.memory.short_term.save_summary(user_id, session_id, summary, covers_up_to=messages[-1].position)
        return summary

    def _summarize_all(self, messages: list[Message]) -> str:
        """Summarize the whole conversation from its original messages, in one call."""
        return self.llm.chat([
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": _transcript(messages)},
        ]).strip()

    def _update(self, summary: str, messages: list[Message], covers_up_to: int) -> str:
        """Add the messages after `covers_up_to` to the summary, part by part."""
        covered = [m for m in messages if m.position <= covers_up_to]
        new = [m for m in messages if m.position > covers_up_to]
        for part in self._parts(new):
            overlap = covered[-OVERLAP_MESSAGES:]
            summary = self.llm.chat([
                {"role": "system", "content": UPDATE_PROMPT},
                {"role": "user", "content": (
                    f"Summary so far:\n{summary or '(none yet)'}\n\n"
                    f"Last messages already in the summary (context only):\n{_transcript(overlap) or '(none)'}\n\n"
                    f"New messages:\n{_transcript(part)}"
                )},
            ]).strip()
            covered += part
        return summary

    def _parts(self, messages: list[Message]) -> list[list[Message]]:
        """Split messages into parts that fit one update call, only between turns.

        A turn is a user message and the replies after it; a part starts at
        a turn's beginning, so a question stays with its answer. A turn too
        long for one part is split between its messages.
        """
        budget = self.max_input_tokens - UPDATE_RESERVE_TOKENS
        turns: list[list[Message]] = []
        for m in messages:
            if m.role == "user" or not turns:
                turns.append([])
            turns[-1].append(m)

        parts: list[list[Message]] = [[]]
        for turn in turns:
            if parts[-1] and self._tokens(parts[-1] + turn) > budget:
                parts.append([])
            if self._tokens(turn) <= budget:
                parts[-1].extend(turn)
                continue
            for m in turn:  # a turn too long for one part: split between its messages
                if self._tokens([m]) > budget:
                    raise ValueError(f"message #{m.position} is too long to summarize in one call")
                if parts[-1] and self._tokens(parts[-1] + [m]) > budget:
                    parts.append([])
                parts[-1].append(m)
        return parts

    def _tokens(self, messages: list[Message]) -> int:
        return self.memory.tokens.count(_transcript(messages))


def _transcript(messages: list[Message]) -> str:
    """Write messages as "role: text" lines, oldest first."""
    return "\n".join(f"{m.role}: {m.content}" for m in messages)
