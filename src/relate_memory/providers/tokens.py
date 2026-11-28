"""Token counters: how much text fits in the LLM's prompt.

LLMs read text as tokens (word pieces), not characters, and their limits
are in tokens. Memory uses a counter to size the recent-messages window and
to decide when a conversation summary needs several parts.

    ApproxTokenCounter()               about 4 characters per token, no download (default)
    HFTokenCounter("deepseek-ai/DeepSeek-V3")   the model family's real tokenizer
                                       (pip install "relate-memory[local]")

"4 characters per token" holds for plain English; numbers, code, Japanese or
emoji use more tokens per character, so the exact counter is better there.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class TokenCounter(Protocol):
    """What memory needs from a token counter."""

    def count(self, text: str) -> int: ...

    def keep_last(self, text: str, max_tokens: int) -> str: ...


class ApproxTokenCounter:
    """Estimates tokens as characters / 4: no download, good for English text."""

    CHARS_PER_TOKEN = 4

    def count(self, text: str) -> int:
        """Return the estimated number of tokens in `text` (0 for empty text)."""
        return -(-len(text) // self.CHARS_PER_TOKEN)  # round up

    def keep_last(self, text: str, max_tokens: int) -> str:
        """Return about the last `max_tokens` tokens of `text`, with "..." in front if cut.

        Args:
            text: Any text.
            max_tokens: The most tokens to keep, e.g. 200.

        Returns:
            `text` unchanged if it fits, else its end, starting at a word boundary.
        """
        limit = max_tokens * self.CHARS_PER_TOKEN
        if len(text) <= limit:
            return text
        tail = text[-limit:]
        space = tail.find(" ")
        return "..." + (tail[space + 1:] if 0 <= space < 20 else tail).lstrip()


class HFTokenCounter:
    """Counts tokens exactly, with a Hugging Face tokenizer of the LLM's family.

    Needs the `local` extra. Downloads tokenizer.json once, then uses the
    local cache. Each model family splits text differently, so match it to
    the LLM you chat with.
    """

    def __init__(self, tokenizer_name: str = "deepseek-ai/DeepSeek-V3") -> None:
        """Load the tokenizer.

        Args:
            tokenizer_name: A Hugging Face repo with a tokenizer.json, e.g.
                "deepseek-ai/DeepSeek-V3".

        Raises:
            ImportError: If the `local` extra is not installed.
        """
        try:
            from tokenizers import Tokenizer
        except ImportError as error:
            raise ImportError(
                'HFTokenCounter needs the "local" extra: pip install "relate-memory[local]"'
            ) from error
        self._tokenizer = Tokenizer.from_pretrained(tokenizer_name)

    def count(self, text: str) -> int:
        """Return the number of tokens in `text`."""
        # add_special_tokens=False: count only the text itself, not the
        # start/end markers the model adds once per request.
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def keep_last(self, text: str, max_tokens: int) -> str:
        """Return the last `max_tokens` tokens of `text`, with "..." in front if cut.

        Args:
            text: Any text.
            max_tokens: The most tokens to keep, e.g. 200.

        Returns:
            `text` unchanged if it fits, else its end.
        """
        # Each token knows where it sits in the original string (its offsets),
        # so the string is cut there instead of decoding tokens back to text.
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        if len(encoding.ids) <= max_tokens:
            return text
        start = encoding.offsets[-max_tokens][0]  # character where the kept part begins
        return "..." + text[start:].lstrip()
