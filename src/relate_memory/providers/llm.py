"""LLM clients: send chat messages, get replies (and tool calls) back.

Memory uses an LLM to extract facts from messages and to write summaries;
the ready-made Agent also chats with it. Any object with `chat` and
`complete` like OpenAICompatibleLLM works (see ChatModel).

    OpenAICompatibleLLM(model="gpt-4o-mini")                         OpenAI
    OpenAICompatibleLLM(model="llama3.2", base_url="http://localhost:11434/v1", api_key="ollama")
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from openai import APIError, OpenAI
from openai.types.chat import ChatCompletionMessage

from relate_memory.config import LLMSettings

# Raised when a call to the LLM server fails: no connection, timeout, rate
# limit, wrong key... Callers catch LLMError, so they don't depend on the
# openai package directly.
LLMError = APIError


@runtime_checkable
class ChatModel(Protocol):
    """What memory needs from an LLM client."""

    def chat(self, messages: list[dict[str, Any]], temperature: float | None = None) -> str: ...

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ChatCompletionMessage: ...


class OpenAICompatibleLLM:
    """A chat model behind any OpenAI-compatible API (OpenAI, Nebius, Ollama, LM Studio...).

    Attributes:
        settings: The server, key, model and default temperature in use.
    """

    def __init__(
        self,
        model: str | LLMSettings,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.3,
    ) -> None:
        """Set up the client (no request is made yet).

        Args:
            model: The model name, e.g. "gpt-4o-mini"; or a whole LLMSettings
                (then the other arguments are ignored).
            api_key: The key; None uses OPENAI_API_KEY (the openai package reads it).
            base_url: The API address, e.g. "http://localhost:11434/v1"; None
                uses OPENAI_BASE_URL or OpenAI.
            temperature: The default randomness, 0 to 2, e.g. 0.3.
        """
        if isinstance(model, LLMSettings):
            self.settings = model
        else:
            self.settings = LLMSettings(base_url=base_url, api_key=api_key, model=model, temperature=temperature)
        self._client = OpenAI(base_url=self.settings.base_url, api_key=self.settings.api_key)

    @classmethod
    def from_env(cls) -> OpenAICompatibleLLM:
        """Return a client set up from OPENAI_BASE_URL, OPENAI_API_KEY, LLM_MODEL and LLM_TEMPERATURE.

        Raises:
            RuntimeError: If OPENAI_API_KEY or LLM_MODEL is not set.
        """
        return cls(LLMSettings.from_env())

    @property
    def model(self) -> str:
        """Return the model name, e.g. "gpt-4o-mini"."""
        return self.settings.model

    def chat(self, messages: list[dict[str, Any]], temperature: float | None = None) -> str:
        """Return just the reply text (temperature: None = the default).

        Raises:
            LLMError: If the server can't be reached or refuses the request.
        """
        return self.complete(messages, temperature=temperature).content or ""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> ChatCompletionMessage:
        """Return the whole reply message: its .content, and .tool_calls if it asked for tools.

        Args:
            messages: The chat so far, OpenAI format ({"role": ..., "content": ...}).
            tools: Tool definitions the model may call (OpenAI format), or None.
            temperature: Overrides the default for this one call; None = the default.

        Returns:
            The assistant message.

        Raises:
            LLMError: If the server can't be reached or refuses the request.
        """
        response = self._client.chat.completions.create(
            model=self.settings.model,
            messages=messages,
            temperature=self.settings.temperature if temperature is None else temperature,
            **({"tools": tools} if tools else {}),
        )
        return response.choices[0].message


# The name the rest of the package (and older code) uses.
LLM = OpenAICompatibleLLM
