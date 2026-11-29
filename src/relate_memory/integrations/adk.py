"""Google ADK (Agent Development Kit) integration: relate-memory as an ADK memory service.

An ADK agent gets this memory in three ways, from one object:

    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from relate_memory import Memory
    from relate_memory.integrations.adk import RelateMemoryService

    memory_service = RelateMemoryService(Memory("memory.rl"))
    agent = memory_service.agent("gemini-2.5-flash", instruction="You are a helpful assistant.")
    runner = Runner(agent=agent, app_name="my_app", session_service=InMemorySessionService(),
                    memory_service=memory_service)

agent() is a plain LlmAgent with three things added; to build your own, add them yourself:

    LlmAgent(..., instruction=lambda ctx: "You are a helpful assistant.\n\n" + memory_service.instruction(),
             tools=[preload_memory, *memory_service.tools()],     # recall
             after_agent_callback=memory_service.remember_turn)   # learning

- Recall: ADK's `preload_memory` (and `load_memory`) tools ask the memory
  service; it answers with the current facts and preferences that match, how
  similar past questions were answered, and the matching messages from
  earlier conversations (dated, and marked when what they said has since
  changed).
- Tools: `tools()` gives the agent memory's own tools (facts about an entity,
  mentions, preference history, message search...) as ADK tools.
- Learning: `remember_turn` (an after-agent callback) saves each turn's
  messages, learns facts and preferences from them (one LLM call per
  message, with the Memory's own LLM), and records how the turn was answered
  (reasoning memory), so similar later questions reuse what worked.

Each ADK user has their own memory. By default memory is also kept apart per
ADK app (the memory user id is "<app_name>:<user_id>"); pass
`share_across_apps=True` to give a user one memory for all apps.

Needs `pip install "relate-memory[adk]"` (google-adk, Python 3.11+).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.events import Event
from google.adk.memory.base_memory_service import (
    BaseMemoryService,
    SearchMemoryResponse,
)
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions import BaseSessionService, Session
from google.adk.tools import preload_memory
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from relate_memory.agent.prompts import SYSTEM_PROMPT, TOOLS_GUIDE
from relate_memory.agent.tool_specs import TOOL_SPECS
from relate_memory.agent.tools import MemoryTools, ToolCall
from relate_memory.ingestion import ConversationSummarizer
from relate_memory.memory import out_of_date_note, past_tasks_block
from relate_memory.memory.preferences import preferences_block
from relate_memory.memory_api import AddResult, Memory

# How to read what memory shows, from relate-memory's own agent prompt (one source for both).
GUIDE = "How to use this memory:" + SYSTEM_PROMPT.split("How to use this memory:", 1)[1].split("{tools_guide}", 1)[0]

# Session id for memories added without one (add_events_to_memory with no
# session_id, add_memory).
LOOSE_EVENTS = "adk-events"
EXPLICIT_MEMORIES = "adk-memories"
# Invocation id of the earlier messages open_session puts in a new ADK session:
# not a turn of this run, so remember_turn never saves them again.
EARLIER = "relate-memory-earlier"


@dataclass
class RememberedTurn:
    """What RelateMemoryService.remember saved for one turn.

    Attributes:
        saved: The turn's saved messages and what memory learned from them.
        trace_id: The turn's reasoning trace, for Memory.set_feedback (👍/👎);
            None if the turn had no question and answer to record.
        calls: The turn's tool calls, round by round, as recorded. Empty if none.
    """

    saved: AddResult
    trace_id: str | None
    calls: list[ToolCall]


class RelateMemoryService(BaseMemoryService):
    """An ADK memory service backed by relate-memory, with its tools and a learning callback.

    Pass it to ADK's Runner as `memory_service`; add `tools()` and ADK's
    `preload_memory` to the agent's tools, and `remember_turn` as its
    `after_agent_callback` (see the module's example).

    Saving is the app's choice, as in ADK: `remember_turn` saves every turn
    (and records reasoning memory); `add_session_to_memory(session)` saves a
    whole session (only its messages not saved yet, so calling it again is
    safe). Both save the same messages: every user and agent message with
    text, in order.

    Attributes:
        memory: The relate-memory Memory (its file, LLM and embedder).
        learn: Learn facts and preferences from saved messages (an LLM call
            per message); False only saves and searches messages.
    """

    def __init__(
        self, memory: Memory, *, share_across_apps: bool = False, learn: bool = True, search_limit: int = 5,
    ) -> None:
        """Set up the service on an open Memory.

        Args:
            memory: e.g. Memory("memory.rl"); its LLM learns from messages.
            share_across_apps: One memory per ADK user for all apps (True), or
                one per app and user (False, ADK's own scoping).
            learn: Learn facts and preferences when saving (an LLM call per message).
            search_limit: The most entities and messages a search returns, e.g. 5.
        """
        self.memory = memory
        self.learn = learn
        self._share = share_across_apps
        self._limit = search_limit
        self._lock = asyncio.Lock()  # saves run one at a time, so a session's messages stay in order
        # Memory-tool calls of the turns in progress, by (invocation id, function call id),
        # for remember_turn to record with the turn.
        self._calls: dict[tuple[str, str], ToolCall] = {}
        # Turns already saved: with sub-agents, each agent's callback fires for the same turn.
        self._remembered: dict[str, None] = {}

    def instruction(self, now: datetime | None = None) -> str:
        """Return guidance to add to the agent's instruction: how to read memory and use its tools.

        Today's date (memory shows the date of each message, so the model
        can judge what is current), how to treat what memory shows
        (preferences, similar past tasks, who said a fact, facts that
        changed or were corrected, out-of-date messages), and when memory's
        tools are worth calling. The same guidance as relate-memory's own
        agent. Has no curly braces, so it is safe in ADK's instruction
        templates.

        Args:
            now: The date to give as today; None is the real now.

        Returns:
            The guidance, e.g. instruction=lambda ctx: "You are a travel assistant.\n\n" + service.instruction().
        """
        today = (now or datetime.now().astimezone()).strftime("%A %Y-%m-%d %H:%M")
        return f"Today is {today}. Messages from memory show the date they were written.\n\n{GUIDE.strip()}\n{TOOLS_GUIDE}"

    def agent(
        self,
        model: Any,
        *,
        name: str = "assistant",
        instruction: str = "You are a helpful assistant.",
        tools: Sequence[Any] = (),
        on_remembered: Callable[[RememberedTurn], Awaitable[None] | None] | None = None,
    ) -> LlmAgent:
        """Return an ADK agent with this memory: what memory knows in its prompt, memory's tools, and learning.

        The agent gets ADK's preload_memory (each turn, what memory knows about
        the message goes in the prompt), memory's own tools, your `tools`, and
        memory's learning callback (each turn is saved and learned from). Its
        instruction is yours followed by memory's guidance, dated each turn.
        For other LlmAgent options (sub-agents, more callbacks), build the
        LlmAgent yourself with tools(), instruction() and remember_turn.

        Args:
            model: Any ADK model, e.g. "gemini-2.5-flash" or
                OpenAILlm(model="my-model", api_key=key, base_url=url).
            name: The agent's name, e.g. "assistant".
            instruction: The agent's own instruction, e.g. "You are a friendly travel assistant.".
            tools: The agent's other tools, given after memory's. Empty by default.
            on_remembered: Called (or awaited) after each turn is saved, with what
                was saved and learned and the trace id (e.g. to show what memory
                learned, or for Memory.set_feedback); None for none.

        Returns:
            The agent, for ADK's Runner (with this service as its memory_service).
        """
        async def after_agent(callback_context: Any) -> None:
            turn = await self.remember(callback_context)
            if turn is not None and on_remembered is not None:
                result = on_remembered(turn)
                if inspect.isawaitable(result):
                    await result

        base = instruction.rstrip()
        return LlmAgent(
            name=name, model=model,
            # A function, not a string: ADK fills {placeholders} in instruction strings.
            instruction=lambda ctx: f"{base}\n\n{self.instruction()}",
            tools=[preload_memory, *self.tools(), *tools],
            after_agent_callback=after_agent if on_remembered is not None else self.remember_turn,
        )

    async def open_session(
        self, session_service: BaseSessionService, *, app_name: str, user_id: str, session_id: str,
        agent_name: str = "assistant",
    ) -> Session:
        """Return the ADK session for one of memory's chats, started with the chat's earlier messages.

        ADK's session service may not have a chat that memory has (its
        InMemorySessionService forgets everything on a restart). Then the
        session is created with memory's copy of the chat's messages, so the
        model sees the conversation so far; they are not saved to memory
        again. A session ADK already has is returned as it is.

        Args:
            session_service: ADK's session service, e.g. runner.session_service.
            app_name: The ADK app, e.g. "my_app".
            user_id: The ADK user, e.g. "alice".
            session_id: The chat, e.g. "chat-1".
            agent_name: The name of the agent the earlier answers are from, e.g. "assistant".

        Returns:
            The session, with memory's messages of the chat if it was new (none for a new chat).
        """
        session = await session_service.get_session(app_name=app_name, user_id=user_id, session_id=session_id)
        if session is not None:
            return session
        session = await session_service.create_session(app_name=app_name, user_id=user_id, session_id=session_id)
        earlier = await asyncio.to_thread(self.memory.conversation, self.user_id(app_name, user_id), session_id)
        for m in earlier:
            by_user = m.role == "user"
            await session_service.append_event(session, Event(
                invocation_id=EARLIER, author="user" if by_user else agent_name,
                content=types.Content(role="user" if by_user else "model", parts=[types.Part.from_text(text=m.content)]),
                timestamp=m.created_at.timestamp() if m.created_at else time.time(),
            ))
        return session

    def user_id(self, app_name: str, user_id: str) -> str:
        """Return the memory user id for an ADK app and user, e.g. "my_app:alice"."""
        return user_id if self._share else f"{app_name}:{user_id}"

    # --- saving -----------------------------------------------------------------

    async def add_session_to_memory(self, session: Session) -> None:
        """Save a session's messages not saved yet, and learn from them.

        A session may be added many times: the messages already in memory for
        it are skipped (by count, in order), so only new ones are saved.

        Args:
            session: The ADK session.
        """
        user = self.user_id(session.app_name, session.user_id)
        messages = _messages(session.events)
        async with self._lock:
            saved = await asyncio.to_thread(self.memory.conversation, user, session.id)
            new = messages[len(saved):]
            if new:
                await asyncio.to_thread(self.memory.add, new, user, session.id, self.learn)

    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Save some events' messages (a delta, e.g. the latest turn), and learn from them.

        Args:
            app_name: The ADK app.
            user_id: The ADK user.
            events: The events to save; those without text are skipped.
            session_id: The session they belong to; None saves them in a
                session of their own ("adk-events").
            custom_metadata: Ignored.
        """
        messages = _messages(events)
        if messages:
            async with self._lock:
                await asyncio.to_thread(
                    self.memory.add, messages, self.user_id(app_name, user_id), session_id or LOOSE_EVENTS, self.learn,
                )

    async def add_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memories: Sequence[MemoryEntry],
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Save explicit memory items, and learn from them.

        Each item is saved as a message: as the user's when its author is
        "user" or missing (so facts in it count as the user's), else as the
        assistant's. They go in a session of their own ("adk-memories").

        Args:
            app_name: The ADK app.
            user_id: The ADK user.
            memories: e.g. [MemoryEntry(content=Content(parts=[Part(text="I'm vegetarian.")]))].
            custom_metadata: Ignored.
        """
        messages = []
        for entry in memories:
            text = _text(entry.content)
            if text:
                role = "user" if entry.author in (None, "user") else "assistant"
                messages.append({"role": role, "content": text, "created_at": _parse_time(entry.timestamp)})
        if messages:
            async with self._lock:
                await asyncio.to_thread(
                    self.memory.add, messages, self.user_id(app_name, user_id), EXPLICIT_MEMORIES, self.learn,
                )

    # --- recall -----------------------------------------------------------------

    async def search_memory(self, *, app_name: str, user_id: str, query: str) -> SearchMemoryResponse:
        """Find what memory knows that is relevant to a query (no LLM call).

        Args:
            app_name: The ADK app.
            user_id: The ADK user.
            query: Usually the user's message, e.g. "Which hotel did my sister recommend?".

        Returns:
            First, if there is any, one entry by "memory" with the current
            facts about the entities the query names, the user's
            preferences, and how similar past questions were answered. Then
            the matching messages from all the user's conversations, best
            first, each with its author ("user" or "assistant"), time, id
            (for delete_memory) and a note when what it said, or what an
            answer relied on, has since changed. An answer the user marked
            right (👍) says so; one they marked wrong (👎) is left out.
            Empty if memory knows nothing relevant.
        """
        return await asyncio.to_thread(self._search, self.user_id(app_name, user_id), query)

    def _search(self, user: str, query: str) -> SearchMemoryResponse:
        client = self.memory.client
        found = self.memory.search(query, user_id=user, limit=self._limit)
        sections = []
        facts = list(dict.fromkeys(f for e in found.entities for f in e.facts))
        if facts:
            sections.append("<known_facts>\n" + "\n".join(f"- {f}" for f in facts) + "\n</known_facts>")
        if prefs := preferences_block(client.long_term.preferences.active(user)):
            sections.append(prefs)
        if past := past_tasks_block(client.reasoning.past_tasks(user, query)):
            sections.append(past)
        entries = []
        if sections:
            entries.append(MemoryEntry(author="memory", content=_content("\n\n".join(sections))))
        ids = [h.message.id for h in found.messages]
        ended = client.long_term.entities.ended_facts_stated_in(ids)
        answers = client.reasoning.answer_status(user, ids)
        # A note's or an email's words are by their source, e.g. 'email "Moving!" from Anna'.
        sources = client.sources.labels(user, [h.session_id for h in found.messages])
        for hit in found.messages:
            m = hit.message
            answer = answers.get(m.id)
            if answer and answer.feedback == "down":
                continue  # the user said this answer was wrong: don't show it again
            note = out_of_date_note(ended.get(m.id, []) + (answer.ended_facts if answer else []))
            if answer and answer.feedback == "up":
                note += " [the user confirmed this answer]"
            entries.append(MemoryEntry(
                id=m.id,
                author=sources.get(hit.session_id) or ("user" if m.role == "user" else "assistant"),
                timestamp=m.created_at.isoformat() if m.created_at else None,
                content=_content(m.content + note),
                custom_metadata={"session_id": hit.session_id},
            ))
        return SearchMemoryResponse(memories=entries)

    async def delete_memory(self, *, app_name: str, user_id: str, memory_id: str | None = None) -> None:
        """Delete one saved message, by the id search_memory gave it.

        Facts learned from it stay in memory (as when deleting a message
        directly). Does nothing if this user has no message with that id.

        Args:
            app_name: The ADK app.
            user_id: The ADK user.
            memory_id: A MemoryEntry.id from search_memory.
        """
        if memory_id:
            await asyncio.to_thread(
                self.memory.client.short_term.delete_message, self.user_id(app_name, user_id), memory_id,
            )

    # --- tools and the learning callback --------------------------------------------

    def tools(self, include_summary: bool = True) -> list[BaseTool]:
        """Return memory's tools as ADK tools, for the agent's `tools`.

        The same tools as relate-memory's own agent: search_memory,
        get_entity_mentions, get_entity_relations, find_entities,
        get_preference_history and (if the Memory has an LLM)
        summarize_conversation. They only read memory, for the user and
        session of the call; remember_turn records how they were used.

        Args:
            include_summary: Also give summarize_conversation (needs the Memory's LLM).

        Returns:
            The tools, in that order.
        """
        specs = [s["function"] for s in TOOL_SPECS]
        if not include_summary or not self._has_llm():
            specs = [s for s in specs if s["name"] != "summarize_conversation"]
        return [_MemoryTool(self, spec) for spec in specs]

    def _has_llm(self) -> bool:
        try:
            return self.memory.llm is not None
        except RuntimeError:  # no LLM given and none set up in the environment
            return False

    async def remember_turn(self, callback_context: Any) -> None:
        """After-agent callback: save the turn, learn from it, and record how it was answered.

        Use it as the agent's `after_agent_callback` (with sub-agents, it
        saves each turn once). It never changes the agent's answer. See
        remember().

        Args:
            callback_context: ADK's callback context for the turn.
        """
        await self.remember(callback_context)
        return None

    async def remember(self, callback_context: Any) -> RememberedTurn | None:
        """Save the turn's messages, learn from them, and record the turn in reasoning memory.

        Saves the turn's messages (the user's and the agent's, with text) to
        memory and learns from them, then records the question, the answer,
        and the tools called (memory's own, with what they found and whether
        they led to the answer, and any other tool). With sub-agents, each
        turn is saved once. Call it from your own after-agent callback to get
        what was saved (e.g. to show what memory learned, or the trace id for
        👍/👎); that callback must return None, or ADK replaces the answer.

        Args:
            callback_context: ADK's callback context for the turn.

        Returns:
            What was saved; None if the turn was already saved or has no
            message with text.
        """
        session = callback_context.session
        user = self.user_id(session.app_name, session.user_id)
        invocation = callback_context.invocation_id
        if invocation in self._remembered:
            return None
        self._remembered[invocation] = None
        while len(self._remembered) > 1000:  # remember only the latest turns
            del self._remembered[next(iter(self._remembered))]
        try:
            events = [e for e in session.events if e.invocation_id == invocation]
            messages = _messages(events)
            if not messages:
                return None
            async with self._lock:
                saved = await asyncio.to_thread(self.memory.add, messages, user, session.id, self.learn)
            question = next((m for m in saved.messages if m.role == "user"), None)
            reply = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), None)
            if question is None or reply is None:
                return RememberedTurn(saved, None, [])
            calls = self._turn_calls(invocation, events)
            started = datetime.fromtimestamp(events[0].timestamp, tz=UTC)
            trace_id = await asyncio.to_thread(self.memory.record_turn, user, session.id, question, reply, calls, started)
            return RememberedTurn(saved, trace_id, calls)
        finally:
            for key in [k for k in self._calls if k[0] == invocation]:  # what is left of this turn
                del self._calls[key]

    def _turn_calls(self, invocation: str, events: list[Event]) -> list[ToolCall]:
        """The turn's tool calls, round by round (one model reply = one round)."""
        results = {r.id: r.response for e in events for r in e.get_function_responses()}
        calls, step = [], 0
        for event in events:
            requested = event.get_function_calls()
            if not requested:
                continue
            step += 1
            for fc in requested:
                call = self._calls.pop((invocation, fc.id or ""), None)
                if call is None:  # another tool (load_memory, a search tool...): what it returned
                    result = json.dumps(results.get(fc.id), default=str)[:2000]
                    call = ToolCall(fc.name or "", json.dumps(fc.args or {}, default=str), result, found=bool(results.get(fc.id)))
                call.step = step
                calls.append(call)
        return calls


class _MemoryTool(BaseTool):
    """One of memory's tools as an ADK tool (declared with its JSON schema)."""

    def __init__(self, service: RelateMemoryService, spec: dict[str, Any]) -> None:
        super().__init__(name=spec["name"], description=spec["description"])
        self._service = service
        self._schema = spec["parameters"]

    def _get_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name, description=self.description, parameters_json_schema=self._schema,
        )

    async def run_async(self, *, args: dict[str, Any], tool_context: ToolContext) -> str:
        service = self._service
        session = tool_context.session
        user = service.user_id(session.app_name, session.user_id)
        summarizer = ConversationSummarizer(service.memory.client, service.memory.llm) if self.name == "summarize_conversation" else None
        tools = MemoryTools(service.memory.client, session.id, user, summarizer=summarizer)
        call = await asyncio.to_thread(tools.call, self.name, json.dumps(args))
        if tool_context.function_call_id:
            service._calls[(tool_context.invocation_id, tool_context.function_call_id)] = call
        return call.result


def _text(content: types.Content | None) -> str:
    """The text of a message: its text parts (not the model's thoughts), joined."""
    if not content or not content.parts:
        return ""
    return " ".join(p.text for p in content.parts if p.text and not p.thought).strip()


def _messages(events: Sequence[Event]) -> list[dict[str, Any]]:
    """The events that are messages: text from the user or an agent, in order (tool calls left out)."""
    out = []
    for event in events:
        if event.partial:
            continue
        text = _text(event.content)
        if text:
            out.append({
                "role": "user" if event.author == "user" else "assistant",
                "content": text,
                "created_at": datetime.fromtimestamp(event.timestamp, tz=UTC) if event.timestamp else None,
            })
    return out


def _content(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def _parse_time(value: str | None) -> datetime | None:
    """An ISO 8601 time as a timezone-aware datetime (UTC if it has no zone); None if missing or unreadable."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
