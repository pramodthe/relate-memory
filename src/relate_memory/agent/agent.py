"""The agent: one chat turn.

    1. pick what the LLM should know from memory (get_context)
    2. save the user's message
    3. the LLM answers, calling memory tools (tools.py) if it wants to look further
    4. save the reply
    5. record how it answered: the tool rounds and calls, which ones led to the
       answer, and the entities they touched (reasoning memory)
    6. update long-term memory from both messages (ingestion/writer.py)

Memory reaches the chat LLM two ways: automatically (step 1 puts it in the
system message) and on request (the tools in step 3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from relate_memory.ingestion import ConversationSummarizer, MemoryUpdate, MemoryWriter
from relate_memory.providers.llm import LLM
from relate_memory.memory import MemoryClient, Message, StepRecord, ToolCallRecord
from relate_memory.ontology import Ontology
from relate_memory.text.words import has_word

from .prompts import NO_ANSWER, OUT_OF_ROUNDS_NOTE, SYSTEM_PROMPT, TOOLS_GUIDE
from .tool_specs import TOOL_SPECS
from .tools import MemoryTools, ToolCall


@dataclass
class Turn:
    reply: str
    messages_sent: list[dict[str, Any]]  # the whole exchange with the LLM, tool calls included
    tool_calls: list[ToolCall] = field(default_factory=list)
    memory_update: MemoryUpdate = field(default_factory=MemoryUpdate)  # what step 6 stored
    trace_id: str | None = None  # the reasoning trace recorded in step 5

    @property
    def steps(self) -> list[StepRecord]:
        """Return the tool calls grouped into rounds, as reasoning memory stores them."""
        return steps_of(self.tool_calls)


def mark_useful(calls: list[ToolCall], question: str, answer: str) -> None:
    """Mark the calls that led to the answer, setting `useful` on each call.

    "Found something" isn't enough: a search for "sister" can find the
    user's own earlier question, which says nothing new. A call counts as
    useful if it brought in an entity whose name appears in the answer but
    not in the question: new information that the answer used. A cheap
    rule, no LLM call. Its limits: a call that only confirms a fact, or one
    without entities (preference history), never counts as useful.

    Args:
        calls: This turn's tool calls; changed in place.
        question: The user's message, e.g. "Which hotel did my sister suggest?".
        answer: The reply, e.g. "Hotel Granvia Kyoto, Anna's recommendation."
    """
    question, answer = question.lower(), answer.lower()

    def said(name: str, text: str) -> bool:
        return has_word(text, name)  # whole words; also "C++" and "C#"

    for call in calls:
        names = {n.lower() for n in call.touched} - {"user"}
        call.useful = call.found and any(said(n, answer) and not said(n, question) for n in names)


def record_turn(
    memory: MemoryClient,
    user_id: str,
    session_id: str,
    question: Message,
    reply: str,
    calls: list[ToolCall],
    started_at: datetime,
    success: bool = True,
) -> str:
    """Record how one turn was answered (reasoning memory), from your own agent loop.

    The ready-made Agent does this itself. In your own loop, run tools with
    MemoryTools.call() (not run()), collect the ToolCalls, and call this after
    the reply: similar questions later are then shown the calls that worked.

    Args:
        memory: The memory client.
        user_id: Whose turn, e.g. "alice".
        session_id: Which conversation.
        question: The saved question (from memory.short_term.add_message).
        reply: The answer that was given, or the error if the turn failed.
        calls: The turn's tool calls, from MemoryTools.call(); empty if none.
        started_at: When the turn began (timezone-aware).
        success: False if the turn failed (no answer was given).

    Returns:
        The new trace's id.
    """
    if success:
        mark_useful(calls, question.content, reply)  # which calls led to the answer
    return memory.reasoning.record_trace(
        user_id, session_id, question.content, reply, success, steps_of(calls), started_at, question.id,
    )


def steps_of(calls: list[ToolCall]) -> list[StepRecord]:
    """Group tool calls into rounds (StepRecords), in order.

    Args:
        calls: The tool calls of one turn, in the order they were made.

    Returns:
        One StepRecord per round of the tool loop. Empty if no tools were used.
    """
    steps: dict[int, StepRecord] = {}
    for call in calls:
        try:
            arguments = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            arguments = {"raw": call.arguments}
        steps.setdefault(call.step, StepRecord(call.step)).calls.append(ToolCallRecord(
            name=call.name, arguments=arguments, result=call.result, status=call.status,
            duration_ms=call.duration_ms, touched=call.touched, found=call.found, useful=call.useful,
            used_facts=call.used_facts,
        ))
    return list(steps.values())


class Agent:
    def __init__(
        self,
        memory: MemoryClient,
        llm: LLM,
        user_id: str = "default",
        window_tokens: int = 1000,
        use_tools: bool = True,
        max_tool_rounds: int = 3,
        write_memory: bool = True,
        record_reasoning: bool = True,
        use_past_tasks: bool = True,
        ontology: Ontology | None = None,
    ) -> None:
        self.memory = memory
        self.llm = llm
        # Long-term memory belongs to a user (all their sessions); short-term to a session.
        self.user_id = user_id
        self.window_tokens = window_tokens
        self.use_tools = use_tools
        self.max_tool_rounds = max_tool_rounds
        # Writing memory costs one extra LLM call per message; turn off to save time.
        # Its settings (how much context extraction gets) live on the writer.
        # `ontology` (None = the built-in one) decides which facts it may store.
        self.writer = MemoryWriter(memory, llm, user_id, ontology=ontology) if write_memory else None
        # Whole-conversation summaries, made only when the LLM asks for one (a tool).
        self.summarizer = ConversationSummarizer(memory, llm)
        # Recording how each turn was answered costs no LLM call (graph writes only).
        self.record_reasoning = record_reasoning
        # Show similar past tasks in the prompt (False hides them, e.g. to measure their effect).
        self.use_past_tasks = use_past_tasks

    def handle_turn(self, session_id: str, user_text: str, now: datetime | None = None) -> Turn:
        """Answer one user message, using and updating memory.

        Args:
            session_id: Which conversation, e.g. from new_session_id().
            user_text: What the user wrote.
            now: When the message is written (timezone-aware); None means the
                real now. Set it to replay a conversation from the past (as
                a benchmark does): the agent is told that date as "today".

        Returns:
            The Turn: the reply, what was sent to the LLM, the tool calls, the
            reasoning trace id, and what long-term memory stored.

        Raises:
            LLMError: If the chat LLM can't be reached. The question stays
                saved, and the failed attempt is recorded as a trace with
                success=False.
        """
        started_at = datetime.now(timezone.utc)
        today = now or started_at

        # 1. What the LLM should know. Picked BEFORE saving the new message,
        #    so the message isn't sent twice.
        context = self.memory.get_context(
            self.user_id, session_id, user_text, max_tokens=self.window_tokens, now=today,
            include_reasoning=self.use_past_tasks,
        )

        # 2. Save the question.
        user_message = self.memory.short_term.add_message(self.user_id, session_id, "user", user_text, created_at=now)

        # 3. The LLM answers, calling memory tools if it wants to look further.
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT.format(
                today=f"{today:%A %Y-%m-%d %H:%M}",
                context=context, tools_guide=TOOLS_GUIDE if self.use_tools else "",
            )},
            {"role": "user", "content": user_text},
        ]
        tools = MemoryTools(
            self.memory, session_id, self.user_id, skip_ids={user_message.id}, summarizer=self.summarizer
        )
        calls: list[ToolCall] = []  # filled in by _answer, so a failed turn still has them
        try:
            reply = self._answer(messages, tools, calls)
        except Exception as error:
            # 5 (early). Record the failed attempt, then let the error reach the app.
            if self.record_reasoning:
                record_turn(self.memory, self.user_id, session_id, user_message, f"Error: {error}", calls,
                            started_at, success=False)
            raise

        # 4. Save the answer, so the next turn remembers it too.
        reply_message = self.memory.short_term.add_message(
            self.user_id, session_id, "assistant", reply, created_at=now,
        )

        # 5. Record how it answered (reasoning memory), marking the calls that
        #    led to the answer, so later questions reuse only those.
        trace_id = None
        if self.record_reasoning:
            trace_id = record_turn(self.memory, self.user_id, session_id, user_message, reply, calls, started_at)
        else:
            mark_useful(calls, user_text, reply)  # still shown in the app

        # 6. Update long-term memory from both messages.
        update = self.writer.write(session_id, [user_message, reply_message]) if self.writer else MemoryUpdate()

        return Turn(reply=reply, messages_sent=messages, tool_calls=calls, memory_update=update, trace_id=trace_id)

    def _answer(self, messages: list[dict[str, Any]], tools: MemoryTools, calls: list[ToolCall]) -> str:
        """Run the tool loop and return the reply; each tool call is appended to `calls`.

        Ask the LLM. If it answers, we're done. If it asks for tools instead,
        run them, add the results to the messages, and ask again. Stop after
        max_tool_rounds, so a confused model can't loop forever. Each round
        is one step: the tools the LLM asked for together.
        """
        for step in range(1, (self.max_tool_rounds if self.use_tools else 0) + 1):
            response = self.llm.complete(messages, tools=TOOL_SPECS)
            if not response.tool_calls:
                messages.append({"role": "assistant", "content": response.content or ""})
                return response.content or ""

            # The LLM's request goes into the history, so it knows what it asked for...
            messages.append({
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                    for c in response.tool_calls
                ],
            })
            # ...followed by one "tool" message per call, matched by tool_call_id.
            for c in response.tool_calls:
                calls.append(tools.call(c.function.name, c.function.arguments, step=step))
                messages.append({"role": "tool", "tool_call_id": c.id, "content": calls[-1].result})

        # Out of rounds (or tools off): answer with what it has, no more tools.
        # After tool rounds, say so plainly: without the note, the model can
        # return an empty reply (seen in the LongMemEval benchmark).
        if calls:
            messages.append({"role": "system", "content": OUT_OF_ROUNDS_NOTE})
        reply = self.llm.chat(messages).strip() or NO_ANSWER
        messages.append({"role": "assistant", "content": reply})
        return reply
