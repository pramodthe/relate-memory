"""Reasoning memory: a record of how the agent answered each question.

Short-term memory keeps what was said; long-term memory keeps what is true.
Reasoning memory keeps the agent's work: which tools it called, round by
round, with what arguments and results, which entities that touched, and
whether the turn succeeded. Without it, that work is shown once and lost.

One trace per answered question:

    (:User)-[:HAS_TRACE]->(:ReasoningTrace {task, outcome, success})
        -[:INITIATED_BY]->(:Message)            the question
        -[:HAS_STEP]->(:ReasoningStep)          one round of the tool loop
            -[:USES_TOOL]->(:ToolCall)-[:INSTANCE_OF]->(:Tool)
            -[:TOUCHED]->(:Entity)

It records actions, not the model's hidden thinking: only what our code sees.
Recording costs no LLM call, just graph writes and a local embedding of the
question (so similar past questions can be found later).

The agent reads it back too: past_tasks() finds earlier questions like the
new one, with the tool calls that found their answers, and past_tasks_block()
turns them into the <similar_past_tasks> part of the prompt. The agent reuses
the way an answer was found, not the old answer itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from relate_memory.graph import Database
from relate_memory.memory.entities import Relation, _to_relation
from relate_memory.providers.embeddings import embed_query
from relate_memory.text import Embedder

from . import reasoning_cypher as cypher

# Tool results can be long; a trace keeps the start, enough to see what came back.
MAX_RESULT_CHARS = 2000


@dataclass
class ToolCallRecord:
    """One tool call, as the agent made it."""

    name: str  # e.g. "find_entities"
    arguments: dict[str, Any]  # e.g. {"query": "museum"}
    result: str  # what the tool sent back to the LLM
    status: str = "success"  # "success" or "error"
    duration_ms: int = 0
    touched: list[str] = field(default_factory=list)  # entity names the call used
    found: bool = False  # False if it ran fine but found nothing
    useful: bool = False  # True if it led to the answer (new names the answer used)
    used_facts: list[str] = field(default_factory=list)  # ids of the facts it returned or relied on


@dataclass
class StepRecord:
    """One round of the tool loop: the tools the LLM asked for together."""

    step_number: int  # 1, 2, ...
    calls: list[ToolCallRecord] = field(default_factory=list)


@dataclass
class Trace:
    """A saved trace, as read back."""

    id: str
    session_id: str
    task: str  # the user's question
    outcome: str  # the reply, or the error
    success: bool
    step_count: int
    completed_at: datetime | None = None  # when the trace was saved
    score: float | None = None  # similarity, when found by similar_traces()
    feedback: str | None = None  # the user's verdict: "up" (right), "down" (wrong) or None
    asked_at: datetime | None = None  # when the question was asked (its message's time)


@dataclass
class ToolStats:
    """Running counts for one of a user's tools."""

    name: str
    total_calls: int
    successful_calls: int  # ran without an error (including the empty ones)
    failed_calls: int  # returned an error
    empty_calls: int  # ran fine but found nothing
    avg_duration_ms: float
    last_used_at: datetime | None = None

    @property
    def success_rate(self) -> float:
        """Return the share of calls that ran without an error, 0 to 1."""
        return self.successful_calls / self.total_calls if self.total_calls else 0.0

    @property
    def found_rate(self) -> float:
        """Return the share of calls that found something, 0 to 1."""
        return (self.successful_calls - self.empty_calls) / self.total_calls if self.total_calls else 0.0


@dataclass
class PastTask:
    """An earlier question like a new one, with the tool calls that found its answer."""

    trace: Trace  # the earlier question, its answer and its similarity score
    useful_calls: list[ToolCallRecord]  # in the order they were made; never empty



@dataclass
class AnswerFeedback:
    """One answer's trace and the user's verdict on it (see set_feedback)."""

    trace_id: str
    feedback: str | None = None  # "up" (right), "down" (wrong) or None (no verdict)

@dataclass
class AnswerStatus:
    """What is known about an answer the agent gave: the user's verdict, and whether it is still current.

    Attributes:
        feedback: "up" (the user said it was right), "down" (wrong) or None.
        ended_facts: Facts the answer relied on (its tool calls used them)
            that have since changed or been corrected. Empty if none.
    """

    feedback: str | None = None
    ended_facts: list[Relation] = field(default_factory=list)


def _to_trace(row: dict[str, Any]) -> Trace:
    return Trace(
        id=row["id"], session_id=row["session_id"], task=row["task"], outcome=row["outcome"],
        success=row["success"], step_count=row["step_count"],
        completed_at=row.get("completed_at"), score=row.get("score"), feedback=row.get("feedback"),
        asked_at=row.get("asked_at"),
    )


class ReasoningMemory:
    def __init__(self, db: Database, embedder: Embedder) -> None:
        self._db = db
        self._embedder = embedder

    # --- write ----------------------------------------------------------------

    def record_trace(
        self,
        user_id: str,
        session_id: str,
        task: str,
        outcome: str,
        success: bool,
        steps: list[StepRecord],
        started_at: datetime,
        message_id: str | None = None,
    ) -> str:
        """Save how one question was answered, in a single write.

        Creates the trace, links it to the user and the question message,
        then each step with its tool calls, and links each step to the
        entities it touched and the facts it used (only this user's). Each
        tool call also updates its Tool node's counts (calls, successes,
        failures, total time).

        Args:
            user_id: Whose turn, e.g. "default".
            session_id: Which conversation.
            task: The user's question, e.g. "Which hotel did my sister recommend?".
            outcome: The reply, or the error message if the turn failed.
            success: True if the turn finished without an error.
            steps: The rounds of the tool loop, in order; empty if no tools were used.
            started_at: When the turn began (timezone-aware).
            message_id: The saved question message, to link INITIATED_BY; None to skip.

        Returns:
            The new trace's id.
        """
        rows = self._db.run(
            cypher.RECORD_TRACE,
            user_id=user_id, session_id=session_id, task=task, outcome=outcome, success=success,
            task_embedding=embed_query(self._embedder, task), started_at=started_at, message_id=message_id,
            steps=[
                {
                    "step_number": step.step_number,
                    "action": "called " + ", ".join(c.name for c in step.calls),
                    "touched": sorted({name for c in step.calls for name in c.touched}),
                    "used_facts": sorted({fact_id for c in step.calls for fact_id in c.used_facts}),
                    "calls": [
                        {
                            "name": c.name,
                            "arguments": json.dumps(c.arguments),
                            "result": c.result[:MAX_RESULT_CHARS],
                            "status": c.status,
                            "found": c.found,
                            "useful": c.useful,
                            "duration_ms": c.duration_ms,
                        }
                        for c in step.calls
                    ],
                }
                for step in steps
            ],
        )
        return rows[0]["id"]

    def delete_session_traces(self, user_id: str, session_id: str) -> None:
        """Delete the traces of one conversation, with their steps and tool calls.

        Called when a conversation is deleted. Tool counts are kept: they are
        totals, not a record of what was said.

        Args:
            user_id: Whose traces, e.g. "default".
            session_id: Which conversation.
        """
        self._db.run(cypher.DELETE_SESSION_TRACES, user_id=user_id, session_id=session_id)

    # --- read -----------------------------------------------------------------

    def recent_traces(self, user_id: str, limit: int = 10) -> list[Trace]:
        """Return a user's most recent traces, newest first.

        Args:
            user_id: Whose traces, e.g. "default".
            limit: How many, e.g. 10.

        Returns:
            The traces, without their steps (see trace_steps()). Empty if none.
        """
        return [_to_trace(r) for r in self._db.run(cypher.RECENT_TRACES, user_id=user_id, limit=limit)]

    def trace_steps(self, user_id: str, trace_id: str) -> list[dict[str, Any]]:
        """Return the steps of one trace: "why did the agent say that?".

        Args:
            user_id: Whose trace, e.g. "default". Another user's trace id returns nothing.
            trace_id: The trace, e.g. from recent_traces().

        Returns:
            One dict per step, in order: step_number, calls (tool_name,
            arguments as JSON text, result, status, duration_ms) and touched
            (entity names). Empty for a trace with no tool use.
        """
        return self._db.run(cypher.TRACE_STEPS, user_id=user_id, trace_id=trace_id)

    def similar_traces(
        self, user_id: str, task: str, limit: int = 3, min_score: float = 0.8, success_only: bool = True
    ) -> list[Trace]:
        """Find a user's past traces whose question means something similar.

        "Have I solved something like this before?" Not used in the prompt
        yet: recorded now, used later. Only this user's traces are ranked,
        so other users' traces never crowd a match out.

        Args:
            user_id: Whose traces, e.g. "default".
            task: The new question, e.g. "Where should my sister and I stay?".
            limit: The most traces to return, e.g. 3.
            min_score: The similarity floor, 0 to 1 ((1 + cosine) / 2).
            success_only: Only traces whose turn succeeded.

        Returns:
            The traces, most similar first, each with its score. Empty if none clear min_score.
        """
        rows = self._db.run(
            cypher.SIMILAR_TRACES,
            candidates=limit * 10, task_embedding=embed_query(self._embedder, task),
            user_id=user_id, min_score=min_score, success_only=success_only, limit=limit,
        )
        return [_to_trace(r) for r in rows]

    def answer_status(self, user_id: str, message_ids: list[str]) -> dict[str, AnswerStatus]:
        """Return what is known about the answers among some messages (e.g. search hits).

        An answer is an assistant message right after a question the agent
        answered (with a recorded trace). For each: the user's verdict, and the
        facts it relied on that have since ended, so whoever shows the
        message can leave out a disliked answer or mark an out-of-date one.
        Only this user's answers are looked at. The answer is taken to be the
        message right after the question.

        Args:
            user_id: Whose messages, e.g. "alice".
            message_ids: e.g. the ids of the messages a search returned.

        Returns:
            The status of each message that is an answer, keyed by its id.
            Messages that are not answers are not in the dict.
        """
        found: dict[str, AnswerStatus] = {}
        if not message_ids:
            return found
        for row in self._db.run(cypher.ANSWER_VERDICTS, user_id=user_id, message_ids=message_ids):
            found[row["message_id"]] = AnswerStatus(feedback=row["feedback"])
        for row in self._db.run(cypher.ANSWER_ENDED_FACTS, user_id=user_id, message_ids=message_ids):
            found.setdefault(row["message_id"], AnswerStatus()).ended_facts.append(_to_relation(row))
        return found

    def past_tasks(
        self,
        user_id: str,
        task: str,
        exclude_session_id: str | None = None,
        limit: int = 2,
        min_score: float = 0.8,
    ) -> list[PastTask]:
        """Find earlier questions like this one, each with the calls that found its answer.

        Like similar_traces(), but for the prompt: only turns that succeeded,
        and of each only the tool calls marked `useful` (they led to the
        answer), so the agent sees the path that worked and not the dead
        ends or calls that only found something irrelevant. Turns with no
        useful call are left out, as are calls recorded before calls had a
        `useful` flag, and turns whose answer is out of date (a fact they
        used was changed or corrected afterwards), and turns the user marked
        wrong (set_feedback "down"). Among similar ones, turns the user
        marked right ("up") come first. Only this user's usable traces are
        ranked, so other users' never crowd a match out.

        Args:
            user_id: Whose traces, e.g. "default".
            task: The new question, e.g. "What hotel did Anna suggest?".
            exclude_session_id: Leave out this conversation's traces, e.g. the
                one being answered (its messages are in the prompt already).
            limit: The most past tasks to return, e.g. 2.
            min_score: The similarity floor, 0 to 1 ((1 + cosine) / 2).

        Returns:
            The past tasks: those the user confirmed first, then the most
            similar. Empty if none clears min_score.
        """
        rows = self._db.run(
            cypher.PAST_TASKS,
            candidates=limit * 10, task_embedding=embed_query(self._embedder, task),
            user_id=user_id, min_score=min_score, exclude_session_id=exclude_session_id, limit=limit,
        )
        return [
            PastTask(
                trace=_to_trace(r),
                useful_calls=[
                    ToolCallRecord(name=c["tool_name"], arguments=json.loads(c["arguments"] or "{}"),
                                   result=c["result"], found=True, useful=True)
                    for c in r["useful_calls"]
                ],
            )
            for r in rows
        ]

    def set_feedback(self, user_id: str, trace_id: str, feedback: str | None) -> bool:
        """Record the user's verdict on one answer: right, wrong, or no verdict.

        An answer marked wrong is never shown again as a past task; one marked
        right is preferred among similar past tasks. Memory itself (facts,
        preferences) is not changed: "wrong" doesn't say which fact was wrong.

        Args:
            user_id: Whose answer, e.g. "default". Only their own can be marked.
            trace_id: The answer's trace, e.g. Turn.trace_id or AnswerFeedback.trace_id.
            feedback: "up" (right), "down" (wrong), or None to clear it.

        Returns:
            True if the trace was found and marked, False if not (another
            user's, or deleted).

        Raises:
            ValueError: If `feedback` is not "up", "down" or None.
        """
        if feedback not in ("up", "down", None):
            raise ValueError(f'feedback must be "up", "down" or None, not {feedback!r}')
        rows = self._db.run(cypher.SET_FEEDBACK, user_id=user_id, trace_id=trace_id, feedback=feedback)
        return bool(rows) and rows[0]["marked"] > 0

    def session_feedback(self, user_id: str, session_id: str) -> dict[str, AnswerFeedback]:
        """Return each answered question's trace and verdict in one conversation.

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation.

        Returns:
            AnswerFeedback (trace id and verdict) keyed by the id of the
            question message it answered. Empty if nothing was recorded.
        """
        rows = self._db.run(cypher.SESSION_FEEDBACK, user_id=user_id, session_id=session_id)
        return {r["message_id"]: AnswerFeedback(r["trace_id"], r["feedback"]) for r in rows}

    def facts_used(self, user_id: str, trace_id: str) -> list[tuple[str, bool]]:
        """Return the stored facts one answer's tool calls relied on.

        Shown after the user marks an answer wrong, so they can correct the
        fact that misled it. Facts the answer took from the prompt's context
        (not from a tool) are not recorded, so they are not listed.

        Args:
            user_id: Whose answer, e.g. "default".
            trace_id: The answer's trace.

        Returns:
            (fact, still current) pairs, e.g. ("Tokyo LOCATED_IN USA", False),
            in alphabetical order. Empty if its tools used no stored fact.
        """
        rows = self._db.run(cypher.FACTS_USED, user_id=user_id, trace_id=trace_id)
        return [(r["fact"], r["current"]) for r in rows]

    def feedback_counts(self, user_id: str) -> tuple[int, int]:
        """Return how many of a user's answers they marked right and wrong.

        Args:
            user_id: Whose answers, e.g. "default".

        Returns:
            (right, wrong), e.g. (12, 1). (0, 0) if none were marked.
        """
        row = self._db.run(cypher.FEEDBACK_COUNTS, user_id=user_id)[0]
        return row["up"], row["down"]

    def session_steps(self, user_id: str, session_id: str) -> dict[str, list[StepRecord]]:
        """Return how each question in one conversation was answered, read from the graph.

        Lets an app show "how this was answered" under every reply, even
        after a reload, because it comes from the graph and not from the page.

        Args:
            user_id: Whose conversation, e.g. "default".
            session_id: Which conversation.

        Returns:
            The rounds of tool calls (StepRecords, in order), keyed by the id
            of the question message they answered. Questions answered without
            tools are not in the dict. Empty if there are none.
        """
        steps: dict[str, list[StepRecord]] = {}
        for r in self._db.run(cypher.SESSION_STEPS, user_id=user_id, session_id=session_id):
            steps.setdefault(r["message_id"], []).append(StepRecord(r["step_number"], [
                ToolCallRecord(
                    name=c["tool_name"], arguments=json.loads(c["arguments"] or "{}"), result=c["result"],
                    status=c["status"], duration_ms=c["duration_ms"] or 0,
                    found=bool(c["found"]), useful=bool(c["useful"]),
                )
                for c in r["calls"]
            ]))
        return steps

    def tool_stats(self, user_id: str) -> list[ToolStats]:
        """Return how a user's tools have been used: calls, success rate, average time.

        Args:
            user_id: Whose tools, e.g. "default".

        Returns:
            One ToolStats per tool used at least once, most used first.
        """
        rows = self._db.run(cypher.TOOL_STATS, user_id=user_id)
        return [
            ToolStats(
                name=r["name"], total_calls=r["total_calls"], successful_calls=r["successful_calls"],
                failed_calls=r["failed_calls"], empty_calls=r["empty_calls"],
                avg_duration_ms=r["total_duration_ms"] / r["total_calls"] if r["total_calls"] else 0.0,
                last_used_at=r["last_used_at"],
            )
            for r in rows
        ]

    def most_touched(self, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """Return the entities a user's answers relied on most.

        Counts how many reasoning steps TOUCHED each entity.

        Args:
            user_id: Whose answers, e.g. "default".
            limit: How many entities, e.g. 10.

        Returns:
            Dicts with name, type and times, most touched first. Empty if none.
        """
        return self._db.run(cypher.MOST_TOUCHED, user_id=user_id, limit=limit)


# How much of an old answer and of each tool result the prompt shows.
PAST_ANSWER_CHARS = 200
PAST_RESULT_CHARS = 120

PAST_TASKS_NOTE = (
    "Earlier questions like this one, from other conversations, with the tool calls that "
    "found their answers. Use them as hints on where to look. The facts may have changed "
    "since, so look again rather than repeating an old answer."
)


def format_call(call: ToolCallRecord) -> str:
    """Write a tool call as it would look in code, e.g. 'find_entities(query="hotel")'."""
    arguments = ", ".join(f"{k}={json.dumps(v)}" for k, v in call.arguments.items())
    return f"{call.name}({arguments})"


def past_tasks_block(past: list[PastTask]) -> str:
    """Return the <similar_past_tasks> section of the prompt, or "" if there are none.

    Each past task shows the question, when it was asked, how similar it is,
    the useful tool calls with the start of their result, and the start of
    the answer. Long results and answers are cut to keep the prompt short.

    Args:
        past: From ReasoningMemory.past_tasks(), most similar first.

    Returns:
        The tagged section as text. Empty if `past` is empty.
    """
    if not past:
        return ""
    lines = []
    for p in past:
        t = p.trace
        asked = t.asked_at or t.completed_at
        when = f"{asked:%Y-%m-%d}, " if asked else ""
        confirmed = ", the user confirmed this answer" if t.feedback == "up" else ""
        lines.append(f'- "{t.task.strip()}" ({when}similarity {t.score:.2f}{confirmed})')
        for c in p.useful_calls:
            lines.append(f"  found by: {format_call(c)} -> {_shorten(c.result, PAST_RESULT_CHARS)}")
        lines.append(f"  answered: {_shorten(t.outcome, PAST_ANSWER_CHARS)}")
    return "\n".join(["<similar_past_tasks>", PAST_TASKS_NOTE, *lines, "</similar_past_tasks>"])


def _shorten(text: str, limit: int) -> str:
    """Put text on one line and cut it to `limit` characters, marking a cut with "..."."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."
