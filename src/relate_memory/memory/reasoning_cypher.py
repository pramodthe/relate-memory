"""Cypher for reasoning memory: how the agent answered.

    (:User)-[:HAS_TRACE]->(:ReasoningTrace {task, outcome, success})   one answered question
    (:ReasoningTrace)-[:INITIATED_BY]->(:Message)                      the question it answered
    (:ReasoningTrace)-[:HAS_STEP]->(:ReasoningStep {step_number})      one round of the tool loop
    (:ReasoningStep)-[:USES_TOOL]->(:ToolCall {arguments, result, found, useful})   one tool call
    (:ToolCall)-[:INSTANCE_OF]->(:Tool {name, total_calls, ...})       the tool, with running counts
    (:ReasoningStep)-[:TOUCHED]->(:Entity)                             memory the step used
    (:ReasoningStep)-[:USED_FACT]->(:Fact)                             the exact facts it relied on

Tool nodes are per user (unique by user_id + name), like entities: a shared
Tool would be a path between two users' islands.
"""

from relate_memory.graph.schema import TRACE_VECTOR_INDEX

from .entities_cypher import FACT_COLUMNS, FACT_ENDS, REPLACED_BY

# Save one whole trace in a single query: the trace, then for each step its
# tool calls and the entities it touched.
#
# CALL (vars) { ... } runs a block once per row, like a function call. A block
# without RETURN doesn't change the rows, so a trace with zero steps (a plain
# answer, no tools) is still saved.
RECORD_TRACE = """
MATCH (u:User {id: $user_id})
CREATE (t:ReasoningTrace {
    id:             randomUUID(),
    session_id:     $session_id,
    task:           $task,
    task_embedding: $task_embedding,
    outcome:        $outcome,
    success:        $success,
    step_count:     size($steps),
    started_at:     $started_at,
    completed_at:   datetime()
})
CREATE (u)-[:HAS_TRACE]->(t)

// The question this trace answered (if it was saved), only from this user's
// own conversations.
WITH t, u
OPTIONAL MATCH (u)-[:HAS_CONVERSATION]->(:Conversation)-[:HAS_MESSAGE]->(m:Message {id: $message_id})
FOREACH (_ IN CASE WHEN m IS NULL THEN [] ELSE [1] END | CREATE (t)-[:INITIATED_BY]->(m))

WITH t
CALL (t) {
  UNWIND $steps AS step
  CREATE (s:ReasoningStep {id: randomUUID(), step_number: step.step_number, action: step.action})
  CREATE (t)-[:HAS_STEP]->(s)

  // Each tool call of this step, linked to its (per-user) Tool node,
  // whose running counts are updated here.
  WITH s, step
  CALL (s, step) {
    UNWIND step.calls AS c
    CREATE (call:ToolCall {
        id: randomUUID(), tool_name: c.name, arguments: c.arguments, result: c.result,
        status: c.status, found: c.found, useful: c.useful, duration_ms: c.duration_ms
    })
    CREATE (s)-[:USES_TOOL]->(call)
    MERGE (tool:Tool {user_id: $user_id, name: c.name})
      ON CREATE SET tool.total_calls = 0, tool.successful_calls = 0, tool.failed_calls = 0,
                    tool.empty_calls = 0, tool.total_duration_ms = 0
    // empty_calls: ran fine but found nothing (coalesce: Tool nodes made
    // before this counter existed don't have it yet).
    SET tool.total_calls = tool.total_calls + 1,
        tool.successful_calls = tool.successful_calls + CASE WHEN c.status = 'success' THEN 1 ELSE 0 END,
        tool.failed_calls = tool.failed_calls + CASE WHEN c.status = 'success' THEN 0 ELSE 1 END,
        tool.empty_calls = coalesce(tool.empty_calls, 0)
                           + CASE WHEN c.status = 'success' AND NOT c.found THEN 1 ELSE 0 END,
        tool.total_duration_ms = tool.total_duration_ms + c.duration_ms,
        tool.last_used_at = datetime()
    CREATE (call)-[:INSTANCE_OF]->(tool)
  }

  // The facts this step relied on (by id, only this user's), so an answer
  // can be recognized as out of date once one of them ends.
  CALL (s, step) {
    UNWIND step.used_facts AS fact_id
    MATCH (f:Fact {id: fact_id, user_id: $user_id})
    MERGE (s)-[:USED_FACT]->(f)
  }

  // The entities this step used, found like every lookup by name:
  // this user's entity, following MERGED_INTO to the one that is kept.
  CALL (s, step) {
    UNWIND step.touched AS name
    MATCH (named:Entity {user_id: $user_id, key: toLower(trim(name))})
    OPTIONAL MATCH (named)-[:MERGED_INTO]->(kept:Entity)
    WITH s, coalesce(kept, named) AS e
    MERGE (s)-[:TOUCHED]->(e)
  }
  // A block that ends with another CALL must end with FINISH: Relate (1.3.0)
  // otherwise returns the inner rows, so no steps -> no row -> no id.
  FINISH
}
RETURN t.id AS id
"""

# asked_at: when the question was asked (its message's time), else when the
# trace was saved; they differ for imported or replayed conversations.
TRACE_COLUMNS = """
t.id AS id, t.session_id AS session_id, t.task AS task, t.outcome AS outcome,
t.success AS success, t.step_count AS step_count, t.completed_at AS completed_at,
t.feedback AS feedback,
coalesce(head([(t)-[:INITIATED_BY]->(q:Message) | q.created_at]), t.completed_at) AS asked_at
"""

# A user's traces, newest first.
RECENT_TRACES = f"""
MATCH (:User {{id: $user_id}})-[:HAS_TRACE]->(t:ReasoningTrace)
RETURN {TRACE_COLUMNS}
ORDER BY t.completed_at DESC
LIMIT $limit
"""

# The steps of one trace, each with its tool calls and touched entities.
TRACE_STEPS = """
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(t:ReasoningTrace {id: $trace_id})-[:HAS_STEP]->(s:ReasoningStep)
OPTIONAL MATCH (s)-[:USES_TOOL]->(call:ToolCall)
WITH s, collect(call {.tool_name, .arguments, .result, .status, .duration_ms}) AS calls
OPTIONAL MATCH (s)-[:TOUCHED]->(e:Entity)
RETURN s.step_number AS step_number, calls, collect(DISTINCT e.name) AS touched
ORDER BY step_number
"""

# Past traces whose question means something similar. The vector index holds
# every user's traces, so this user's own are matched first and SEARCH ranks
# only those (another user's traces can't take the $candidates).
SIMILAR_TRACES = f"""
MATCH (:User {{id: $user_id}})-[:HAS_TRACE]->(t:ReasoningTrace)
WHERE $success_only = false OR (t.success = true AND coalesce(t.feedback, '') <> 'down')
SEARCH t IN (VECTOR INDEX {TRACE_VECTOR_INDEX} FOR $task_embedding LIMIT $candidates) SCORE AS score
WITH t, score WHERE score >= $min_score
RETURN {TRACE_COLUMNS}, score
ORDER BY score DESC
LIMIT $limit
"""

# Past traces like SIMILAR_TRACES, each with only the tool calls that led to
# the answer (`useful`), for the prompt. Left out: traces from the
# conversation being answered (already in the prompt as messages), and traces
# where no call was useful (statements the agent checked in vain, answers
# without tools), which would teach useless steps. Also left out: traces whose
# answer is out of date, because a fact they used ended after they were made
# (the user changed or corrected it), so an old answer like "you live in the
# USA" doesn't come back. All these filters come before SEARCH, so the
# $candidates are only traces that could be used; the score floor comes after.
PAST_TASKS = f"""
MATCH (:User {{id: $user_id}})-[:HAS_TRACE]->(t:ReasoningTrace)
WHERE t.success = true
  AND coalesce(t.feedback, '') <> 'down'  // the user said this answer was wrong
  AND ($exclude_session_id IS NULL OR t.session_id <> $exclude_session_id)
  AND NOT EXISTS {{
    MATCH (t)-[:HAS_STEP]->(:ReasoningStep)-[:USED_FACT]->(used:Fact)
    // Compared with when the question was asked (message time, like
    // valid_until), not when the trace was saved: imported or replayed
    // conversations have message times far from the real clock.
    WHERE used.valid_until > coalesce(head([(t)-[:INITIATED_BY]->(q:Message) | q.created_at]), t.completed_at)
  }}
SEARCH t IN (VECTOR INDEX {TRACE_VECTOR_INDEX} FOR $task_embedding LIMIT $candidates) SCORE AS score
WITH t, score WHERE score >= $min_score
CALL (t) {{
  MATCH (t)-[:HAS_STEP]->(s:ReasoningStep)-[:USES_TOOL]->(call:ToolCall)
  WHERE call.useful = true
  WITH s, call ORDER BY s.step_number
  RETURN collect(call {{.tool_name, .arguments, .result}}) AS useful_calls
}}
WITH t, score, useful_calls
WHERE size(useful_calls) > 0
RETURN {TRACE_COLUMNS}, score, useful_calls
// Answers the user confirmed come first, then the most similar.
ORDER BY coalesce(feedback = 'up', false) DESC, score DESC
LIMIT $limit
"""

# The tool calls of every answered question in one conversation, round by
# round, keyed by the question message (so the app can show them under each
# reply, read from the graph). Questions answered without tools have no rows.
SESSION_STEPS = """
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(t:ReasoningTrace {session_id: $session_id})-[:INITIATED_BY]->(m:Message)
MATCH (t)-[:HAS_STEP]->(s:ReasoningStep)-[:USES_TOOL]->(call:ToolCall)
RETURN m.id AS message_id, s.step_number AS step_number,
       collect(call {.tool_name, .arguments, .result, .status, .found, .useful, .duration_ms}) AS calls
ORDER BY message_id, step_number
"""

# The user's verdict on one answer: 'up' (right), 'down' (wrong) or null
# (cleared). Only this user's own trace can be marked.
SET_FEEDBACK = """
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(t:ReasoningTrace {id: $trace_id})
SET t.feedback = $feedback,
    t.feedback_at = CASE WHEN $feedback IS NULL THEN null ELSE datetime() END
RETURN count(t) AS marked
"""

# For each answered question of one conversation: its trace and verdict.
SESSION_FEEDBACK = """
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(t:ReasoningTrace {session_id: $session_id})-[:INITIATED_BY]->(m:Message)
RETURN m.id AS message_id, t.id AS trace_id, t.feedback AS feedback
"""

# The facts one answer's tool calls relied on, as "source TYPE target", with
# whether each is still current.
FACTS_USED = """
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(t:ReasoningTrace {id: $trace_id})
      -[:HAS_STEP]->(:ReasoningStep)-[:USED_FACT]->(f:Fact)
MATCH (s:Entity)-[:SUBJECT_OF]->(f)
OPTIONAL MATCH (f)-[:OBJECT]->(o:Entity)
RETURN DISTINCT s.name + ' ' + f.type + ' ' + coalesce(o.name, f.value_text) AS fact,
       f.valid_until IS NULL AND (f.valid_from IS NULL OR f.valid_from <= datetime()) AS current
ORDER BY fact
"""

# How many of a user's answers they marked right and wrong.
FEEDBACK_COUNTS = """
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(t:ReasoningTrace)
RETURN count(CASE WHEN t.feedback = 'up' THEN 1 END) AS up,
       count(CASE WHEN t.feedback = 'down' THEN 1 END) AS down
"""

# A user's tools with their running counts, most used first.
TOOL_STATS = """
MATCH (tool:Tool {user_id: $user_id})
RETURN tool.name AS name, tool.total_calls AS total_calls,
       tool.successful_calls AS successful_calls, tool.failed_calls AS failed_calls,
       coalesce(tool.empty_calls, 0) AS empty_calls,
       tool.total_duration_ms AS total_duration_ms, tool.last_used_at AS last_used_at
ORDER BY total_calls DESC
"""

# The entities a user's answers relied on most (most TOUCHED by reasoning steps).
MOST_TOUCHED = """
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(:ReasoningTrace)-[:HAS_STEP]->(:ReasoningStep)-[:TOUCHED]->(e:Entity)
RETURN e.name AS name, e.type AS type, count(*) AS times
ORDER BY times DESC
LIMIT $limit
"""

# Forget the traces of one conversation (when the conversation is deleted).
DELETE_SESSION_TRACES = """
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(t:ReasoningTrace {session_id: $session_id})
OPTIONAL MATCH (t)-[:HAS_STEP]->(s:ReasoningStep)
OPTIONAL MATCH (s)-[:USES_TOOL]->(call:ToolCall)
DETACH DELETE t, s, call
"""

# The answers among some messages: an assistant message right after a question
# the agent answered (a trace INITIATED_BY that question), only this user's.
# With the user's verdict on it (feedback: 'up', 'down' or null).
ANSWER_VERDICTS = """
UNWIND $message_ids AS id
MATCH (:User {id: $user_id})-[:HAS_TRACE]->(tr:ReasoningTrace)-[:INITIATED_BY]->(:Message)-[:NEXT_MESSAGE]->(a:Message {id: id})
WHERE a.role = 'assistant'
RETURN a.id AS message_id, tr.feedback AS feedback
"""

# The facts those answers relied on (their tool calls used) that have since
# ended: the answer may now be out of date.
ANSWER_ENDED_FACTS = f"""
UNWIND $message_ids AS id
MATCH (:User {{id: $user_id}})-[:HAS_TRACE]->(tr:ReasoningTrace)-[:INITIATED_BY]->(:Message)-[:NEXT_MESSAGE]->(a:Message {{id: id}})
WHERE a.role = 'assistant'
MATCH (tr)-[:HAS_STEP]->(:ReasoningStep)-[:USED_FACT]->(f:Fact)
WHERE f.valid_until IS NOT NULL
WITH DISTINCT a, f
{FACT_ENDS}{REPLACED_BY}
RETURN a.id AS message_id, {FACT_COLUMNS}, replaced_by
"""
