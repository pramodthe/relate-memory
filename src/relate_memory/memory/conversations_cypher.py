"""Cypher for short-term memory: conversations and their messages.

    (:User {id})-[:HAS_CONVERSATION]->(:Conversation {session_id})   who owns it
    (:Conversation)-[:FIRST_MESSAGE]->(:Message)                     quick access to the start
    (:Conversation)-[:HAS_MESSAGE]->(:Message)                       "this message belongs to me"
    (:Message)-[:NEXT_MESSAGE]->(:Message)                           the messages in order
    (:Message)-[:HAS_CHUNK]->(:Chunk {text, embedding})              sentence-size pieces, for search

Every read by session starts at the user: MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->...
So knowing a session_id is not enough to read someone else's conversation.
A few reads take message ids instead (neighbours of search hits, messages
without chunks); they are only given ids from the user's own messages.
"""

from relate_memory.graph.schema import CHUNK_VECTOR_INDEX, MESSAGE_VECTOR_INDEX

# Every read query returns these same columns, so one Python function
# (message_from_row in conversations.py) can turn any of them into a Message.
MESSAGE_COLUMNS = """
m.id AS id, m.role AS role, m.content AS content,
m.position AS position, m.created_at AS created_at
"""


# --- Write --------------------------------------------------------------------

ADD_MESSAGE = f"""
// (a) Find the conversation, or create it the first time we see this session.
MERGE (c:Conversation {{session_id: $session_id}})
  ON CREATE SET c.id = randomUUID(),
                c.created_at = datetime()

// (b) Ownership: a conversation belongs to one user. If it already belongs
//     to someone else, WHERE drops the row and nothing below runs, so the
//     query returns nothing (conversations.py turns that into an error).
WITH c
OPTIONAL MATCH (owner:User)-[:HAS_CONVERSATION]->(c)
WITH c, owner
WHERE owner IS NULL OR owner.id = $user_id
MERGE (u:User {{id: $user_id}})
  ON CREATE SET u.created_at = datetime()
MERGE (u)-[:HAS_CONVERSATION]->(c)
SET c.updated_at = datetime()

// (c) Find the current LAST message: the one with no NEXT_MESSAGE going out.
//     It is null when the conversation is empty.
WITH c
OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(last:Message)
WHERE NOT (last)-[:NEXT_MESSAGE]->()

// (d) Create the new message and attach it to the conversation. Its position
//     comes from a counter on the conversation, so a deleted last message's
//     number is never given again (a saved summary remembers numbers);
//     last.position + 1 is for conversations saved before the counter.
CREATE (m:Message {{
    id:         randomUUID(),
    role:       $role,
    content:    $content,
    embedding:  $embedding,
    created_at: coalesce($created_at, datetime()),
    position:   coalesce(c.next_position, last.position + 1, 0)
}})
CREATE (c)-[:HAS_MESSAGE]->(m)
SET c.next_position = m.position + 1

// (d2) Its chunks: sentence-size pieces with their own embeddings, which is
//      what search looks up ($chunks: [{{text, embedding, position}}]).
WITH c, last, m
CALL (m) {{
  UNWIND $chunks AS chunk
  CREATE (m)-[:HAS_CHUNK]->(:Chunk {{text: chunk.text, embedding: chunk.embedding, position: chunk.position}})
}}

// (e) Link it into the chain. FOREACH + CASE is how Cypher writes an "if":
//     empty conversation -> this message is the FIRST_MESSAGE
//     otherwise          -> the old last message points to it
FOREACH (_ IN CASE WHEN last IS NULL THEN [1] ELSE [] END |
    CREATE (c)-[:FIRST_MESSAGE]->(m))
FOREACH (_ IN CASE WHEN last IS NOT NULL THEN [1] ELSE [] END |
    CREATE (last)-[:NEXT_MESSAGE]->(m))

RETURN {MESSAGE_COLUMNS}
"""

# Delete one message and repair the chain around it.
#
#   before:  prev -> m -> next          after:  prev -> next
#
# If m was the first message, the conversation's FIRST_MESSAGE moves to next.
DELETE_MESSAGE = """
// (a) Find the message (only in this user's conversations), and its
//     neighbours on both sides (either may be null).
MATCH (u:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Conversation)-[:HAS_MESSAGE]->(m:Message {id: $message_id})
OPTIONAL MATCH (prev:Message)-[:NEXT_MESSAGE]->(m)
OPTIONAL MATCH (m)-[:NEXT_MESSAGE]->(next:Message)

// (b) Reconnect the chain around m.
FOREACH (_ IN CASE WHEN prev IS NOT NULL AND next IS NOT NULL THEN [1] ELSE [] END |
    CREATE (prev)-[:NEXT_MESSAGE]->(next))
FOREACH (_ IN CASE WHEN prev IS NULL AND next IS NOT NULL THEN [1] ELSE [] END |
    CREATE (c)-[:FIRST_MESSAGE]->(next))

// (c) Copies of its words: the trace of the question it asked (its task is
//     the question's text), and the quote of preferences learned from it
//     (the preference itself stays, like facts).
CALL (m) {
  MATCH (t:ReasoningTrace)-[:INITIATED_BY]->(m)
  OPTIONAL MATCH (t)-[:HAS_STEP]->(s:ReasoningStep)
  OPTIONAL MATCH (s)-[:USES_TOOL]->(call:ToolCall)
  DETACH DELETE t, s, call
}
CALL (u, m) { MATCH (u)-[:HAS_PREFERENCE]->(p:Preference {source_message_id: m.id}) SET p.evidence = null }

// (c2) Delete m's chunks, then m. DETACH also removes its old relationships, including
//     prev->m, m->next and (if it was first) FIRST_MESSAGE->m.
CALL (m) { MATCH (m)-[:HAS_CHUNK]->(chunk:Chunk) DETACH DELETE chunk }
DETACH DELETE m

// (d) The saved summary may quote the deleted message: drop it (the next
//     summary is made again from the messages that are left).
REMOVE c.summary, c.summary_until, c.summary_updated_at
RETURN count(*) AS deleted
"""

# DETACH DELETE removes the nodes AND all their relationships.
DELETE_CONVERSATION = """
MATCH (u:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Conversation {session_id: $session_id})
// Preferences learned here stay, without the quote of the user's words.
CALL (u, c) {
  MATCH (c)-[:HAS_MESSAGE]->(said:Message)
  MATCH (u)-[:HAS_PREFERENCE]->(p:Preference {source_message_id: said.id})
  SET p.evidence = null
}
OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(m:Message)
OPTIONAL MATCH (m)-[:HAS_CHUNK]->(chunk:Chunk)
DETACH DELETE c, m, chunk
"""


# --- Read ---------------------------------------------------------------------

# One user's conversations, most recently used first, each with its first
# message (to show as a title).
LIST_CONVERSATIONS = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Conversation)
WHERE NOT c:Source  // notes, documents, emails are listed by LIST_SOURCES
OPTIONAL MATCH (c)-[:FIRST_MESSAGE]->(first:Message)
RETURN c.session_id AS session_id, first.content AS first_message, c.updated_at AS updated_at
ORDER BY c.updated_at DESC
"""

# Walk the chain from the first message.
# [:NEXT_MESSAGE*0..] means "follow NEXT_MESSAGE zero or more times".
GET_CONVERSATION = f"""
MATCH (:User {{id: $user_id}})-[:HAS_CONVERSATION]->(:Conversation {{session_id: $session_id}})
      -[:FIRST_MESSAGE]->(first:Message)
MATCH path = (first)-[:NEXT_MESSAGE*0..]->(m:Message)
RETURN {MESSAGE_COLUMNS}
ORDER BY length(path)
"""

# The last N messages, oldest first. Reads only this session's messages and
# takes the N highest positions, so it stays cheap in a long conversation.
GET_LAST_MESSAGES = f"""
MATCH (:User {{id: $user_id}})-[:HAS_CONVERSATION]->(:Conversation {{session_id: $session_id}})
      -[:HAS_MESSAGE]->(m:Message)
WITH m ORDER BY m.position DESC LIMIT $n
RETURN {MESSAGE_COLUMNS}
ORDER BY m.position ASC
"""

# The last N messages before a position (the messages just before one message,
# even when later ones were already saved, as when importing a long chat).
GET_MESSAGES_BEFORE = f"""
MATCH (:User {{id: $user_id}})-[:HAS_CONVERSATION]->(:Conversation {{session_id: $session_id}})
      -[:HAS_MESSAGE]->(m:Message)
WHERE m.position < $position
WITH m ORDER BY m.position DESC LIMIT $n
RETURN {MESSAGE_COLUMNS}
ORDER BY m.position ASC
"""

# Messages from the last N minutes.
# datetime() is "now"; duration({minutes: 10}) is "10 minutes";
# subtracting them gives "10 minutes ago".
GET_MESSAGES_SINCE = f"""
MATCH (:User {{id: $user_id}})-[:HAS_CONVERSATION]->(:Conversation {{session_id: $session_id}})
      -[:HAS_MESSAGE]->(m:Message)
WHERE m.created_at >= datetime() - duration({{minutes: $minutes}})
RETURN {MESSAGE_COLUMNS}
ORDER BY m.position ASC
"""

# The conversation's saved summary, if any. Stored as properties on the
# Conversation node, not as a separate node: it is only read, never traversed.
#   summary        the text
#   summary_until  the position of the last message it covers
GET_SUMMARY = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Conversation {session_id: $session_id})
WHERE c.summary IS NOT NULL
RETURN c.summary AS text, c.summary_until AS covers_up_to, c.summary_updated_at AS updated_at
"""

SAVE_SUMMARY = """
MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Conversation {session_id: $session_id})
SET c.summary = $text,
    c.summary_until = $covers_up_to,
    c.summary_updated_at = datetime()
RETURN c.session_id AS session_id
"""

# Which of these messages directly follow each other? Used to tell real gaps
# ("...") from messages that are next to each other in the chain.
GET_LINKED_PAIRS = """
MATCH (a:Message)-[:NEXT_MESSAGE]->(b:Message)
WHERE a.id IN $ids AND b.id IN $ids
RETURN a.id AS before_id, b.id AS after_id
"""

# Search, step 1: candidate messages and BOTH of their scores.
#
# Candidates come from two vector indexes: whole messages, and chunks
# (sentence-size pieces, mapped to their message). The indexes hold every
# user's messages, so this user's own (one session, or all of theirs) are
# matched FIRST and SEARCH ranks only those: another user's closer messages
# can't push this user's out of the $candidates. For every candidate, both
# scores are then computed exactly, whichever index found it:
#   whole_score  the question vs the whole message
#   chunk_score  the question vs its closest chunk
# Both on the 0-1 similarity scale ((1 + cosine) / 2). Python combines them
# (ShortTermMemory.search, `mode`).
SEARCH_CANDIDATES = """
CALL () {
  MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Conversation)-[:HAS_MESSAGE]->(m:Message)
  WHERE ($session_id IS NULL OR c.session_id = $session_id)
    AND ($exclude_session_id IS NULL OR c.session_id <> $exclude_session_id)
  SEARCH m IN (VECTOR INDEX __MESSAGE_INDEX__ FOR $query_embedding LIMIT $candidates)
  RETURN m
  UNION
  MATCH (:User {id: $user_id})-[:HAS_CONVERSATION]->(c:Conversation)-[:HAS_MESSAGE]->(m:Message)
        -[:HAS_CHUNK]->(chunk:Chunk)
  WHERE ($session_id IS NULL OR c.session_id = $session_id)
    AND ($exclude_session_id IS NULL OR c.session_id <> $exclude_session_id)
  SEARCH chunk IN (VECTOR INDEX __CHUNK_INDEX__ FOR $query_embedding LIMIT $candidates)
  RETURN m
}
CALL (m) {
  OPTIONAL MATCH (m)-[:HAS_CHUNK]->(chunk:Chunk)
  RETURN max(vector.similarity.cosine(chunk.embedding, $query_embedding)) AS chunk_score
}
RETURN m.id AS id, vector.similarity.cosine(m.embedding, $query_embedding) AS whole_score, chunk_score
""".replace("__MESSAGE_INDEX__", MESSAGE_VECTOR_INDEX).replace("__CHUNK_INDEX__", CHUNK_VECTOR_INDEX)

# Search, step 2: the chosen messages, in order, each with the message before
# and after it (one hop each way along the chain), so a hit like "Yes, that
# one" arrives with its question. OPTIONAL: the first message has no
# "before", the last no "after".
GET_HITS_WITH_NEIGHBOURS = """
UNWIND range(0, size($ids) - 1) AS i
MATCH (c:Conversation)-[:HAS_MESSAGE]->(m:Message {id: $ids[i]})
OPTIONAL MATCH (before:Message)-[:NEXT_MESSAGE]->(m)
OPTIONAL MATCH (m)-[:NEXT_MESSAGE]->(after:Message)
RETURN m      { .id, .role, .content, .position, .created_at } AS hit,
       before { .id, .role, .content, .position, .created_at } AS before,
       after  { .id, .role, .content, .position, .created_at } AS after,
       c.session_id AS session_id
ORDER BY i
"""


# --- Chunks for messages saved before messages had them ----------------------

# A batch of messages that have no chunks yet.
GET_MESSAGES_WITHOUT_CHUNKS = """
MATCH (m:Message)
WHERE NOT (m)-[:HAS_CHUNK]->()
RETURN m.id AS id, m.content AS content
LIMIT $limit
"""

# Add chunks to existing messages. $items: [{id, chunks: [{text, embedding, position}]}].
ADD_CHUNKS = """
UNWIND $items AS item
MATCH (m:Message {id: item.id})
UNWIND item.chunks AS chunk
CREATE (m)-[:HAS_CHUNK]->(:Chunk {text: chunk.text, embedding: chunk.embedding, position: chunk.position})
"""
