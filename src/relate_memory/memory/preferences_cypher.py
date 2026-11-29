"""Cypher for preferences: what the user likes, dislikes, needs, avoids.

    (:User {id})-[:HAS_PREFERENCE]->(:Preference {category, preference, valid_from, valid_until})
    (:Preference)-[:SUPERSEDED_BY]->(:Preference)     old -> the one that replaced it

This is temporal memory: a preference is never deleted when it changes.
It is closed (valid_until) and linked to its replacement, so we can answer
both "what is true now?" and "what was true back then?".
"""

PREFERENCE_COLUMNS = """
p.id AS id, p.category AS category, p.preference AS preference,
p.context AS context, p.confidence AS confidence,
p.valid_from AS valid_from, p.valid_until AS valid_until
"""

# Is this (almost) the same as a preference the user already has?
#
# No vector index here: we only ever compare against ONE user's preferences,
# so the graph narrows it down first (User -> HAS_PREFERENCE -> same category)
# and vector.similarity.cosine() scores those few exactly. This avoids the
# "index searches everyone, then filters" problem messages had before their
# search matched the user's own messages first.
FIND_DUPLICATE = f"""
MATCH (:User {{id: $user_id}})-[:HAS_PREFERENCE]->(p:Preference {{category: $category}})
WHERE p.valid_until IS NULL
WITH p, vector.similarity.cosine(p.embedding, $embedding) AS score
WHERE score >= $min_score
RETURN {PREFERENCE_COLUMNS}, score
ORDER BY score DESC
LIMIT 1
"""

# The active preference with this exact text (case-insensitive), if any.
# Used when the extractor says "this replaces <old text>".
FIND_ACTIVE_BY_TEXT = f"""
MATCH (:User {{id: $user_id}})-[:HAS_PREFERENCE]->(p:Preference)
WHERE p.valid_until IS NULL
  AND toLower(trim(p.preference)) = toLower(trim($text))
RETURN {PREFERENCE_COLUMNS}
LIMIT 1
"""

# Create a preference, and if $replaces_id is given, close the old one.
#
# MERGE on User: the first preference creates the user node.
# OPTIONAL MATCH with $replaces_id = null finds nothing, so FOREACH + CASE
# (our "if") only supersedes when there is an old preference.
# old.valid_until = p.valid_from: the old one ends exactly when the new one starts.
# valid_from is when the stating message was written (imported history keeps
# its own dates, as facts do), or now when there is no message.
ADD_PREFERENCE = f"""
MERGE (u:User {{id: $user_id}})
  ON CREATE SET u.created_at = datetime()
WITH u
OPTIONAL MATCH (u)-[:HAS_CONVERSATION]->(:Conversation)-[:HAS_MESSAGE]->(msg:Message {{id: $message_id}})
CREATE (p:Preference {{
    id:                randomUUID(),
    category:          $category,
    preference:        $preference,
    context:           $context,
    confidence:        $confidence,
    embedding:         $embedding,
    source_message_id: $message_id,
    evidence:          $evidence,
    valid_from:        coalesce(msg.created_at, datetime())
}})
CREATE (u)-[:HAS_PREFERENCE]->(p)

WITH p
OPTIONAL MATCH (old:Preference {{id: $replaces_id}})
FOREACH (_ IN CASE WHEN old IS NULL THEN [] ELSE [1] END |
    CREATE (old)-[:SUPERSEDED_BY]->(p)
    SET old.valid_until = p.valid_from)
RETURN {PREFERENCE_COLUMNS}
"""

# What is true NOW: preferences that have not been closed.
GET_ACTIVE = f"""
MATCH (:User {{id: $user_id}})-[:HAS_PREFERENCE]->(p:Preference)
WHERE p.valid_until IS NULL
RETURN {PREFERENCE_COLUMNS}
ORDER BY p.category, p.valid_from
"""

# Time travel: what was true at $as_of? Its validity range must contain that moment:
#   valid_from <= as_of < valid_until   (valid_until null = still open)
GET_AS_OF = f"""
MATCH (:User {{id: $user_id}})-[:HAS_PREFERENCE]->(p:Preference)
WHERE p.valid_from <= $as_of
  AND (p.valid_until IS NULL OR p.valid_until > $as_of)
RETURN {PREFERENCE_COLUMNS}
ORDER BY p.category, p.valid_from
"""

# Everything, old and new, with what replaced each old one.
GET_HISTORY = f"""
MATCH (:User {{id: $user_id}})-[:HAS_PREFERENCE]->(p:Preference)
OPTIONAL MATCH (p)-[:SUPERSEDED_BY]->(newer:Preference)
RETURN {PREFERENCE_COLUMNS}, newer.preference AS replaced_by
ORDER BY p.valid_from
"""
