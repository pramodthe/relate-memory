package io.github.pramodthe.relatememory.memory

import io.github.pramodthe.relatememory.generated.ResolutionCypher as Cypher
import io.github.pramodthe.relatememory.graph.Database
import io.github.pramodthe.relatememory.text.words

/**
 * Two entities that seem to be the same thing.
 *
 * @property action "merged" (now one node), "flagged" (SAME_AS pending, both kept)
 *     or "different" (the user said they are two things).
 * @property kept For "merged", the name that remains; otherwise one of the two.
 * @property other For "merged", the name now pointing -[:MERGED_INTO]-> kept.
 * @property shared The evidence: neighbours both entities had.
 */
data class EntityMatch(val action: String, val kept: String, val other: String, val shared: List<String>)

/**
 * Two entities memory thinks may be one thing, waiting for the user's answer.
 *
 * @property shared Why they were flagged: shared neighbours, or the relation both
 *     have with the user, e.g. ["SIBLING_OF user"].
 * @property aFacts Up to 3 current facts of the first, to tell them apart,
 *     e.g. ["Anna RECOMMENDED Hotel Granvia"]; [bFacts] the same for the second.
 */
data class DuplicatePair(
    val aId: String,
    val aName: String,
    val bId: String,
    val bName: String,
    val type: String,
    val shared: List<String>,
    val aFacts: List<String>,
    val bFacts: List<String>,
    val flaggedAt: java.time.OffsetDateTime? = null,
)

/**
 * When the user says two entities are the same, which one survives? A real
 * name over a role word ("Anna" over "sister": a role word has no capital),
 * else the more specific name.
 *
 * @return True to keep [a] (and merge [b] into it), false to keep [b].
 */
fun keepOnSame(a: String, b: String): Boolean {
    val (aRole, bRole) = (a == a.lowercase()) to (b == b.lowercase())
    return if (aRole != bRole) bRole else nameWords(a).size >= nameWords(b).size
}

// Leading words that don't change what a name refers to: "the Granvia" = "Granvia".
private val DETERMINERS = setOf("the", "a", "an")
private const val MERGE_MIN_SHARED = 2
private const val FLAG_MIN_SHARED = 1
/** Split a name into comparable words (any language): "The Hotel-Granvia!" -> ["hotel", "granvia"]. */
fun nameWords(name: String): List<String> {
    val words = words(name).toMutableList()
    while (words.size > 1 && words[0] in DETERMINERS) words.removeAt(0)
    return words
}

/**
 * Is one name inside the other, as whole words, in order and side by side?
 *
 * Granvia / Hotel Granvia -> true; Java / JavaScript -> false; Kyoto Station /
 * Station Kyoto -> false. Containment alone is not proof: [decide] also needs
 * shared neighbours.
 */
fun containsWords(a: String, b: String): Boolean {
    val (short, long) = listOf(nameWords(a), nameWords(b)).sortedBy { it.size }
    if (short.isEmpty()) return false
    return (0..long.size - short.size).any { long.subList(it, it + short.size) == short }
}

/**
 * Combine name evidence and graph evidence into one decision.
 *
 * @param shared How many neighbours the two have in common, e.g. 3.
 * @return "merge" if the names contain each other and they share at least 2
 *     neighbours, "flag" if they share 1, otherwise null (leave them separate).
 */
fun decide(a: String, b: String, shared: Int): String? = when {
    !containsWords(a, b) -> null
    shared >= MERGE_MIN_SHARED -> "merge"
    shared >= FLAG_MIN_SHARED -> "flag"
    else -> null
}

/** True to keep [a] when merging: the name with more words is more specific; a tie keeps a. */
fun keepFirst(a: String, b: String): Boolean = nameWords(a).size >= nameWords(b).size

@Suppress("UNCHECKED_CAST")
private fun Map<String, Any?>.strings(key: String): List<String> = (this[key] as List<Any?>?).orEmpty().map { it.toString() }

/** Turn one FIND_DUPLICATE_CANDIDATES row into a decision, or null to leave the pair alone. */
internal fun judge(candidate: Map<String, Any?>): EntityMatch? {
    val a = candidate["a_name"] as String
    val b = candidate["b_name"] as String
    val shared = candidate.strings("shared")
    return when (decide(a, b, shared.size)) {
        "merge" -> if (keepFirst(a, b)) EntityMatch("merged", a, b, shared) else EntityMatch("merged", b, a, shared)
        "flag" -> if (candidate["flagged"] == true) null else EntityMatch("flagged", a, b, shared)
        else -> null
    }
}

/**
 * Decide what to do with a role-word person ("sister") and its named matches.
 *
 * A role word is merged only into a named person who already has that word as
 * an alias ("my sister Anna" made "sister" Anna's alias). The same relation
 * alone is not enough: "my brother" and Anna are both SIBLING_OF the user, and
 * "mom" and "dad" both PARENT_OF; those pairs are only flagged.
 *
 * @param row From FIND_ROLE_WORD_MATCHES: role, relation, and named (each with
 *     id, name, flagged = already SAME_AS, aliased = has the role word as an alias).
 * @return One "merged" match when exactly one named person has the role word
 *     as an alias; otherwise one "flagged" match per named person, skipping
 *     pairs already flagged. Empty if there is nothing to do.
 */
@Suppress("UNCHECKED_CAST")
internal fun judgeRole(row: Map<String, Any?>): List<EntityMatch> {
    val evidence = listOf("${row["relation"]} user")
    val named = (row["named"] as List<Map<String, Any?>>?).orEmpty()
    val role = row["role"] as String
    val aliased = named.filter { it["aliased"] == true }
    if (aliased.size == 1) return listOf(EntityMatch("merged", aliased[0]["name"] as String, role, evidence))
    return named.filter { it["flagged"] != true }.map { EntityMatch("flagged", it["name"] as String, role, evidence) }
}

/**
 * Decide what to do with an "another name for" fact ("Bob ALIAS_OF Robert").
 *
 * @param row From FIND_ALIAS_FACTS: alias (e.g. "Bob"), name (e.g. "Robert"),
 *     by_user (the user said it) and flagged (already linked SAME_AS).
 * @return "merged" (Bob into Robert) when the user said it; "flagged" when
 *     only the assistant did; null when it is already flagged.
 */
internal fun judgeAlias(row: Map<String, Any?>): EntityMatch? {
    val match = { action: String -> EntityMatch(action, row["name"] as String, row["alias"] as String, listOf("ALIAS_OF")) }
    return when {
        row["by_user"] == true -> match("merged")
        row["flagged"] == true -> null
        else -> match("flagged")
    }
}

/** Finds duplicate entities in the graph, merges the clear ones, flags the maybes. */
class EntityResolver(private val db: Database) {
    /** Return the "maybe the same" pairs waiting for the user's answer, oldest first; empty if none. */
    @Suppress("UNCHECKED_CAST")
    fun pending(userId: String): List<DuplicatePair> = db.run(Cypher.PENDING_DUPLICATES, "user_id" to userId).map {
        DuplicatePair(
            it["a_id"] as String, it["a_name"] as String, it["b_id"] as String, it["b_name"] as String,
            it["type"] as String? ?: "OBJECT",
            (it["shared"] as List<Any?>?).orEmpty().map(Any?::toString),
            (it["a_facts"] as List<Any?>?).orEmpty().map(Any?::toString),
            (it["b_facts"] as List<Any?>?).orEmpty().map(Any?::toString),
            toDateTime(it["flagged_at"]),
        )
    }

    /**
     * Answer a "maybe the same" question: merge the two, or keep them apart for good.
     *
     * Same merges them (a real name is kept over a role word, else the more
     * specific name; the other becomes its alias). Different is remembered, so
     * no automatic rule merges or flags the pair again; only the user saying
     * so explicitly ("Bob is Robert") can still merge them.
     *
     * @param same True if they are one thing, false if two.
     * @return "merged" (with the kept name) or "different"; null if either entity
     *     isn't this user's, is merged away already, or both are one.
     */
    fun settle(userId: String, aId: String, bId: String, same: Boolean): EntityMatch? {
        val row = db.run(Cypher.GET_PAIR, "user_id" to userId, "a_id" to aId, "b_id" to bId).firstOrNull() ?: return null
        val (a, b) = row["a_name"] as String to row["b_name"] as String
        if (!same) {
            db.run(Cypher.MARK_DIFFERENT, "user_id" to userId, "a_id" to aId, "b_id" to bId)
            return EntityMatch("different", a, b, listOf("the user said so"))
        }
        val keepA = keepOnSame(a, b)
        db.run(Cypher.MERGE_ENTITIES, "keep_id" to (if (keepA) aId else bId), "old_id" to (if (keepA) bId else aId))
        return EntityMatch("merged", if (keepA) a else b, if (keepA) b else a, listOf("the user said so"))
    }

    /**
     * Find one user's duplicate entities: merge the clear ones, flag the maybes.
     *
     * Role words first ("sister" into Anna, who has the alias "sister"), then
     * "another name for" facts the user stated ("Bob ALIAS_OF Robert"), then
     * candidate pairs the graph proposes (same type, a shared neighbour
     * through current facts, not directly related), judged by [decide].
     * Merges run one at a time, looking again after each. Run it after facts
     * are saved; it scans all of this user's entities each time.
     *
     * @param userId Whose entities to check; other users' are never compared.
     * @param dryRun True to only report what it would do, changing nothing.
     * @param symmetric Relation types whose direction doesn't matter, e.g. {"SIBLING_OF"}.
     * @return What was merged and flagged (or would be). Empty if nothing was found.
     */
    @Suppress("UNCHECKED_CAST")
    fun resolveDuplicates(userId: String, dryRun: Boolean = false, symmetric: Collection<String> = emptyList()): List<EntityMatch> {
        val roleRows = db.run(Cypher.FIND_ROLE_WORD_MATCHES, "user_id" to userId, "symmetric" to symmetric.toList())
        if (dryRun) {
            return roleRows.flatMap(::judgeRole) +
                db.run(Cypher.FIND_ALIAS_FACTS, "user_id" to userId).mapNotNull(::judgeAlias) +
                db.run(Cypher.FIND_DUPLICATE_CANDIDATES, "user_id" to userId).mapNotNull(::judge)
        }

        // 0. Role words: merge each into the one named person with that alias, else flag.
        val matches = mutableListOf<EntityMatch>()
        val mergedRoles = mutableSetOf<String>()
        for (row in roleRows) {
            val roleId = row["role_id"] as String
            if (roleId in mergedRoles) continue
            val named = row["named"] as List<Map<String, Any?>>
            for (match in judgeRole(row)) {
                if (match.action == "merged") {
                    val keep = named.first { it["name"] == match.kept }
                    db.run(Cypher.MERGE_ENTITIES, "keep_id" to keep["id"], "old_id" to roleId)
                    mergedRoles += roleId
                } else {
                    val other = named.first { it["name"] == match.kept }
                    db.run(Cypher.FLAG_SAME_AS, "a_id" to roleId, "b_id" to other["id"], "shared" to match.shared)
                }
                matches += match
            }
        }

        // 0b. "Another name for" facts, one at a time (a merge can end another's pair).
        var aliasRows: List<Map<String, Any?>>
        while (true) {
            aliasRows = db.run(Cypher.FIND_ALIAS_FACTS, "user_id" to userId)
            val row = aliasRows.firstOrNull { it["by_user"] == true } ?: break
            db.run(Cypher.MERGE_ENTITIES, "keep_id" to row["name_id"], "old_id" to row["alias_id"])
            matches += judgeAlias(row)!!
        }
        for (row in aliasRows) { // what is left was only said by the assistant
            val match = judgeAlias(row) ?: continue
            db.run(Cypher.FLAG_SAME_AS, "a_id" to row["alias_id"], "b_id" to row["name_id"], "shared" to match.shared)
            matches += match
        }

        // 1. Merges, one at a time: each merge changes the graph, so look again after it.
        var candidates: List<Map<String, Any?>>
        while (true) {
            candidates = db.run(Cypher.FIND_DUPLICATE_CANDIDATES, "user_id" to userId)
            val pair = candidates.firstOrNull { judge(it)?.action == "merged" } ?: break
            val match = judge(pair)!!
            val aKept = match.kept == pair["a_name"]
            db.run(
                Cypher.MERGE_ENTITIES,
                "keep_id" to (if (aKept) pair["a_id"] else pair["b_id"]),
                "old_id" to (if (aKept) pair["b_id"] else pair["a_id"]),
            )
            matches += match
        }

        // 2. Flags, from the last look (nothing left to merge).
        for (c in candidates) {
            val match = judge(c)
            if (match?.action == "flagged") {
                db.run(Cypher.FLAG_SAME_AS, "a_id" to c["a_id"], "b_id" to c["b_id"], "shared" to c["shared"])
                matches += match
            }
        }
        return matches
    }
}
