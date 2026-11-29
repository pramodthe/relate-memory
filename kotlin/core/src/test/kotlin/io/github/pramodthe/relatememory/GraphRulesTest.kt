package io.github.pramodthe.relatememory

import io.github.pramodthe.relatememory.generated.ResolutionCypher
import io.github.pramodthe.relatememory.memory.DuplicatePair
import io.github.pramodthe.relatememory.memory.EntityMatch
import io.github.pramodthe.relatememory.memory.MemoryClient
import kotlinx.coroutines.runBlocking
import java.time.OffsetDateTime
import java.time.ZoneOffset
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Graph rules found in code reviews (as tests/test_graph_rules.py): role-word
 * merges, combining facts, isolation, deletion. Each test builds a small graph
 * by hand and checks one rule, so a later change can't quietly undo a fix.
 */
class GraphRulesTest {
    private val u = "u1"
    private val other = "u2"

    private val build = """
CREATE (u:User {id: ${'$'}u})
CREATE (u)-[:HAS_CONVERSATION]->(c:Conversation {id: randomUUID(), session_id: 'rv-1'})
CREATE (u)-[:HAS_CONVERSATION]->(:Conversation {id: randomUUID(), session_id: 'rv-empty'})
CREATE (c)-[:HAS_MESSAGE]->(m1:Message {id: 'rv-m1', role: 'user', content: 'x', position: 0,
                                         created_at: datetime('2024-03-01T10:00:00Z')})
CREATE (m1)-[:HAS_CHUNK]->(:Chunk {text: 'x'})
WITH m1
UNWIND [['user','user'],['mom','mom'],['lily','Lily'],['sister','sister'],['anna','Anna'],
        ['hotel granvia','Hotel Granvia'],['the granvia','the granvia']] AS e
CREATE (n:Entity {id: randomUUID(), user_id: ${'$'}u, key: e[0], name: e[1],
                  type: CASE WHEN e[0] CONTAINS 'granvia' THEN 'LOCATION' ELSE 'PERSON' END})
WITH m1, collect(n) AS ns
WITH m1, ns[0] AS me, ns[1] AS mom, ns[2] AS lily, ns[3] AS sis, ns[4] AS anna, ns[5] AS ha, ns[6] AS hb
CREATE (mom)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: ${'$'}u, type: 'PARENT_OF'})-[:OBJECT]->(me)
CREATE (me)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: ${'$'}u, type: 'PARENT_OF'})-[:OBJECT]->(lily)
CREATE (sis)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: ${'$'}u, type: 'SIBLING_OF'})-[:OBJECT]->(me)
CREATE (me)-[:SUBJECT_OF]->(:Fact {id: randomUUID(), user_id: ${'$'}u, type: 'SIBLING_OF'})-[:OBJECT]->(anna)
CREATE (anna)-[:SUBJECT_OF]->(fa:Fact {id: 'rv-fa', user_id: ${'$'}u, type: 'RECOMMENDED', support: 2, user_support: 2,
        assistant_support: 0, confidence: 0.8, valid_from: datetime('2024-02-01T00:00:00Z')})-[:OBJECT]->(ha)
CREATE (anna)-[:SUBJECT_OF]->(fb:Fact {id: 'rv-fb', user_id: ${'$'}u, type: 'RECOMMENDED', support: 1, user_support: 1,
        assistant_support: 0, confidence: 0.9, valid_from: datetime('2024-01-01T00:00:00Z'),
        valid_until: datetime('2024-01-15T00:00:00Z'), ended: 'changed', ended_by_message: 'rv-m1'})-[:OBJECT]->(hb)
CREATE (fb)-[:SUPERSEDED_BY]->(:Fact {id: 'rv-fx', user_id: ${'$'}u, type: 'RECOMMENDED'})
CREATE (m1)-[:STATES]->(fa), (m1)-[:STATES]->(fb)
CREATE (:ReasoningStep {id: 'rv-step', user_id: ${'$'}u})-[:TOUCHED]->(hb)
"""
    private val otherUser = """
CREATE (:User {id: ${'$'}o})-[:HAS_CONVERSATION]->(:Conversation {id: randomUUID(), session_id: 'rv-o'})
       -[:HAS_MESSAGE]->(:Message {id: 'rv-om', role: 'user', content: 'y', position: 0, created_at: datetime()})
"""

    /** A MemoryClient on an in-memory database holding the hand-built graph. */
    private fun withClient(block: suspend (MemoryClient) -> Unit) = runBlocking {
        MemoryClient.open(MemoryConfig(":memory:"), HashEmbedder()).use { c ->
            c.db.run(build, "u" to u)
            c.db.run(otherUser, "o" to other)
            block(c)
        }
    }

    private fun MemoryClient.count(query: String, vararg params: Pair<String, Any?>): Long =
        (db.run(query, *params)[0]["c"] as Number).toLong()

    private fun MemoryClient.entityIds(): Map<String, String> =
        db.run("MATCH (e:Entity {user_id: \$u}) RETURN e.key AS k, e.id AS id", "u" to u)
            .associate { it["k"] as String to it["id"] as String }

    @Test
    fun roleWordMergesOnlyInTheSameDirection() = withClient { client ->
        val found = client.longTerm.resolver.resolveDuplicates(u, dryRun = true, symmetric = setOf("SIBLING_OF"))
            .joinToString(" ")
        assertTrue("sister" in found && "Anna" in found, found) // symmetric: either direction
        assertFalse("mom" in found, found) // PARENT_OF: mom is not Lily
        val strict = client.longTerm.resolver.resolveDuplicates(u, dryRun = true)
        assertFalse(strict.any { "sister" in it.toString() }) // without symmetric types, no match
    }

    @Test
    fun mergingCombinesDuplicateFacts() = withClient { client ->
        val ids = client.entityIds()
        client.db.run(ResolutionCypher.MERGE_ENTITIES, "old_id" to ids["the granvia"], "keep_id" to ids["hotel granvia"])
        val fa = client.db.run("""MATCH (f:Fact {id: 'rv-fa'}) RETURN f.support AS s, f.user_support AS us,
                          f.valid_until AS vu, f.ended AS ended, f.ended_by_message AS ebm, f.valid_from AS vf,
                          COUNT { (f)-[:SUPERSEDED_BY]->() } AS sup, COUNT { ()-[:STATES]->(f) } AS states""")[0]
        assertNull(fa["vu"]); assertNull(fa["ended"]); assertNull(fa["ebm"]) // current, no ending left
        assertEquals(0L, fa["sup"]) // no "replaced by" on a current fact
        assertEquals(2L to 2L, fa["s"] to fa["us"]) // one message counts once
        assertTrue(fa["vf"].toString().startsWith("2024-02-01")) // starts with the current copy
        assertEquals(1L, fa["states"])
        assertTrue(client.db.run("MATCH (f:Fact {id: 'rv-fb'}) RETURN f").isEmpty()) // old copy deleted
        val touched = client.db.run("MATCH (:ReasoningStep {id: 'rv-step'})-[:TOUCHED]->(e) RETURN e.name AS n")
        assertEquals(listOf("Hotel Granvia"), touched.map { it["n"] })
    }

    @Test
    fun mergeWithNothingToMoveStillFinishes() = withClient { client ->
        // Relate 1.3.0 (relatedb/relate#921): a block ending in a nested CALL lost
        // the row when it had nothing to move; FINISH keeps later blocks running.
        val ids = client.entityIds()
        client.db.run(ResolutionCypher.MERGE_ENTITIES, "old_id" to ids["lily"], "keep_id" to ids["anna"])
        assertEquals(1L, client.count("MATCH (:Entity {key: 'lily'})-[:MERGED_INTO]->(:Entity {key: 'anna'}) RETURN count(*) AS c"))
        @Suppress("UNCHECKED_CAST")
        val aliases = client.db.run("MATCH (e:Entity {key: 'anna'}) RETURN e.aliases AS a")[0]["a"] as List<String>
        assertContains(aliases, "Lily")
    }

    @Test
    fun aTraceWithoutStepsReturnsItsId() = withClient { client ->
        // The same Relate bug once made this return nothing.
        val trace = client.reasoning.recordTrace(u, "rv-1", "task", "out", true, emptyList(), OffsetDateTime.now(ZoneOffset.UTC), "rv-m1")
        assertTrue(trace.isNotEmpty())
    }

    @Test
    fun aTraceLinksOnlyItsOwnUsersMessage() = withClient { client ->
        val now = OffsetDateTime.now(ZoneOffset.UTC)
        val own = client.reasoning.recordTrace(u, "rv-1", "task", "out", true, emptyList(), now, "rv-m1")
        val foreign = client.reasoning.recordTrace(u, "rv-1", "task", "out", true, emptyList(), now, "rv-om")
        val linked = "MATCH (:ReasoningTrace {id: \$t})-[:INITIATED_BY]->(m) RETURN count(m) AS c"
        assertEquals(1L, client.count(linked, "t" to own))
        assertEquals(0L, client.count(linked, "t" to foreign))
    }

    @Test
    fun deleteUnmentionedKeepsOtherUsers() = withClient { client ->
        client.db.run("CREATE (:Entity {id: randomUUID(), user_id: \$o, key: 'zed', name: 'Zed', type: 'PERSON'})", "o" to other)
        client.longTerm.entities.deleteUnmentioned(u)
        assertEquals(1L, client.count("MATCH (e:Entity {user_id: \$o, key: 'zed'}) RETURN count(e) AS c", "o" to other))
    }

    @Test
    fun deleteUserRemovesEverythingOfOneUser() = withClient { client ->
        client.deleteUser(u)
        assertEquals(0L, client.count("MATCH (n {user_id: \$u}) RETURN count(n) AS c", "u" to u))
        assertEquals(0L, client.count("MATCH (c:Conversation) WHERE c.session_id IN ['rv-1','rv-empty'] RETURN count(c) AS c"))
        assertEquals(0L, client.count("MATCH (u:User {id: \$u}) RETURN count(u) AS c", "u" to u))
        assertEquals(1L, client.count("MATCH (:User {id: \$o})-->(:Conversation)-->(m:Message) RETURN count(m) AS c", "o" to other))
    }

    private fun MemoryClient.addPerson(key: String, name: String, relation: String) =
        db.run("""
            MATCH (u:Entity {user_id: ${'$'}u, key: 'user'})
            CREATE (p:Entity {id: randomUUID(), user_id: ${'$'}u, key: ${'$'}key, name: ${'$'}name, type: 'PERSON'})
            CREATE (f:Fact {id: randomUUID(), user_id: ${'$'}u, type: ${'$'}relation})
            CREATE (p)-[:SUBJECT_OF]->(f)-[:OBJECT]->(u)""", "u" to u, "key" to key, "name" to name, "relation" to relation)

    private fun MemoryClient.giveAnnaTheAliasSister() =
        db.run("MATCH (e:Entity {user_id: \$u, key: 'anna'}) SET e.aliases = ['sister'], e.alias_keys = ['sister']", "u" to u)

    private fun List<EntityMatch>.actions() = map { Triple(it.action, it.other, it.kept) }.toSet()

    @Test
    fun aRoleWordMergesOnlyIntoThePersonWithThatAlias() = withClient { client ->
        client.giveAnnaTheAliasSister()
        val found = client.longTerm.resolver.resolveDuplicates(u, symmetric = setOf("SIBLING_OF")).actions()
        assertTrue(Triple("merged", "sister", "Anna") in found, found.toString())
    }

    @Test
    fun aDifferentRelativeWithTheSameRelationIsNeverMerged() = withClient { client ->
        client.giveAnnaTheAliasSister()
        client.addPerson("brother", "brother", "SIBLING_OF")
        val found = client.longTerm.resolver.resolveDuplicates(u, symmetric = setOf("SIBLING_OF")).actions()
        assertTrue(Triple("merged", "brother", "Anna") !in found && Triple("flagged", "brother", "Anna") in found, found.toString())
        assertEquals(1L, client.count("MATCH (e:Entity {user_id: \$u, key: 'brother'}) WHERE NOT (e)-[:MERGED_INTO]->() RETURN count(e) AS c", "u" to u))
    }

    @Test
    fun momAndDadAreNotMergedIntoTheOneNamedParent() = withClient { client ->
        client.addPerson("dad", "dad", "PARENT_OF")
        client.addPerson("linda", "Linda", "PARENT_OF")
        val found = client.longTerm.resolver.resolveDuplicates(u).actions()
        assertTrue(found.none { it.first == "merged" }, found.toString())
        assertTrue(Triple("flagged", "mom", "Linda") in found && Triple("flagged", "dad", "Linda") in found, found.toString())
    }

    @Test
    fun mergingKeepsTheQuoteOfEachMessage() = withClient { client ->
        client.db.run("""MATCH (c:Conversation {session_id: 'rv-1'}), (fb:Fact {id: 'rv-fb'})
            CREATE (c)-[:HAS_MESSAGE]->(m2:Message {id: 'rv-m2', role: 'user', content: 'Anna loved the granvia',
                                                    position: 1, created_at: datetime('2024-03-02T10:00:00Z')})
            CREATE (m2)-[:STATES {evidence: 'Anna loved the granvia'}]->(fb)""")
        val ids = client.entityIds()
        client.db.run(ResolutionCypher.MERGE_ENTITIES, "old_id" to ids["the granvia"], "keep_id" to ids["hotel granvia"])
        val quotes = client.db.run("MATCH (:Message {id: 'rv-m2'})-[s:STATES]->(:Fact {id: 'rv-fa'}) RETURN s.evidence AS e")
        assertEquals(listOf("Anna loved the granvia"), quotes.map { it["e"] })
    }

    private fun MemoryClient.brotherFlagged(): DuplicatePair {
        giveAnnaTheAliasSister()
        addPerson("brother", "brother", "SIBLING_OF")
        longTerm.resolver.resolveDuplicates(u, symmetric = setOf("SIBLING_OF"))
        return longTerm.resolver.pending(u).first { setOf(it.aName, it.bName) == setOf("brother", "Anna") }
    }

    @Test
    fun pendingPairsAreListedWithFactsToTellThemApart() = withClient { client ->
        val pair = client.brotherFlagged()
        assertEquals("PERSON", pair.type)
        assertTrue("Anna RECOMMENDED Hotel Granvia" in pair.aFacts + pair.bFacts)
        assertTrue(client.longTerm.resolver.pending(other).isEmpty())
    }

    @Test
    fun differentIsRememberedAndNeverMergedOrFlaggedAgain() = withClient { client ->
        val pair = client.brotherFlagged()
        assertEquals("different", client.longTerm.resolver.settle(u, pair.aId, pair.bId, same = false)?.action)
        assertTrue(client.longTerm.resolver.pending(u).none { setOf(it.aName, it.bName) == setOf("brother", "Anna") })
        client.db.run("MATCH (e:Entity {user_id: \$u, key: 'anna'}) SET e.alias_keys = ['sister', 'brother']", "u" to u)
        val found = client.longTerm.resolver.resolveDuplicates(u, symmetric = setOf("SIBLING_OF"))
        assertTrue(found.none { setOf(it.kept, it.other) == setOf("brother", "Anna") }, found.toString())
    }

    @Test
    fun sameMergesIntoTheRealName() = withClient { client ->
        val pair = client.brotherFlagged()
        val match = client.longTerm.resolver.settle(u, pair.aId, pair.bId, same = true)!!
        assertEquals(Triple("merged", "Anna", "brother"), Triple(match.action, match.kept, match.other))
        assertNull(client.longTerm.resolver.settle(u, pair.aId, pair.bId, same = true)) // already merged
    }

    @Test
    fun settleRefusesAnotherUsersEntities() = withClient { client ->
        val ids = client.entityIds()
        assertNull(client.longTerm.resolver.settle(other, ids.getValue("anna"), ids.getValue("sister"), same = true))
    }
}
