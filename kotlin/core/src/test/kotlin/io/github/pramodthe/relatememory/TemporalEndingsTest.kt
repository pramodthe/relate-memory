package io.github.pramodthe.relatememory

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import java.time.OffsetDateTime
import java.time.ZoneOffset
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * When a fact ends, and when it is current again, with messages learned out of date order (an app learns notes in
 * whatever order it gets to them). Each case is one a real phone's memory got wrong: a receipt's street and city
 * replacing each other, an older note ending a newer fact (ending before it started), an older note bringing an
 * ended fact back with a later start, a fact's start depending on which of two notes was learned first, and a start
 * (or a coming back) that stayed after the note that gave it was forgotten.
 */
class TemporalEndingsTest {
    private fun day(m: Int, d: Int): OffsetDateTime = OffsetDateTime.of(2026, m, d, 12, 0, 0, 0, ZoneOffset.UTC)

    private val receipt = "BOOTS PHARMACY | North Street, Brighton" to mapOf(
        "entities" to listOf(entity("Boots Pharmacy", "ORGANIZATION"), entity("North Street", "LOCATION"), entity("Brighton", "LOCATION")),
        "relations" to listOf(
            fact("Boots Pharmacy", "HEADQUARTERS_AT", "North Street", "North Street, Brighton"),
            fact("Boots Pharmacy", "HEADQUARTERS_AT", "Brighton", "North Street, Brighton"),
        ),
    )
    private val inLeeds = "Acme's office is in Leeds" to mapOf(
        "entities" to listOf(entity("Acme", "ORGANIZATION"), entity("Leeds", "LOCATION")),
        "relations" to listOf(fact("Acme", "HEADQUARTERS_AT", "Leeds", "Acme's office is in Leeds")),
    )
    private val toYork = "Acme moved its office to York" to mapOf(
        "entities" to listOf(entity("Acme", "ORGANIZATION"), entity("York", "LOCATION")),
        "relations" to listOf(fact("Acme", "HEADQUARTERS_AT", "York", "Acme moved its office to York")),
    )
    private val liveInHove = "I live in Hove" to mapOf(
        "entities" to listOf(entity("user", "PERSON"), entity("Hove", "LOCATION")),
        "relations" to listOf(fact("user", "RESIDES_AT", "Hove", "I live in Hove")),
    )
    private val leftHove = "I don't live in Hove any more" to mapOf(
        "ended" to listOf(mapOf("source" to "user", "type" to "RESIDES_AT", "target" to "Hove", "correction" to false,
            "evidence" to "I don't live in Hove any more")),
    )

    private suspend fun memory() = Memory.open(":memory:", llm = ScriptedLLM(listOf(receipt, inLeeds, toYork, liveInHove, leftHove)),
        embedder = HashEmbedder(), dispatcher = Dispatchers.Default)

    private suspend fun Memory.say(text: String, at: OffsetDateTime) = add(listOf(ChatTurn("user", text, at)), "alice")

    private suspend fun Memory.fact(source: String, type: String, target: String) =
        facts("alice", includeEnded = true).single { it.source == source && it.type == type && it.target == target }

    @Test fun aStreetAndItsCityInOneMessageAreBothCurrent(): Unit = runBlocking {
        memory().use { m ->
            m.say(receipt.first, day(11, 20))
            assertNull(m.fact("Boots Pharmacy", "HEADQUARTERS_AT", "North Street").validUntil)
            assertNull(m.fact("Boots Pharmacy", "HEADQUARTERS_AT", "Brighton").validUntil)
            assertEquals(0L, m.client.db.run("MATCH ()-[r:SUPERSEDED_BY]->() RETURN count(r) AS n").single()["n"])
        }
    }

    @Test fun aLaterMoveStillEndsTheOldPlace(): Unit = runBlocking {
        memory().use { m ->
            m.say(inLeeds.first, day(1, 10))
            m.say(toYork.first, day(3, 2))
            val leeds = m.fact("Acme", "HEADQUARTERS_AT", "Leeds")
            assertEquals(day(3, 2).toInstant(), leeds.validUntil?.toInstant())
            assertNull(m.fact("Acme", "HEADQUARTERS_AT", "York").validUntil)
        }
    }

    @Test fun anOlderMessageCantEndANewerFact(): Unit = runBlocking {
        memory().use { m ->
            m.say(liveInHove.first, day(10, 24))      // learned first
            m.say(leftHove.first, day(7, 5))          // an older note, learned later
            val hove = m.fact("user", "RESIDES_AT", "Hove")
            assertNull(hove.validUntil, "an end before the start")
            assertEquals(day(10, 24).toInstant(), hove.validFrom?.toInstant())
        }
    }

    @Test fun anOlderStatementDoesntBringAnEndedFactBack(): Unit = runBlocking {
        memory().use { m ->
            m.say(liveInHove.first, day(1, 10))
            m.say(leftHove.first, day(3, 2))
            m.say(liveInHove.first, day(2, 1))        // an older note, learned last: it was still true then
            val hove = m.fact("user", "RESIDES_AT", "Hove")
            assertEquals(day(3, 2).toInstant(), hove.validUntil?.toInstant(), "still ended")
            assertEquals(day(1, 10).toInstant(), hove.validFrom?.toInstant(), "its start unmoved")
            m.say(liveInHove.first, day(4, 20))       // said again after it ended: current again
            assertNull(m.fact("user", "RESIDES_AT", "Hove").validUntil)
            assertNotNull(m.fact("user", "RESIDES_AT", "Hove").validFrom)
        }
    }

    @Test fun anOlderStatementMovesTheStartBack(): Unit = runBlocking {
        memory().use { m ->
            m.say(liveInHove.first, day(3, 2))        // learned first
            m.say(liveInHove.first, day(1, 10))       // an older note, learned later
            assertEquals(day(1, 10).toInstant(), m.fact("user", "RESIDES_AT", "Hove").validFrom?.toInstant())
        }
    }

    @Test fun aFactBackAfterItEndedKeepsItsNewStart(): Unit = runBlocking {
        memory().use { m ->
            m.say(liveInHove.first, day(1, 10))
            m.say(leftHove.first, day(3, 2))
            m.say(liveInHove.first, day(4, 20))       // back: current from 20 April
            m.say(liveInHove.first, day(2, 1))        // an older note: from the time before it ended
            val hove = m.fact("user", "RESIDES_AT", "Hove")
            assertNull(hove.validUntil)
            assertEquals(day(4, 20).toInstant(), hove.validFrom?.toInstant())
        }
    }

    private suspend fun Memory.note(id: String, text: String, at: OffsetDateTime) = addSource(id, text, "alice", kind = "note", createdAt = at)

    @Test fun forgettingTheNoteThatFirstSaidItMovesTheStart(): Unit = runBlocking {
        memory().use { m ->
            m.note("a", liveInHove.first, day(1, 10))
            m.note("b", liveInHove.first, day(3, 2))
            m.deleteSource("a", "alice")
            assertEquals(day(3, 2).toInstant(), m.fact("user", "RESIDES_AT", "Hove").validFrom?.toInstant())
        }
    }

    @Test fun forgettingTheNoteThatBroughtItBackEndsItAgain(): Unit = runBlocking {
        memory().use { m ->
            m.note("a", liveInHove.first, day(1, 10))
            m.note("b", leftHove.first, day(3, 2))
            m.note("c", liveInHove.first, day(4, 20))     // back
            assertNull(m.fact("user", "RESIDES_AT", "Hove").validUntil)
            m.deleteSource("c", "alice")
            val hove = m.fact("user", "RESIDES_AT", "Hove")
            assertEquals(day(3, 2).toInstant(), hove.validUntil?.toInstant(), "ended again")
            assertEquals(day(1, 10).toInstant(), hove.validFrom?.toInstant())
        }
    }

    // A start the message itself gives ("From 9 January ..."), in 2099 so it stays in the future.
    private val fromLater = "From 9 January 2099 my home will be in Hove" to mapOf(
        "entities" to listOf(entity("user", "PERSON"), entity("Hove", "LOCATION")),
        "relations" to listOf(fact("user", "RESIDES_AT", "Hove", "From 9 January 2099 my home will be in Hove") + ("valid_from" to "2099-01-09")),
    )
    private val sinceJanuary = "I've lived in Hove since 10 January" to mapOf(
        "entities" to listOf(entity("user", "PERSON"), entity("Hove", "LOCATION")),
        "relations" to listOf(fact("user", "RESIDES_AT", "Hove", "I've lived in Hove since 10 January") + ("valid_from" to "2026-01-10")),
    )
    private suspend fun dated() = Memory.open(":memory:", llm = ScriptedLLM(listOf(liveInHove, fromLater, sinceJanuary)),
        embedder = HashEmbedder(), dispatcher = Dispatchers.Default)

    @Test fun aStartTheMessageGivesIsKeptAndIsntCurrentYet(): Unit = runBlocking {
        dated().use { m ->
            m.say(fromLater.first, day(11, 20))
            assertEquals(OffsetDateTime.of(2099, 1, 9, 0, 0, 0, 0, ZoneOffset.UTC).toInstant(), m.fact("user", "RESIDES_AT", "Hove").validFrom?.toInstant())
            assertTrue(m.facts("alice").none { it.target == "Hove" }, "not current before it starts")
        }
    }

    @Test fun aLaterGivenStartDoesntMoveAnEarlierOne(): Unit = runBlocking {
        dated().use { m ->
            m.say(liveInHove.first, day(3, 2))
            m.say(fromLater.first, day(11, 20))
            assertEquals(day(3, 2).toInstant(), m.fact("user", "RESIDES_AT", "Hove").validFrom?.toInstant())
            assertTrue(m.facts("alice").any { it.target == "Hove" })
        }
    }

    @Test fun anOlderUndatedStatementMovesAGivenStartBack(): Unit = runBlocking {
        dated().use { m ->
            m.say(fromLater.first, day(11, 20))
            m.say(liveInHove.first, day(12, 1))       // said as true on 1 December
            assertEquals(day(12, 1).toInstant(), m.fact("user", "RESIDES_AT", "Hove").validFrom?.toInstant())
        }
    }

    @Test fun forgettingTheNoteThatGaveTheStartTakesItBack(): Unit = runBlocking {
        dated().use { m ->
            m.note("a", liveInHove.first, day(3, 1))
            m.note("b", sinceJanuary.first, day(3, 10))    // says since 10 January
            assertEquals(day(1, 10).toLocalDate(), m.fact("user", "RESIDES_AT", "Hove").validFrom?.toLocalDate())
            m.deleteSource("b", "alice")
            assertEquals(day(3, 1).toInstant(), m.fact("user", "RESIDES_AT", "Hove").validFrom?.toInstant())
        }
    }

    // A move announced for later: the old home stays current until the new one starts (planned endings).
    private fun later(year: Int): Pair<String, Map<String, Any>> {
        val text = "From 9 January $year my home will be in Leeds"
        return text to mapOf(
            "entities" to listOf(entity("user", "PERSON"), entity("Leeds", "LOCATION")),
            "relations" to listOf(fact("user", "RESIDES_AT", "Leeds", text) + ("valid_from" to "$year-01-09")),
            "ended" to listOf(mapOf("source" to "user", "type" to "RESIDES_AT", "target" to "Hove", "correction" to false, "evidence" to text)),
        )
    }
    private val toLeedsLater = later(2099)
    private val toLeedsPast = later(2021)
    private suspend fun moving() = Memory.open(":memory:", llm = ScriptedLLM(listOf(liveInHove, toLeedsLater, toLeedsPast)),
        embedder = HashEmbedder(), dispatcher = Dispatchers.Default)
    private suspend fun Memory.homes() = facts("alice").filter { it.type == "RESIDES_AT" }.map { it.target }.sorted()

    @Test fun aMoveAnnouncedForLaterKeepsTheOldHomeUntilThen(): Unit = runBlocking {
        moving().use { m ->
            m.say(liveInHove.first, day(3, 2))
            m.say(toLeedsLater.first, day(11, 20))
            assertNull(m.fact("user", "RESIDES_AT", "Hove").validUntil)
            assertEquals(listOf("Hove"), m.homes())
        }
    }

    @Test fun aPlannedEndingEndsTheOldHomeOnTheNewOnesFirstDay(): Unit = runBlocking {
        moving().use { m ->
            m.say(liveInHove.first, OffsetDateTime.of(2020, 3, 2, 12, 0, 0, 0, ZoneOffset.UTC))
            m.say(toLeedsPast.first, OffsetDateTime.of(2020, 11, 20, 12, 0, 0, 0, ZoneOffset.UTC))
            val hove = m.fact("user", "RESIDES_AT", "Hove")
            assertEquals(OffsetDateTime.of(2021, 1, 9, 0, 0, 0, 0, ZoneOffset.UTC).toInstant(), hove.validUntil?.toInstant())
            assertEquals("changed", hove.ended)
            assertEquals(listOf("Leeds"), m.homes())
        }
    }

    @Test fun forgettingTheNoteThatAnnouncedTheMoveDropsThePlan(): Unit = runBlocking {
        moving().use { m ->
            m.note("a", liveInHove.first, day(3, 2))
            m.note("b", toLeedsLater.first, day(11, 20))
            m.deleteSource("b", "alice")
            assertEquals(0L, m.client.db.run("MATCH (f:Fact) WHERE f.ends_at IS NOT NULL RETURN count(f) AS n").single()["n"])
            assertEquals(listOf("Hove"), m.homes())
        }
    }
}
