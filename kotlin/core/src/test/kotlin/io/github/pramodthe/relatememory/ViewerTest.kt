package io.github.pramodthe.relatememory

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

// The memory graph viewer: its data (what the page draws) and the page itself (as Python's test_viewer.py).

private fun JsonObject.str(key: String) = this[key]?.jsonPrimitive?.takeIf { it.isString }?.content

class ViewerTest {
    @Test
    fun theGraphDataHasFactsWithTheirHistoryAndWords() = withMemory { memory, _ ->
        memory.add("I live in Tokyo, which is in the USA.", "alice", "chat-1")
        memory.add("Correction: Tokyo is not in the USA, it's in Japan.", "alice", "chat-2")
        memory.add("I'm allergic to peanuts.", "alice", "chat-2")
        val data = memory.graphData("alice")

        val entities = data["entities"]!!.jsonArray.map { it.jsonObject }
        val names = entities.associate { it.str("id") to it.str("name") }
        assertEquals(setOf("user", "Tokyo", "USA", "Japan"), names.values.toSet())
        assertEquals(listOf("user"), entities.filter { it["you"]!!.jsonPrimitive.boolean }.map { it.str("name") })
        val facts = data["facts"]!!.jsonArray.map { it.jsonObject }
            .associateBy { Triple(names[it.str("source")], it.str("type"), names[it.str("target")]) }
        val old = facts[Triple("Tokyo", "LOCATED_IN", "USA")]!!
        val new = facts[Triple("Tokyo", "LOCATED_IN", "Japan")]!!
        // The corrected fact is kept, ended, and points to the fact that replaced it.
        assertEquals("corrected", old.str("ended"))
        assertTrue(old.str("validUntil") != null && old.str("replacedBy") == new.str("id"))
        assertTrue(new.str("ended") == null && new.str("validUntil") == null)
        // Each fact carries the words it came from, and where; times as Python writes them.
        assertEquals("Tokyo, which is in the USA", old.str("quote"))
        assertEquals("chat-1", old.str("chat"))
        assertTrue(Regex("""\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{6})?[+-]\d\d:\d\d""").matches(old.str("saidAt")!!), old.str("saidAt"))
        assertEquals("Correction: Tokyo is not in the USA, it's in Japan.", new.str("message"))
        assertEquals(listOf("allergic to peanuts"), data["preferences"]!!.jsonArray.map { it.jsonObject.str("text") })
        assertEquals(listOf("chat-1", "chat-2"), data["chats"]!!.jsonArray.map { it.jsonObject.str("id") })
    }

    @Test
    fun answersComeWithTheirVerdictAndWhatTheyLookedUp() = withMemory { memory, _ ->
        memory.add("I live in Tokyo, which is in the USA.", "alice", "chat-1")
        val saved = memory.add(listOf(ChatTurn("user", "Where do I live?"), ChatTurn("assistant", "In Tokyo.")), "alice", "chat-2", extract = false)
        val call = io.github.pramodthe.relatememory.agent.ToolCall("get_entity_relations", """{"name": "Tokyo"}""", "user RESIDES_AT Tokyo",
            touched = listOf("Tokyo"), found = true)
        val trace = memory.recordTurn("alice", "chat-2", saved.messages[0], "In Tokyo.", listOf(call))
        memory.setFeedback("alice", trace, "up")
        val data = memory.graphData("alice")
        val tokyo = data["entities"]!!.jsonArray.map { it.jsonObject }.first { it.str("name") == "Tokyo" }.str("id")
        val answer = data["answers"]!!.jsonArray.single().jsonObject
        assertEquals(listOf("Where do I live?", "up", "chat-2"), listOf(answer.str("question"), answer.str("feedback"), answer.str("chat")))
        assertEquals(listOf(tokyo), answer["touched"]!!.jsonArray.map { it.jsonPrimitive.content })
        assertTrue(answer.str("at") != null)
    }

    @Test
    fun otherUsersMemoriesStayOut() = withMemory { memory, _ ->
        memory.add("I live in Tokyo, which is in the USA.", "alice")
        val bob = memory.graphData("bob")
        assertTrue(bob["entities"]!!.jsonArray.isEmpty() && bob["facts"]!!.jsonArray.isEmpty())
    }

    @Test
    fun thePageCarriesTheDataAndTheOptions() = withMemory { memory, _ ->
        memory.add("My sister Anna recommended Hotel Granvia in Kyoto. </script><b>", "alice")
        val html = memory.graphHtml("alice", title = "Alice's memory", theme = "dark", embedded = true)
        assertTrue(html.startsWith("<!doctype html>") && "__DATA__" !in html && "__OPTIONS__" !in html)
        val embedded = Regex("""const DATA = (\{.*?\});\n""", RegexOption.DOT_MATCHES_ALL).find(html)!!.groupValues[1]
        assertEquals(memory.graphData("alice"), Json.parseToJsonElement(embedded))
        assertTrue("""{"title":"Alice's memory","theme":"dark","embedded":true}""" in html)
        // Text from memory can't end the page's script early.
        assertEquals(1, Regex("</script>").findAll(html).count())
        assertFailsWith<IllegalArgumentException> { memory.graphHtml("alice", theme = "blue") }
    }
}
