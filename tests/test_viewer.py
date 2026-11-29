"""The memory graph viewer: its data (what the page draws) and the page itself."""

from __future__ import annotations

import json
import re

import pytest

from relate_memory import Memory


def page_data(html: str) -> dict:
    """The graph data inside a viewer page."""
    return json.loads(re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1))


def test_the_graph_data_has_facts_with_their_history_and_words(memory: Memory) -> None:
    memory.add("I live in Tokyo, which is in the USA.", user_id="alice", session_id="chat-1")
    memory.add("Correction: Tokyo is not in the USA, it's in Japan.", user_id="alice", session_id="chat-2")
    memory.add("I'm allergic to peanuts.", user_id="alice", session_id="chat-2")
    data = memory.graph_data("alice")

    names = {e["id"]: e["name"] for e in data["entities"]}
    assert set(names.values()) == {"user", "Tokyo", "USA", "Japan"}
    assert [e["name"] for e in data["entities"] if e["you"]] == ["user"]
    facts = {(names[f["source"]], f["type"], names[f["target"]]): f for f in data["facts"]}
    old, new = facts[("Tokyo", "LOCATED_IN", "USA")], facts[("Tokyo", "LOCATED_IN", "Japan")]
    # The corrected fact is kept, ended, and points to the fact that replaced it.
    assert old["ended"] == "corrected" and old["validUntil"] and old["replacedBy"] == new["id"]
    assert new["ended"] is None and new["validUntil"] is None
    # Each fact carries the words it came from, and where.
    assert old["quote"] == "Tokyo, which is in the USA" and old["chat"] == "chat-1" and old["saidAt"]
    assert new["message"] == "Correction: Tokyo is not in the USA, it's in Japan."
    assert [p["text"] for p in data["preferences"]] == ["allergic to peanuts"]
    assert [c["id"] for c in data["chats"]] == ["chat-1", "chat-2"]
    json.dumps(data)  # ready for the page


def test_answers_come_with_their_verdict_and_what_they_looked_up(memory: Memory) -> None:
    from relate_memory.agent.tools import ToolCall
    memory.add("I live in Tokyo, which is in the USA.", user_id="alice", session_id="chat-1")
    saved = memory.add([{"role": "user", "content": "Where do I live?"}, {"role": "assistant", "content": "In Tokyo."}],
                       user_id="alice", session_id="chat-2", extract=False)
    call = ToolCall("get_entity_relations", '{"name": "Tokyo"}', "user RESIDES_AT Tokyo", touched=["Tokyo"], found=True)
    trace = memory.record_turn("alice", "chat-2", saved.messages[0], "In Tokyo.", [call])
    memory.set_feedback("alice", trace, "up")
    data = memory.graph_data("alice")
    tokyo = next(e["id"] for e in data["entities"] if e["name"] == "Tokyo")
    [answer] = data["answers"]
    assert answer["question"] == "Where do I live?" and answer["feedback"] == "up" and answer["chat"] == "chat-2"
    assert answer["touched"] == [tokyo] and answer["at"]


def test_other_users_memories_stay_out(memory: Memory) -> None:
    memory.add("I live in Tokyo, which is in the USA.", user_id="alice")
    assert memory.graph_data("bob")["entities"] == [] and memory.graph_data("bob")["facts"] == []


def test_the_page_carries_the_data_and_the_options(memory: Memory) -> None:
    memory.add("My sister Anna recommended Hotel Granvia in Kyoto. </script><b>", user_id="alice")
    html = memory.graph_html("alice", title="Alice's memory", theme="dark", embedded=True)
    assert html.startswith("<!doctype html>") and "__DATA__" not in html and "__OPTIONS__" not in html
    assert page_data(html) == memory.graph_data("alice")
    assert '{"title": "Alice\'s memory", "theme": "dark", "embedded": true}' in html
    # Text from memory can't end the page's script early.
    assert html.count("</script>") == 1
    with pytest.raises(ValueError):
        memory.graph_html("alice", theme="blue")
