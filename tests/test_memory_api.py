"""The public Memory API: add, search, context, facts, tools, feedback, delete."""

from __future__ import annotations

import json

import pytest

from relate_memory import Memory

from .conftest import HashEmbedder, ScriptedLLM


def test_add_stores_messages_and_facts(memory: Memory) -> None:
    result = memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice")
    assert [m.content for m in result.messages] == ["My sister Anna recommended Hotel Granvia."]
    assert {str(r) for r in result.update.relations} == {"Anna SIBLING_OF user", "Anna RECOMMENDED Hotel Granvia"}
    assert memory.conversation("alice", result.session_id)[0].role == "user"


def test_add_chat_messages_and_extract_off(memory: Memory, llm: ScriptedLLM) -> None:
    result = memory.add(
        [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi!"}],
        user_id="alice", session_id="s1", extract=False,
    )
    assert [m.role for m in result.messages] == ["user", "assistant"]
    assert result.session_id == "s1"
    assert llm.calls == []  # no LLM when extract=False


def test_add_rejects_a_bad_role(memory: Memory) -> None:
    with pytest.raises(ValueError):
        memory.add([{"role": "system", "content": "x"}], user_id="alice")


def test_extraction_runs_at_temperature_zero(memory: Memory, llm: ScriptedLLM) -> None:
    memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice")
    assert llm.calls and all(t == 0.0 for _, t in llm.calls)


def test_facts_by_alias_and_search(memory: Memory) -> None:
    memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice")
    assert "Anna RECOMMENDED Hotel Granvia" in {str(f) for f in memory.facts("alice", about="sister")}
    found = memory.search("which hotel did my sister recommend", user_id="alice")
    assert any(e.name == "Hotel Granvia" for e in found.entities)
    assert found.messages and found.messages[0].message.content.startswith("My sister Anna")


def test_context_brings_other_conversations(memory: Memory) -> None:
    memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice", session_id="chat-1")
    context = memory.get_context("Which hotel did my sister recommend?", user_id="alice", session_id="chat-2")
    assert "<known_facts>" in context and "Anna RECOMMENDED Hotel Granvia" in context
    assert "<from_other_conversations>" in context
    only_agent_view = memory.get_context("Which hotel?", user_id="alice", session_id="chat-2", long_term=False)
    assert "<known_facts>" not in only_agent_view


def test_correction_ends_the_old_fact_and_keeps_history(memory: Memory) -> None:
    memory.add("I live in Tokyo, which is in the USA.", user_id="alice", session_id="s1")
    result = memory.add("Correction: Tokyo is not in the USA, it's in Japan.", user_id="alice", session_id="s1")
    assert [str(e.fact) for e in result.update.ended_facts] == ["Tokyo LOCATED_IN USA"]
    current = {str(f) for f in memory.facts("alice")}
    assert "Tokyo LOCATED_IN Japan" in current and "Tokyo LOCATED_IN USA" not in current
    ended = [f for f in memory.facts("alice", include_ended=True) if str(f) == "Tokyo LOCATED_IN USA"]
    assert ended and ended[0].ended == "corrected" and ended[0].replaced_by is not None


def test_facts_without_a_quote_are_not_stored(memory: Memory) -> None:
    result = memory.add("I like trains.", user_id="alice")
    assert "user VISITED Paris" in result.update.unsupported  # its quote is not in the message
    assert [c.preference.preference for c in result.update.preference_changes] == ["likes trains"]
    assert memory.facts("alice") == []


def test_preferences(memory: Memory) -> None:
    memory.add("I'm allergic to peanuts.", user_id="alice")
    assert [p.preference for p in memory.preferences("alice")] == ["allergic to peanuts"]


def test_users_are_separate(memory: Memory) -> None:
    memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice")
    assert memory.facts("bob") == []
    assert memory.search("hotel granvia", user_id="bob").messages == []
    assert memory.search("hotel granvia", user_id="bob").entities == []


def test_tools_read_memory(memory: Memory) -> None:
    memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice", session_id="chat-1")
    specs, run = memory.tools("alice", "chat-2")
    assert {s["function"]["name"] for s in specs} >= {"search_memory", "get_entity_relations"}
    call = run("get_entity_relations", json.dumps({"name": "sister"}))
    assert "Anna RECOMMENDED Hotel Granvia" in call.result and call.found


def test_feedback_keeps_wrong_answers_out_of_past_tasks(memory: Memory) -> None:
    memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice", session_id="chat-1")
    specs, run = memory.tools("alice", "chat-2")
    q = memory.add("Which hotel did my sister recommend?", user_id="alice", session_id="chat-2", extract=False)
    call = run("get_entity_relations", json.dumps({"name": "sister"}))
    trace = memory.record_turn("alice", "chat-2", q.messages[0], "Anna recommended Hotel Granvia.", [call])
    similar = "Which hotel did my sister recommend?"
    assert memory.client.reasoning.past_tasks("alice", similar, min_score=0.5)
    assert memory.set_feedback("alice", trace, "down")
    assert memory.client.reasoning.past_tasks("alice", similar, min_score=0.5) == []
    assert not memory.set_feedback("bob", trace, "up")  # not bob's answer


def test_delete_session_and_forget(memory: Memory) -> None:
    memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice", session_id="s1")
    memory.add("Hello", user_id="bob", session_id="b1", extract=False)
    memory.delete_session("alice", "s1")
    assert memory.conversation("alice", "s1") == []
    assert memory.facts("alice")  # facts outlive the conversation
    memory.forget("alice")
    assert memory.facts("alice") == []
    assert memory.conversation("bob", "b1")  # bob untouched


def test_a_file_keeps_its_embedder(tmp_path) -> None:
    path = str(tmp_path / "m.rl")
    with Memory(path, llm=ScriptedLLM(), embedder=HashEmbedder()) as m:
        m.add("Hello", user_id="alice", extract=False)

    class Other(HashEmbedder):
        name = "test:other"

    with pytest.raises(ValueError, match="embedder"):
        Memory(path, llm=ScriptedLLM(), embedder=Other())
    with Memory(path, llm=ScriptedLLM(), embedder=HashEmbedder()) as m:  # the lock was released
        assert m.conversation("alice", m.client.short_term.list_conversations("alice")[0].session_id)
