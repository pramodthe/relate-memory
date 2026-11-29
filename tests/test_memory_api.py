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


def test_tools_include_a_working_summary(memory: Memory) -> None:
    memory.add("Hello", user_id="alice", session_id="s1", extract=False)
    specs, run = memory.tools("alice", "s1")
    assert "summarize_conversation" in {s["function"]["name"] for s in specs}
    result = run("summarize_conversation", "{}").result
    assert result != "Summaries are not available." and not result.startswith("Error")


def test_without_an_llm_the_summary_tool_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with Memory(":memory:", embedder=HashEmbedder()) as m:
        specs, _ = m.tools("alice", "s1")
        assert "summarize_conversation" not in {s["function"]["name"] for s in specs}


def test_the_agent_uses_the_memorys_ontology(llm: ScriptedLLM) -> None:
    from relate_memory.ontology import load_ontology
    custom = load_ontology()
    custom.name = "custom"
    with Memory(":memory:", llm=llm, embedder=HashEmbedder(), ontology=custom) as m:
        assert m.agent("alice").writer.extractor.ontology is custom


def test_tool_errors_go_back_to_the_llm(memory: Memory) -> None:
    _, run = memory.tools("alice", "s1")
    for arguments in ['{"query": null}', "[1, 2]", "not json", '{"nope": 1}']:
        assert run("find_entities", arguments).result.startswith("Error:")


def test_a_failing_llm_does_not_stop_add() -> None:
    class Broken(ScriptedLLM):
        def chat(self, messages, temperature=None):
            raise ValueError("the model is down")
    with Memory(":memory:", llm=Broken(), embedder=HashEmbedder()) as m:
        result = m.add("My sister Anna recommended Hotel Granvia.", user_id="alice")
        assert result.update.errors and "the model is down" in result.update.errors[0]
        assert m.conversation("alice", result.session_id)  # the message itself is saved


def test_a_long_import_gives_each_message_its_own_earlier_messages() -> None:
    class Recording(ScriptedLLM):
        def chat(self, messages, temperature=None):
            self.prompts = getattr(self, "prompts", []) + ["\n".join(m["content"] for m in messages)]
            return super().chat(messages, temperature)
    llm = Recording()
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        m.add([{"role": "user", "content": f"message number {i}"} for i in range(30)], user_id="alice", session_id="long")
    fourth = llm.prompts[3]  # extracting "message number 3"
    assert "message number 2" in fourth and "message number 25" not in fourth


def test_deleting_the_last_message_never_reuses_its_position(memory: Memory) -> None:
    saved = memory.add([{"role": "user", "content": "one"}, {"role": "user", "content": "two"}],
                       user_id="alice", session_id="s1", extract=False).messages
    memory.client.short_term.delete_message("alice", saved[-1].id)
    again = memory.add("three", user_id="alice", session_id="s1", extract=False).messages[0]
    assert again.position == 2


def test_deleting_a_message_drops_the_saved_summary(memory: Memory) -> None:
    saved = memory.add([{"role": "user", "content": "one"}, {"role": "user", "content": "two"}],
                       user_id="alice", session_id="s1", extract=False).messages
    short = memory.client.short_term
    short.save_summary("alice", "s1", "The user said one and two.", covers_up_to=1)
    short.delete_message("alice", saved[0].id)
    assert short.get_summary("alice", "s1") is None


def test_get_context_finds_other_chats_even_when_this_chat_matches_more(memory: Memory) -> None:
    memory.add("The hotel in Kyoto was lovely.", user_id="alice", session_id="old", extract=False)
    memory.add([{"role": "user", "content": f"hotel in Kyoto question {i}"} for i in range(8)],
               user_id="alice", session_id="now", extract=False)
    context = memory.get_context("hotel in Kyoto", user_id="alice", session_id="now", long_term=True)
    others = context.split("<from_other_conversations>")[1].split("</from_other_conversations>")[0]
    assert "The hotel in Kyoto was lovely." in others and "question" not in others


def test_imported_preferences_and_past_tasks_keep_the_message_dates() -> None:
    from datetime import datetime, timezone
    then = datetime(2024, 3, 1, 9, 0, tzinfo=timezone.utc)
    llm = ScriptedLLM([("pizza", {"preferences": [{"category": "food", "preference": "loves pizza",
                                                     "evidence": "I love pizza"}]})])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        result = m.add([{"role": "user", "content": "I love pizza.", "created_at": then}], user_id="alice", session_id="s1")
        assert m.preferences("alice")[0].valid_from == then
        question = result.messages[0]
        trace_id = m.record_turn("alice", "s1", question, "You love pizza.", calls=[])
        trace = m.client.reasoning.recent_traces("alice", limit=1)[0]
        assert trace.id == trace_id and trace.asked_at == then


def test_each_text_is_embedded_once(llm: ScriptedLLM) -> None:
    class Counting(HashEmbedder):
        def embed_many(self, texts):
            self.asked = getattr(self, "asked", []) + list(texts)
            return super().embed_many(texts)
    embedder = Counting()
    with Memory(":memory:", llm=llm, embedder=embedder) as m:
        m.add("I live in Tokyo.", user_id="alice", session_id="s1")
        m.search("I live in Tokyo.", user_id="alice")
        m.get_context("I live in Tokyo.", user_id="alice", session_id="s1", long_term=True)
    assert embedder.asked.count("I live in Tokyo.") == 1


def test_a_symmetric_fact_is_stored_once_whichever_way_it_is_said() -> None:
    sibling = {"entities": [{"name": "Anna", "type": "PERSON"}]}
    llm = ScriptedLLM([
        ("Anna is my sister", {**sibling, "relations": [{"source": "Anna", "type": "SIBLING_OF", "target": "user",
                                                          "evidence": "Anna is my sister"}]}),
        ("I am Anna's sibling", {**sibling, "relations": [{"source": "user", "type": "SIBLING_OF", "target": "Anna",
                                                           "evidence": "I am Anna's sibling"}]}),
    ])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        m.add("Anna is my sister.", user_id="alice", session_id="s1")
        m.add("I am Anna's sibling.", user_id="alice", session_id="s1")
        facts = [f for f in m.facts("alice") if f.type == "SIBLING_OF"]
        assert len(facts) == 1 and facts[0].support == 2


def test_another_name_said_by_the_user_merges_the_two() -> None:
    people = {"entities": [{"name": "Bob", "type": "PERSON"}, {"name": "Robert", "type": "PERSON"}]}
    llm = ScriptedLLM([
        ("Bob is what", {**people, "relations": [{"source": "Bob", "type": "ALIAS_OF", "target": "Robert",
                                                   "evidence": "Bob is what everyone calls Robert"}]}),
    ])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        result = m.add("Bob is what everyone calls Robert, my colleague.", user_id="alice")
        assert any(x.action == "merged" and x.kept == "Robert" and x.other == "Bob" for x in result.update.entity_matches)
        robert = m.client.db.run("MATCH (e:Entity {user_id: 'alice', key: 'robert'}) RETURN e.aliases AS a")[0]
        assert "Bob" in robert["a"]


def test_names_in_any_language_are_found_and_matched() -> None:
    from relate_memory.memory.resolution import contains_words
    from relate_memory.text import has_word, words
    assert words("Café Ørsted, Zürich") == ["café", "ørsted", "zürich"]
    assert words("प्रमोद") == ["प्रमोद"]
    assert contains_words("Zürich", "Zürich Airport") and not contains_words("Zürich", "Züri")
    assert has_word("you could try c++ or rust", "c++") and not has_word("ask annabelle", "anna")
    llm = ScriptedLLM([("Zürich", {"entities": [{"name": "Zürich", "type": "LOCATION"}]})])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        m.add("I moved to Zürich last year.", user_id="alice")
        assert [e.name for e in m.client.long_term.entities.search("alice", "How is life in Zürich?")] == ["Zürich"]


def test_a_tool_call_that_found_c_plus_plus_counts_as_useful() -> None:
    from relate_memory.agent.agent import mark_useful
    from relate_memory.agent.tools import ToolCall
    call = ToolCall(name="find_entities", arguments="{}", result="C++", touched=["C++"], found=True)
    mark_useful([call], "Which language do I use at work?", "You use C++ at work.")
    assert call.useful


def test_deleting_a_question_removes_its_trace_and_quotes() -> None:
    llm = ScriptedLLM([("pizza", {"preferences": [{"category": "food", "preference": "loves pizza",
                                                     "evidence": "I love pizza"}]})])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        question = m.add("I love pizza. What should I cook?", user_id="alice", session_id="s1").messages[0]
        m.record_turn("alice", "s1", question, "Try a homemade pizza.", calls=[])
        m.client.short_term.delete_message("alice", question.id)
        assert m.client.reasoning.recent_traces("alice") == []
        kept = m.client.db.run("MATCH (:User {id: 'alice'})-[:HAS_PREFERENCE]->(p) RETURN p.preference AS p, p.evidence AS e")
        assert [(r["p"], r["e"]) for r in kept] == [("loves pizza", None)]


def test_deleting_a_session_drops_preference_quotes_but_keeps_preferences() -> None:
    llm = ScriptedLLM([("pizza", {"preferences": [{"category": "food", "preference": "loves pizza",
                                                     "evidence": "I love pizza"}]})])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        m.add("I love pizza.", user_id="alice", session_id="s1")
        m.delete_session("alice", "s1")
        kept = m.client.db.run("MATCH (:User {id: 'alice'})-[:HAS_PREFERENCE]->(p) RETURN p.preference AS p, p.evidence AS e")
        assert [(r["p"], r["e"]) for r in kept] == [("loves pizza", None)]


def test_call_me_bob_keeps_the_user_and_makes_bob_an_alias() -> None:
    llm = ScriptedLLM([("call me Bob", {"entities": [{"name": "Bob", "type": "PERSON"}], "relations": [
        {"source": "user", "type": "ALIAS_OF", "target": "Bob", "evidence": "call me Bob"}]})])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        result = m.add("Everyone can call me Bob.", user_id="alice")
        assert any(x.action == "merged" and x.kept == "user" and x.other == "Bob" for x in result.update.entity_matches)
        assert not m.client.db.run("MATCH (:Entity {user_id: 'alice', key: 'user'})-[:MERGED_INTO]->() RETURN 1 AS x")


def test_a_symmetric_fact_said_both_ways_in_one_message_is_stored_once() -> None:
    llm = ScriptedLLM([("Anna and I", {"entities": [{"name": "Anna", "type": "PERSON"}], "relations": [
        {"source": "Anna", "type": "SIBLING_OF", "target": "user", "evidence": "Anna and I are siblings"},
        {"source": "user", "type": "SIBLING_OF", "target": "Anna", "evidence": "Anna and I are siblings"}]})])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        m.add("Anna and I are siblings.", user_id="alice")
        assert len([f for f in m.facts("alice") if f.type == "SIBLING_OF"]) == 1


def test_a_changed_symmetric_fact_links_its_replacement() -> None:
    def partner(name: str, text: str) -> dict:
        return {"entities": [{"name": name, "type": "PERSON"}],
                "relations": [{"source": "user", "type": "PARTNER_OF", "target": name, "evidence": text}]}
    llm = ScriptedLLM([
        ("Sam is my partner", {"entities": [{"name": "Sam", "type": "PERSON"}], "relations": [
            {"source": "Sam", "type": "PARTNER_OF", "target": "user", "evidence": "Sam is my partner"}]}),
        ("with Alex now", partner("Alex", "with Alex now")),
        ("back with Sam", {**partner("Sam", "back with Sam"), "ended": [
            {"source": "user", "type": "PARTNER_OF", "target": "Alex", "correction": False, "evidence": "back with Sam"}]}),
    ])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        for text in ["Sam is my partner.", "I'm with Alex now.", "I'm back with Sam."]:
            m.add(text, user_id="alice", session_id="s1")
        alex = next(f for f in m.facts("alice", include_ended=True) if f.type == "PARTNER_OF" and "Alex" in str(f))
        assert alex.ended == "changed" and alex.replaced_by and "Sam" in str(alex.replaced_by)


def test_the_graph_can_draw_answers_with_what_they_looked_up() -> None:
    from relate_memory.agent.tools import ToolCall
    from relate_memory.memory import graph_view_cypher as gv
    llm = ScriptedLLM([("Anna", {"entities": [{"name": "Anna", "type": "PERSON"}]})])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        question = m.add("My sister is Anna.", user_id="alice", session_id="s1").messages[0]
        call = ToolCall("get_entity_relations", '{"name": "Anna"}', "Anna SIBLING_OF user", touched=["Anna"], found=True)
        trace_id = m.record_turn("alice", "s1", question, "Your sister is Anna.", [call])
        m.set_feedback("alice", trace_id, "up")
        rows = m.client.db.run(
            "CALL () { " + gv.TRACES.strip() + " } RETURN t.task AS task, t.feedback AS feedback, e.name AS entity",
            user_id="alice", limit=300)
        assert rows == [{"task": "My sister is Anna.", "feedback": "up", "entity": "Anna"}]
        assert m.client.db.run(gv.TRACES, user_id="bob", limit=300) == []  # only this user's answers


def test_mentions_count_as_leading_to_an_answer_found_in_those_messages() -> None:
    from relate_memory.agent.agent import mark_useful
    llm = ScriptedLLM([("Granvia", {"entities": [{"name": "Anna", "type": "PERSON", "aliases": ["sister"]},
                                                 {"name": "Hotel Granvia", "type": "LOCATION"}]})])
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        m.add("My sister Anna recommended Hotel Granvia.", user_id="alice", session_id="s1")
        _, run = m.tools("alice", "s2")
        call = run("get_entity_mentions", '{"name": "Anna"}')
        assert "Hotel Granvia" in call.touched
        mark_useful([call], "Which hotel did my sister recommend?", "Your sister Anna recommended Hotel Granvia.")
        assert call.useful


class TwoModes(HashEmbedder):
    """An embedder with a question mode (like EmbeddingGemma's prompts), recording what it was asked."""

    name = "test:two-modes"
    separate_queries = True

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.documents: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return HashEmbedder.embed(self, text)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        self.documents += list(texts)
        return [HashEmbedder.embed(self, t) for t in texts]

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]


def test_questions_use_the_embedders_question_mode(llm: ScriptedLLM) -> None:
    embedder = TwoModes()
    with Memory(":memory:", llm=llm, embedder=embedder) as m:
        question = m.add("I live in Tokyo.", user_id="alice", session_id="s1", extract=False).messages[0]
        m.search("where do I live in Tokyo", user_id="alice")
        m.search("where do I live in Tokyo", user_id="alice")  # cached: asked once
        m.record_turn("alice", "s1", question, "Noted.", [])
    assert embedder.queries == ["where do I live in Tokyo", "I live in Tokyo."]  # the search, then the trace's task
    assert "where do I live in Tokyo" not in embedder.documents
    assert "I live in Tokyo." in embedder.documents  # the message itself, stored


def test_the_search_floor_is_a_memory_setting(llm: ScriptedLLM) -> None:
    from relate_memory import MemoryConfig
    for floor, expect_hits in [(0.6, True), (0.99, False)]:
        with Memory(config=MemoryConfig(":memory:", search_min_score=floor), llm=llm, embedder=HashEmbedder()) as m:
            m.add("I live in Tokyo near the station.", user_id="alice", session_id="s1", extract=False)
            assert bool(m.search("Tokyo station", user_id="alice").messages) == expect_hits
