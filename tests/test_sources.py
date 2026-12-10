"""Sources: notes, documents and emails learned like messages, and forgotten again."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from relate_memory import Memory
from relate_memory.agent.tools import MemoryTools
from relate_memory.memory import split_into_parts

from .conftest import SISTER, TOKYO_USA, HashEmbedder, ScriptedLLM, entity, fact

NOTE = "My sister Anna recommended Hotel Granvia for the Kyoto trip."
MOVED_NOTE = "Big news: I moved from Tokyo to Osaka in May."
MOVED = ("I moved from Tokyo to Osaka", {
    "entities": [entity("user", "PERSON"), entity("Osaka", "LOCATION")],
    "relations": [fact("user", "RESIDES_AT", "Osaka", "I moved from Tokyo to Osaka")],
    "ended": [{"source": "user", "type": "RESIDES_AT", "target": "Tokyo", "correction": False,
               "evidence": "I moved from Tokyo"}],
})
EMAIL = "Hi! I finally moved to Kobe last week. I hate spicy food, by the way. Anna"
# What an LLM might wrongly answer for someone else's email: an ending and a
# preference. Neither may change the user's memory.
ANNA_MOVED = ("I finally moved to Kobe", {
    "entities": [entity("Anna", "PERSON"), entity("Kobe", "LOCATION")],
    "relations": [fact("Anna", "RESIDES_AT", "Kobe", "I finally moved to Kobe")],
    "ended": [{"source": "user", "type": "RESIDES_AT", "target": "Tokyo", "correction": False,
               "evidence": "I finally moved"}],
    "preferences": [{"category": "food", "preference": "hates spicy food", "evidence": "I hate spicy food"}],
})


class RecordingLLM(ScriptedLLM):
    """A scripted LLM that also keeps each extraction prompt (the system message)."""

    def __init__(self, rules) -> None:
        super().__init__(rules)
        self.prompts: list[str] = []

    def chat(self, messages, temperature=None):  # noqa: D102
        self.prompts.append(messages[0]["content"])
        return super().chat(messages, temperature)


@pytest.fixture
def llm() -> RecordingLLM:
    return RecordingLLM([SISTER, TOKYO_USA, MOVED, ANNA_MOVED])


@pytest.fixture
def memory(llm: RecordingLLM):
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as m:
        yield m


def facts(memory: Memory, user: str = "alice", include_ended: bool = False) -> set[str]:
    return {str(f) for f in memory.facts(user, include_ended=include_ended)}


def test_a_note_is_learned_with_its_words(memory: Memory, llm: RecordingLLM) -> None:
    result = memory.add_source("note-1", NOTE, user_id="alice", kind="note", title="Kyoto trip")
    assert result.changed and [p.content for p in result.parts] == [NOTE]
    assert {"Anna SIBLING_OF user", "Anna RECOMMENDED Hotel Granvia"} <= facts(memory)
    assert "one part of the user's note \"Kyoto trip\"" in llm.prompts[-1]
    [source] = memory.sources("alice")
    assert (source.id, source.kind, source.title, source.author, source.parts, source.pending) == (
        "note-1", "note", "Kyoto trip", None, 1, 0)
    # Its words are searchable and named by the note.
    tools = MemoryTools(memory.client, session_id="chat-9", user_id="alice")
    found = tools.search_memory("Hotel Granvia", all_sessions=True)
    assert 'note "Kyoto trip": My sister Anna' in found
    assert "you said 1x" in tools.get_entity_relations("Anna")


def test_the_same_text_again_learns_nothing(memory: Memory, llm: RecordingLLM) -> None:
    memory.add_source("note-1", NOTE, user_id="alice", kind="note")
    calls = len(llm.calls)
    again = memory.add_source("note-1", NOTE, user_id="alice", kind="note", title="Renamed")
    assert not again.changed and again.parts == [] and len(llm.calls) == calls
    assert memory.sources("alice")[0].title == "Renamed"


def test_someone_elses_email_never_changes_the_users_facts(memory: Memory, llm: RecordingLLM) -> None:
    memory.add("I live in Tokyo, which is in the USA.", user_id="alice", session_id="chat-1")
    result = memory.add_source("mail-1", EMAIL, user_id="alice", kind="email", title="Moving!", author="Anna")
    assert result.update.ended_facts == [] and result.update.preference_changes == []
    assert "user RESIDES_AT Tokyo" in facts(memory)
    assert "Anna RESIDES_AT Kobe" in facts(memory)
    assert memory.preferences("alice") == []
    prompt = llm.prompts[-1]
    assert 'the email "Moving!" by Anna' in prompt and '"ended" and "preferences" are always empty' in prompt
    tools = MemoryTools(memory.client, session_id="chat-9", user_id="alice")
    assert "sources said 1x" in tools.get_entity_relations("Kobe")
    assert "Anna RESIDES_AT Kobe (from a source)" in memory.search("Kobe", user_id="alice").entities[0].facts


def test_deleting_a_note_forgets_only_what_it_taught(memory: Memory) -> None:
    memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice", session_id="chat-1")
    memory.add("I live in Tokyo, which is in the USA.", user_id="alice", session_id="chat-1")
    memory.add_source("note-1", NOTE, user_id="alice", kind="note")
    memory.add_source("note-2", MOVED_NOTE, user_id="alice", kind="note")
    assert "user RESIDES_AT Osaka" in facts(memory) and "user RESIDES_AT Tokyo" not in facts(memory)

    removed = memory.delete_source("note-2", user_id="alice")
    assert (removed.facts_removed, removed.facts_restored, removed.entities_removed) == (1, 1, ["Osaka"])
    assert "user RESIDES_AT Tokyo" in facts(memory) and "user RESIDES_AT Osaka" not in facts(memory)
    tokyo = [f for f in memory.facts("alice") if str(f) == "user RESIDES_AT Tokyo"][0]
    assert tokyo.valid_until is None and tokyo.ended is None

    # The chat said the same as note-1: deleting the note keeps the facts, with the chat's support.
    removed = memory.delete_source("note-1", user_id="alice")
    assert removed.facts_removed == 0 and removed.entities_removed == []
    anna = [f for f in memory.facts("alice") if str(f) == "Anna SIBLING_OF user"][0]
    assert (anna.support, anna.user_support) == (1, 1)
    assert memory.sources("alice") == []


def test_editing_a_note_replaces_what_it_taught(memory: Memory) -> None:
    memory.add_source("note-1", NOTE, user_id="alice", kind="note")
    result = memory.add_source("note-1", "I live in Tokyo, which is in the USA.", user_id="alice", kind="note")
    assert result.changed and result.removed is not None and result.removed.facts_removed == 2
    assert facts(memory) == {"user RESIDES_AT Tokyo", "Tokyo LOCATED_IN USA"}
    assert sorted(result.removed.entities_removed) == ["Anna", "Hotel Granvia"]
    [source] = memory.sources("alice")
    assert source.parts == 1


def test_learning_later_a_part_at_a_time(memory: Memory, llm: RecordingLLM) -> None:
    text = NOTE + "\n\n" + "I live in Tokyo, which is in the USA."
    result = memory.add_source("doc-1", text, user_id="alice", kind="document", extract=False, part_chars=80)
    assert len(result.parts) == 2 and llm.calls == [] and facts(memory) == set()
    assert memory.sources("alice")[0].pending == 2
    memory.learn_source("doc-1", user_id="alice", limit=1)
    assert "Anna SIBLING_OF user" in facts(memory) and "user RESIDES_AT Tokyo" not in facts(memory)
    memory.learn_source("doc-1", user_id="alice")
    assert "user RESIDES_AT Tokyo" in facts(memory) and memory.sources("alice")[0].pending == 0
    assert memory.learn_source("doc-1", user_id="alice").relations == []
    with pytest.raises(KeyError):
        memory.learn_source("doc-404", user_id="alice")


def test_sources_are_kept_apart_from_chats_and_users(memory: Memory) -> None:
    memory.add("Hello.", user_id="alice", session_id="chat-1")
    memory.add_source("note-1", NOTE, user_id="alice", kind="note")
    memory.add_source("note-1", "I live in Tokyo, which is in the USA.", user_id="bob", kind="note")
    assert [c.session_id for c in memory.client.short_term.list_conversations("alice")] == ["chat-1"]
    assert "user RESIDES_AT Tokyo" not in facts(memory, "alice")
    assert [s.id for s in memory.sources("bob")] == ["note-1"]
    with pytest.raises(ValueError):
        memory.add("Sneaky.", user_id="alice", session_id="source:alice:note-1")
    with pytest.raises(ValueError):
        memory.add_source("note-2", "  \n ", user_id="alice")


def test_the_viewer_names_sources(memory: Memory) -> None:
    when = datetime(2026, 5, 1, tzinfo=timezone.utc)
    memory.add("My sister Anna recommended Hotel Granvia.", user_id="alice", session_id="chat-1")
    memory.add_source("mail-1", EMAIL, user_id="alice", kind="email", title="Moving!", author="Anna", created_at=when)
    steps = memory.graph_data("alice")["chats"]
    assert [(s["id"], s["source"]) for s in steps] == [
        ("source:alice:mail-1", 'email "Moving!" from Anna'), ("chat-1", None)]


def test_split_into_parts() -> None:
    assert split_into_parts("  \n\n ") == []
    assert split_into_parts("One.\n\nTwo.\r\n\r\nThree.") == ["One.\n\nTwo.\n\nThree."]
    assert split_into_parts("One.\n\nTwo.", max_chars=6) == ["One.", "Two."]
    # A long paragraph is cut between sentences, then between words.
    assert split_into_parts("Aa bb. Cc dd. Ee ff.", max_chars=13) == ["Aa bb. Cc dd.", "Ee ff."]
    assert split_into_parts("aaaa bbbb cccc", max_chars=9) == ["aaaa bbbb", "cccc"]
    assert split_into_parts("abcdefghij", max_chars=4) == ["abcd", "efgh", "ij"]


def test_a_move_in_a_note_sees_the_users_own_facts(memory: Memory, llm: RecordingLLM) -> None:
    # "I moved to Osaka" doesn't name Tokyo; the extractor is still shown "user RESIDES_AT Tokyo" to end.
    memory.add("I live in Tokyo, which is in the USA.", user_id="alice", session_id="chat-1")
    memory.add_source("note-1", MOVED_NOTE, user_id="alice", kind="note")
    assert "user RESIDES_AT Tokyo" in llm.prompts[-1]


class EmptyFirst(RecordingLLM):
    """Sends empty replies for the first `empty` calls, then answers as scripted."""

    def __init__(self, rules, empty: int) -> None:
        super().__init__(rules)
        self.empty = empty

    def chat(self, messages, temperature=None):  # noqa: D102
        if self.empty:
            self.empty -= 1
            self.prompts.append(messages[0]["content"])
            return ""
        return super().chat(messages, temperature)


def test_an_empty_reply_is_asked_again_then_left_to_learn_later() -> None:
    with Memory(":memory:", llm=EmptyFirst([SISTER], empty=1), embedder=HashEmbedder()) as memory:
        result = memory.add_source("note-1", NOTE, user_id="alice", kind="note")
        assert result.update.errors == [] and "Anna SIBLING_OF user" in facts(memory)
    llm = EmptyFirst([SISTER], empty=2)
    with Memory(":memory:", llm=llm, embedder=HashEmbedder()) as memory:
        result = memory.add_source("note-1", NOTE, user_id="alice", kind="note")
        assert len(result.update.errors) == 1 and "empty reply" in result.update.errors[0]
        assert facts(memory) == set() and memory.sources("alice")[0].pending == 1
        memory.learn_source("note-1", user_id="alice")
        assert "Anna SIBLING_OF user" in facts(memory) and memory.sources("alice")[0].pending == 0


class StopsAt(HashEmbedder):
    """Fails on a later part's text, as a process killed between two parts would stop the save there."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def embed(self, text: str) -> list[float]:  # noqa: D102
        if self.marker in text:
            raise RuntimeError("stopped mid-save")
        return super().embed(text)


def test_a_save_stopped_part_way_is_saved_whole_next_time(tmp_path) -> None:
    text = " ".join(f"Sentence {i} of the trip note: we walked along the river to the old market." for i in range(1, 61))
    path = str(tmp_path / "memory.rl")
    with Memory(path, llm=ScriptedLLM([]), embedder=StopsAt("Sentence 40 ")) as m:
        with pytest.raises(RuntimeError):
            m.add_source("note-1", text, user_id="alice", kind="note", extract=False)
    with Memory(path, llm=ScriptedLLM([]), embedder=HashEmbedder()) as m:
        again = m.add_source("note-1", text, user_id="alice", kind="note", extract=False)
        assert len(again.parts) >= 2, "saved whole again, not taken for unchanged"
        source = m.sources("alice")[0]
        assert source.parts == len(again.parts)
        assert source.pending == source.parts
        assert source.content_hash
