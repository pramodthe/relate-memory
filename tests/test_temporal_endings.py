"""When a fact ends, and when it is current again, with messages learned out of date order.

Each case is one a real phone's memory got wrong: a receipt's street and city replacing each other, an older note
ending a newer fact (ending before it started), an older note bringing an ended fact back with a later start, and a
fact's start depending on which of two notes was learned first, and a start (or a coming back) that stayed after the
note that gave it was forgotten.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from relate_memory import Memory

from .conftest import HashEmbedder, ScriptedLLM, entity, fact

RECEIPT = ("BOOTS PHARMACY | North Street, Brighton", {
    "entities": [entity("Boots Pharmacy", "ORGANIZATION"), entity("North Street", "LOCATION"), entity("Brighton", "LOCATION")],
    "relations": [fact("Boots Pharmacy", "HEADQUARTERS_AT", "North Street", "North Street, Brighton"),
                  fact("Boots Pharmacy", "HEADQUARTERS_AT", "Brighton", "North Street, Brighton")],
})
IN_LEEDS = ("Acme's office is in Leeds", {
    "entities": [entity("Acme", "ORGANIZATION"), entity("Leeds", "LOCATION")],
    "relations": [fact("Acme", "HEADQUARTERS_AT", "Leeds", "Acme's office is in Leeds")],
})
TO_YORK = ("Acme moved its office to York", {
    "entities": [entity("Acme", "ORGANIZATION"), entity("York", "LOCATION")],
    "relations": [fact("Acme", "HEADQUARTERS_AT", "York", "Acme moved its office to York")],
})
LIVE_IN_HOVE = ("I live in Hove", {
    "entities": [entity("user", "PERSON"), entity("Hove", "LOCATION")],
    "relations": [fact("user", "RESIDES_AT", "Hove", "I live in Hove")],
})
LEFT_HOVE = ("I don't live in Hove any more", {
    "ended": [{"source": "user", "type": "RESIDES_AT", "target": "Hove", "correction": False,
               "evidence": "I don't live in Hove any more"}],
})


def day(month: int, d: int) -> datetime:
    return datetime(2026, month, d, 12, tzinfo=timezone.utc)


@pytest.fixture
def memory():
    with Memory(":memory:", llm=ScriptedLLM([RECEIPT, IN_LEEDS, TO_YORK, LIVE_IN_HOVE, LEFT_HOVE]), embedder=HashEmbedder()) as m:
        yield m


def say(memory: Memory, text: str, at: datetime) -> None:
    memory.add([{"role": "user", "content": text, "created_at": at}], user_id="alice")


def one(memory: Memory, source: str, type_: str, target: str):
    return next(f for f in memory.facts("alice", include_ended=True) if (f.source, f.type, f.target) == (source, type_, target))


def test_a_street_and_its_city_in_one_message_are_both_current(memory: Memory) -> None:
    say(memory, RECEIPT[0], day(11, 20))
    assert one(memory, "Boots Pharmacy", "HEADQUARTERS_AT", "North Street").valid_until is None
    assert one(memory, "Boots Pharmacy", "HEADQUARTERS_AT", "Brighton").valid_until is None


def test_a_later_move_still_ends_the_old_place(memory: Memory) -> None:
    say(memory, IN_LEEDS[0], day(1, 10))
    say(memory, TO_YORK[0], day(3, 2))
    assert one(memory, "Acme", "HEADQUARTERS_AT", "Leeds").valid_until == day(3, 2)
    assert one(memory, "Acme", "HEADQUARTERS_AT", "York").valid_until is None


def test_an_older_message_cant_end_a_newer_fact(memory: Memory) -> None:
    say(memory, LIVE_IN_HOVE[0], day(10, 24))   # learned first
    say(memory, LEFT_HOVE[0], day(7, 5))        # an older note, learned later
    hove = one(memory, "user", "RESIDES_AT", "Hove")
    assert hove.valid_until is None
    assert hove.valid_from == day(10, 24)


def test_an_older_statement_doesnt_bring_an_ended_fact_back(memory: Memory) -> None:
    say(memory, LIVE_IN_HOVE[0], day(1, 10))
    say(memory, LEFT_HOVE[0], day(3, 2))
    say(memory, LIVE_IN_HOVE[0], day(2, 1))     # an older note, learned last: it was still true then
    hove = one(memory, "user", "RESIDES_AT", "Hove")
    assert hove.valid_until == day(3, 2)
    assert hove.valid_from == day(1, 10)
    say(memory, LIVE_IN_HOVE[0], day(4, 20))    # said again after it ended: current again
    assert one(memory, "user", "RESIDES_AT", "Hove").valid_until is None


def test_an_older_statement_moves_the_start_back(memory: Memory) -> None:
    say(memory, LIVE_IN_HOVE[0], day(3, 2))     # learned first
    say(memory, LIVE_IN_HOVE[0], day(1, 10))    # an older note, learned later
    assert one(memory, "user", "RESIDES_AT", "Hove").valid_from == day(1, 10)


def test_a_fact_back_after_it_ended_keeps_its_new_start(memory: Memory) -> None:
    say(memory, LIVE_IN_HOVE[0], day(1, 10))
    say(memory, LEFT_HOVE[0], day(3, 2))
    say(memory, LIVE_IN_HOVE[0], day(4, 20))    # back: current from 20 April
    say(memory, LIVE_IN_HOVE[0], day(2, 1))     # an older note: from the time before it ended
    hove = one(memory, "user", "RESIDES_AT", "Hove")
    assert hove.valid_until is None
    assert hove.valid_from == day(4, 20)


def note(memory: Memory, source_id: str, text: str, at: datetime) -> None:
    memory.add_source(source_id, text, "alice", kind="note", created_at=at)


def test_forgetting_the_note_that_first_said_it_moves_the_start(memory: Memory) -> None:
    note(memory, "a", LIVE_IN_HOVE[0], day(1, 10))
    note(memory, "b", LIVE_IN_HOVE[0], day(3, 2))
    memory.delete_source("a", "alice")
    assert one(memory, "user", "RESIDES_AT", "Hove").valid_from == day(3, 2)


def test_forgetting_the_note_that_brought_it_back_ends_it_again(memory: Memory) -> None:
    note(memory, "a", LIVE_IN_HOVE[0], day(1, 10))
    note(memory, "b", LEFT_HOVE[0], day(3, 2))
    note(memory, "c", LIVE_IN_HOVE[0], day(4, 20))   # back
    memory.delete_source("c", "alice")
    hove = one(memory, "user", "RESIDES_AT", "Hove")
    assert hove.valid_until == day(3, 2)
    assert hove.valid_from == day(1, 10)


FROM_LATER = ("From 9 January 2099 my home will be in Hove", {
    "entities": [entity("user", "PERSON"), entity("Hove", "LOCATION")],
    "relations": [dict(fact("user", "RESIDES_AT", "Hove", "From 9 January 2099 my home will be in Hove"), valid_from="2099-01-09")],
})
SINCE_JANUARY = ("I've lived in Hove since 10 January", {
    "entities": [entity("user", "PERSON"), entity("Hove", "LOCATION")],
    "relations": [dict(fact("user", "RESIDES_AT", "Hove", "I've lived in Hove since 10 January"), valid_from="2026-01-10")],
})


@pytest.fixture
def dated():
    with Memory(":memory:", llm=ScriptedLLM([LIVE_IN_HOVE, FROM_LATER, SINCE_JANUARY]), embedder=HashEmbedder()) as m:
        yield m


def test_a_start_the_message_gives_is_kept_and_isnt_current_yet(dated: Memory) -> None:
    say(dated, FROM_LATER[0], day(11, 20))
    assert one(dated, "user", "RESIDES_AT", "Hove").valid_from == datetime(2099, 1, 9, tzinfo=timezone.utc)
    assert not any(f.target == "Hove" for f in dated.facts("alice"))


def test_a_later_given_start_doesnt_move_an_earlier_one(dated: Memory) -> None:
    say(dated, LIVE_IN_HOVE[0], day(3, 2))
    say(dated, FROM_LATER[0], day(11, 20))
    assert one(dated, "user", "RESIDES_AT", "Hove").valid_from == day(3, 2)
    assert any(f.target == "Hove" for f in dated.facts("alice"))


def test_an_older_undated_statement_moves_a_given_start_back(dated: Memory) -> None:
    say(dated, FROM_LATER[0], day(11, 20))
    say(dated, LIVE_IN_HOVE[0], day(12, 1))
    assert one(dated, "user", "RESIDES_AT", "Hove").valid_from == day(12, 1)


def test_forgetting_the_note_that_gave_the_start_takes_it_back(dated: Memory) -> None:
    note(dated, "a", LIVE_IN_HOVE[0], day(3, 1))
    note(dated, "b", SINCE_JANUARY[0], day(3, 10))
    assert one(dated, "user", "RESIDES_AT", "Hove").valid_from.date() == day(1, 10).date()
    dated.delete_source("b", "alice")
    assert one(dated, "user", "RESIDES_AT", "Hove").valid_from == day(3, 1)


# A move announced for later: the old home stays current until the new one starts (planned endings).
def _later(year: int) -> tuple:
    text = f"From 9 January {year} my home will be in Leeds"
    return (text, {
        "entities": [entity("user", "PERSON"), entity("Leeds", "LOCATION")],
        "relations": [dict(fact("user", "RESIDES_AT", "Leeds", text), valid_from=f"{year}-01-09")],
        "ended": [{"source": "user", "type": "RESIDES_AT", "target": "Hove", "correction": False, "evidence": text}],
    })


TO_LEEDS_LATER = _later(2099)
TO_LEEDS_PAST = _later(2021)


@pytest.fixture
def moving():
    with Memory(":memory:", llm=ScriptedLLM([LIVE_IN_HOVE, TO_LEEDS_LATER, TO_LEEDS_PAST]), embedder=HashEmbedder()) as m:
        yield m


def homes(memory: Memory) -> list[str]:
    return sorted(f.target for f in memory.facts("alice") if f.type == "RESIDES_AT")


def test_a_move_announced_for_later_keeps_the_old_home_until_then(moving: Memory) -> None:
    say(moving, LIVE_IN_HOVE[0], day(3, 2))
    say(moving, TO_LEEDS_LATER[0], day(11, 20))
    assert one(moving, "user", "RESIDES_AT", "Hove").valid_until is None
    assert homes(moving) == ["Hove"]


def test_a_planned_ending_ends_the_old_home_on_the_new_ones_first_day(moving: Memory) -> None:
    say(moving, LIVE_IN_HOVE[0], datetime(2020, 3, 2, 12, tzinfo=timezone.utc))
    say(moving, TO_LEEDS_PAST[0], datetime(2020, 11, 20, 12, tzinfo=timezone.utc))
    hove = one(moving, "user", "RESIDES_AT", "Hove")
    assert hove.valid_until == datetime(2021, 1, 9, tzinfo=timezone.utc)
    assert hove.ended == "changed"
    assert hove.replaced_by is not None and "Leeds" in hove.replaced_by
    assert homes(moving) == ["Leeds"]


def test_forgetting_the_note_that_announced_the_move_drops_the_plan(moving: Memory) -> None:
    note(moving, "a", LIVE_IN_HOVE[0], day(3, 2))
    note(moving, "b", TO_LEEDS_LATER[0], day(11, 20))
    moving.delete_source("b", "alice")
    planned = moving.client.db.run("MATCH (f:Fact) WHERE f.ends_at IS NOT NULL RETURN count(f) AS n")[0]["n"]
    assert planned == 0
    assert homes(moving) == ["Hove"]


def test_a_home_ended_before_its_replacement_started_is_current_again(moving: Memory) -> None:
    say(moving, LIVE_IN_HOVE[0], day(3, 2))
    say(moving, TO_LEEDS_LATER[0], day(11, 20))
    # As relate-memory 0.3.0 left it: ended the day the later move was said.
    moving.client.db.run(
        "MATCH (f:Fact {type: 'RESIDES_AT'})-[:OBJECT]->(:Entity {name: 'Hove'}), (n:Fact {type: 'RESIDES_AT'})-[:OBJECT]->(:Entity {name: 'Leeds'}) "
        "SET f.valid_until = $at, f.ended = 'changed', f.ended_by_message = f.ends_by_message "
        "REMOVE f.ends_at, f.ends_for, f.ends_by_message MERGE (f)-[:SUPERSEDED_BY]->(n)", at=day(11, 20))
    assert homes(moving) == []
    assert moving.settle_endings("alice") == 0
    assert homes(moving) == ["Hove"]
