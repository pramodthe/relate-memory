"""The Google ADK integration, through a real ADK Runner with a scripted model (no API key).

Skipped when google-adk isn't installed (`pip install "relate-memory[adk]"`).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator

import pytest

pytest.importorskip("google.adk")

from google.adk.agents import LlmAgent  # noqa: E402
from google.adk.events import Event  # noqa: E402
from google.adk.memory.memory_entry import MemoryEntry  # noqa: E402
from google.adk.models.base_llm import BaseLlm  # noqa: E402
from google.adk.models.llm_request import LlmRequest  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService, Session  # noqa: E402
from google.adk.tools import preload_memory  # noqa: E402
from google.genai import types  # noqa: E402

from relate_memory import Memory  # noqa: E402
from relate_memory.integrations.adk import RelateMemoryService  # noqa: E402

APP = "test_app"
REQUESTS: list[LlmRequest] = []  # every request the scripted model got, to check its prompt


class ScriptedModel(BaseLlm):
    """An ADK model with fixed answers: asks memory about Anna for a hotel question, else says "Noted."."""

    model: str = "scripted"

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        REQUESTS.append(llm_request)
        results = [p.function_response for c in llm_request.contents for p in c.parts or [] if p.function_response]
        if results:  # the tool answered: say what it found
            text = "From memory: " + json.dumps(results[0].response)
        elif any("Which hotel" in (p.text or "") for c in llm_request.contents for p in c.parts or []):
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(
                id="call-1", name="get_entity_relations", args={"name": "Anna"}))]))
            return
        else:
            text = "Noted."
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part.from_text(text=text)]))


def prompt_text(request: LlmRequest) -> str:
    """Everything the model was shown: system instruction and contents."""
    parts = [str(request.config.system_instruction or "")]
    parts += [p.text or "" for c in request.contents for p in c.parts or []]
    return "\n".join(parts)


@pytest.fixture
def service(memory: Memory) -> RelateMemoryService:
    return RelateMemoryService(memory)


async def ask(runner: Runner, sessions: InMemorySessionService, user: str, text: str, session_id: str | None = None) -> str:
    """One turn through the runner; returns the final answer and the session id used."""
    if session_id is None:
        session_id = (await sessions.create_session(app_name=APP, user_id=user)).id
    answer = ""
    message = types.Content(role="user", parts=[types.Part.from_text(text=text)])
    async for event in runner.run_async(user_id=user, session_id=session_id, new_message=message):
        if event.content and event.content.parts and event.content.parts[0].text:
            answer = event.content.parts[0].text
    return answer


def make_runner(service: RelateMemoryService) -> tuple[Runner, InMemorySessionService]:
    agent = LlmAgent(
        name="assistant", model=ScriptedModel(), instruction="You are a helpful assistant.",
        tools=[preload_memory, *service.tools()], after_agent_callback=service.remember_turn,
    )
    sessions = InMemorySessionService()
    return Runner(agent=agent, app_name=APP, session_service=sessions, memory_service=service), sessions


def test_an_adk_agent_learns_in_one_chat_and_recalls_in_another(service: RelateMemoryService) -> None:
    REQUESTS.clear()
    runner, sessions = make_runner(service)

    async def scenario() -> str:
        await ask(runner, sessions, "alice", "My sister Anna recommended Hotel Granvia in Kyoto.")
        return await ask(runner, sessions, "alice", "Which hotel did my sister recommend?")

    answer = asyncio.run(scenario())
    user = service.user_id(APP, "alice")
    # Learned in the first chat (the callback saved the turn and extracted facts).
    assert "Anna RECOMMENDED Hotel Granvia" in [str(f) for f in service.memory.facts(user)]
    # Recalled in the second: preload_memory put the fact in the prompt, and the tool found it.
    hotel_request = next(r for r in REQUESTS if "Which hotel" in prompt_text(r))
    assert "Anna RECOMMENDED Hotel Granvia" in prompt_text(hotel_request)
    assert "Hotel Granvia" in answer
    # Reasoning memory: the turn was recorded with its tool call, which led to the answer.
    calls = service.memory.client.db.run("""
        MATCH (:User {id: $u})-[:HAS_TRACE]->(:ReasoningTrace {task: 'Which hotel did my sister recommend?'})
              -[:HAS_STEP]->(:ReasoningStep)-[:USES_TOOL]->(c:ToolCall)
        RETURN c.tool_name AS name, c.useful AS useful""", u=user)
    assert calls == [{"name": "get_entity_relations", "useful": True}]


def test_each_user_and_app_keeps_its_own_memory(memory: Memory) -> None:
    runner, sessions = make_runner(RelateMemoryService(memory))
    asyncio.run(ask(runner, sessions, "alice", "My sister Anna recommended Hotel Granvia in Kyoto."))
    service = RelateMemoryService(memory)
    found_bob = asyncio.run(service.search_memory(app_name=APP, user_id="bob", query="Hotel Granvia sister"))
    found_other_app = asyncio.run(service.search_memory(app_name="other_app", user_id="alice", query="Hotel Granvia sister"))
    found_alice = asyncio.run(service.search_memory(app_name=APP, user_id="alice", query="Hotel Granvia sister"))
    assert found_bob.memories == [] and found_other_app.memories == []
    assert any("Hotel Granvia" in e.content.parts[0].text for e in found_alice.memories)
    shared = RelateMemoryService(memory, share_across_apps=True)
    assert shared.user_id("any_app", "alice") == "alice"


def test_search_names_a_note_as_its_author(memory: Memory) -> None:
    service = RelateMemoryService(memory)
    user = service.user_id(APP, "alice")
    memory.add_source("note-1", "My sister Anna recommended Hotel Granvia.", user_id=user, kind="note", title="Kyoto")
    found = asyncio.run(service.search_memory(app_name=APP, user_id="alice", query="Hotel Granvia sister"))
    assert [e.author for e in found.memories if e.id] == ['note "Kyoto"']


def session_of(*turns: tuple[str, str]) -> Session:
    """An ADK session with these (author, text) events."""
    events = [Event(invocation_id=f"inv-{i}", author=author, content=types.Content(
        role="user" if author == "user" else "model", parts=[types.Part.from_text(text=text)]))
        for i, (author, text) in enumerate(turns)]
    return Session(id="s1", app_name=APP, user_id="alice", events=events)


def test_adding_a_session_again_saves_only_new_messages(service: RelateMemoryService) -> None:
    session = session_of(("user", "My sister Anna recommended Hotel Granvia in Kyoto."), ("assistant", "Noted."))
    asyncio.run(service.add_session_to_memory(session))
    asyncio.run(service.add_session_to_memory(session))
    session.events.append(Event(invocation_id="inv-9", author="user", content=types.Content(
        role="user", parts=[types.Part.from_text(text="Thanks!")])))
    asyncio.run(service.add_session_to_memory(session))
    user = service.user_id(APP, "alice")
    assert [m.content for m in service.memory.conversation(user, "s1")] == [
        "My sister Anna recommended Hotel Granvia in Kyoto.", "Noted.", "Thanks!"]


def test_search_gives_facts_first_then_dated_messages_with_ids(service: RelateMemoryService) -> None:
    asyncio.run(service.add_session_to_memory(session_of(("user", "My sister Anna recommended Hotel Granvia in Kyoto."))))
    found = asyncio.run(service.search_memory(app_name=APP, user_id="alice", query="Which hotel did my sister recommend?"))
    first, *messages = found.memories
    assert first.author == "memory" and "Anna RECOMMENDED Hotel Granvia" in first.content.parts[0].text
    assert messages and messages[0].author == "user" and messages[0].id and messages[0].timestamp
    asyncio.run(service.delete_memory(app_name=APP, user_id="alice", memory_id=messages[0].id))
    assert service.memory.conversation(service.user_id(APP, "alice"), "s1") == []


def test_explicit_memories_are_saved_as_the_users_words(service: RelateMemoryService) -> None:
    item = MemoryEntry(content=types.Content(parts=[types.Part.from_text(text="I'm allergic to peanuts.")]))
    asyncio.run(service.add_memory(app_name=APP, user_id="alice", memories=[item]))
    prefs = service.memory.preferences(service.user_id(APP, "alice"))
    assert [p.preference for p in prefs] == ["allergic to peanuts"]


def test_the_tools_are_memorys_own(service: RelateMemoryService) -> None:
    from relate_memory.agent.tool_specs import TOOL_SPECS
    names = [t.name for t in service.tools()]
    assert names == [s["function"]["name"] for s in TOOL_SPECS] and "summarize_conversation" in names
    assert "summarize_conversation" not in [t.name for t in service.tools(include_summary=False)]


def answered(service: RelateMemoryService, question: str, reply: str, calls=()) -> str:
    """Save a question and its answer for alice, record the turn; returns the trace id."""
    user = service.user_id(APP, "alice")
    saved = service.memory.add([{"role": "user", "content": question}, {"role": "assistant", "content": reply}],
                               user_id=user, session_id="s1", extract=False)
    return service.memory.record_turn(user, "s1", saved.messages[0], reply, list(calls))


def searched(service: RelateMemoryService, query: str) -> list[str]:
    found = asyncio.run(service.search_memory(app_name=APP, user_id="alice", query=query))
    return [e.content.parts[0].text for e in found.memories if e.author != "memory"]


def test_an_answer_marked_wrong_is_never_shown_again(service: RelateMemoryService) -> None:
    trace = answered(service, "Which hotel did my sister recommend?", "Your sister recommended Hotel Okura.")
    assert any("Okura" in t for t in searched(service, "Which hotel did my sister recommend?"))
    service.memory.set_feedback(service.user_id(APP, "alice"), trace, "down")
    assert not any("Okura" in t for t in searched(service, "Which hotel did my sister recommend?"))


def test_an_answer_marked_right_says_so(service: RelateMemoryService) -> None:
    trace = answered(service, "Which hotel did my sister recommend?", "Your sister recommended Hotel Granvia.")
    service.memory.set_feedback(service.user_id(APP, "alice"), trace, "up")
    assert any("Granvia" in t and "[the user confirmed this answer]" in t
               for t in searched(service, "Which hotel did my sister recommend?"))


def test_an_answer_built_on_a_changed_fact_is_marked_out_of_date(service: RelateMemoryService) -> None:
    from relate_memory.agent.tools import ToolCall
    memory, user = service.memory, service.user_id(APP, "alice")
    memory.add("I live in Tokyo, which is in the USA.", user_id=user, session_id="s0")
    fact = next(f for f in memory.facts(user) if str(f) == "Tokyo LOCATED_IN USA")
    call = ToolCall("get_entity_relations", '{"name": "Tokyo"}', "Tokyo LOCATED_IN USA", touched=["Tokyo"],
                    found=True, used_facts=[fact.id])
    answered(service, "Which country is Tokyo in?", "Tokyo is in the USA.", [call])
    memory.add("Correction: Tokyo is not in the USA, it's in Japan.", user_id=user, session_id="s0")
    answer = next(t for t in searched(service, "Which country is Tokyo in?") if t.startswith("Tokyo is in the USA."))
    assert "[out of date:" in answer and "Japan" in answer


def test_the_ready_made_agent_learns_recalls_and_reports_each_turn(service: RelateMemoryService) -> None:
    REQUESTS.clear()
    turns = []
    agent = service.agent(ScriptedModel(), instruction="You are a travel assistant.", on_remembered=turns.append)
    sessions = InMemorySessionService()
    runner = Runner(agent=agent, app_name=APP, session_service=sessions, memory_service=service)

    async def scenario() -> str:
        await ask(runner, sessions, "alice", "My sister Anna recommended Hotel Granvia in Kyoto.")
        return await ask(runner, sessions, "alice", "Which hotel did my sister recommend?")

    assert "Hotel Granvia" in asyncio.run(scenario())
    assert len(turns) == 2 and all(t.trace_id for t in turns)
    assert [c.name for c in turns[1].calls] == ["get_entity_relations"]
    prompt = prompt_text(REQUESTS[-1])
    assert "You are a travel assistant." in prompt and "How to use this memory:" in prompt
    assert "Anna RECOMMENDED Hotel Granvia" in prompt


def test_a_chat_adk_does_not_have_starts_with_memorys_copy_of_it(service: RelateMemoryService) -> None:
    first = "My sister Anna recommended Hotel Granvia in Kyoto."

    async def scenario() -> list[str]:
        sessions = InMemorySessionService()
        runner = Runner(agent=service.agent(ScriptedModel()), app_name=APP, session_service=sessions, memory_service=service)
        await service.open_session(sessions, app_name=APP, user_id="alice", session_id="chat-1")
        await ask(runner, sessions, "alice", first, session_id="chat-1")
        # A restart: a new session service, which has never seen chat-1.
        sessions = InMemorySessionService()
        runner = Runner(agent=service.agent(ScriptedModel()), app_name=APP, session_service=sessions, memory_service=service)
        session = await service.open_session(sessions, app_name=APP, user_id="alice", session_id="chat-1")
        REQUESTS.clear()
        await ask(runner, sessions, "alice", "Thanks!", session_id="chat-1")
        return [e.content.parts[0].text for e in session.events]

    assert asyncio.run(scenario())[:2] == [first, "Noted."]
    # The model saw the conversation so far, and memory kept each message once.
    assert any(p.text == first for c in REQUESTS[0].contents for p in c.parts or [])
    assert [m.content for m in service.memory.conversation(service.user_id(APP, "alice"), "chat-1")] == [
        first, "Noted.", "Thanks!", "Noted."]
