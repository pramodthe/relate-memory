"""Chat UI for the memory agent.

Run (from the project folder):  streamlit run demo/chat_app/app.py

The sidebar picks a user and one of their conversations. Each user's memory
is separate: they only ever see their own chats, entities and preferences.
"View" switches between the chat and a drawing of the user's knowledge graph.
"""

import html
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from relate_memory.agent import Agent
from relate_memory.config import LLMSettings, MemoryConfig
from relate_memory.ingestion import MemoryUpdate
from relate_memory.providers.llm import LLM
from relate_memory.memory import MemoryClient, StepRecord, format_call, new_session_id
from relate_memory.providers import HFTokenCounter, LocalEmbedder
from relate_memory.memory.analytics import analyze_user
from relate_memory.memory.graph_view import knowledge_graph_html, topic_color

# The project folder (this file is in demo/chat_app/): .env and memory.rl live there.
PROJECT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_DIR / ".env")
st.set_page_config(page_title="Relate Memory Chat")


# Streamlit re-runs this whole file on every click. cache_resource makes the
# memory database, the embedding model and the LLM client load only once.
# The Agent itself is cheap, so a new one is made for whichever user is chosen.
# The memory file allows one connection, so a released client is closed. After
# editing load_memory itself, restart the app: Streamlit keeps the old cached
# client open and the new one would find the file locked.
@st.cache_resource(on_release=lambda client: client.close())
def load_memory() -> MemoryClient:
    """Return the shared MemoryClient (opens memory.rl and loads models on first call)."""
    # The app runs its models locally: no embeddings API needed. The memory file
    # is in the project folder, whatever folder Streamlit was started from.
    return MemoryClient(
        MemoryConfig.from_env(database_path=os.getenv("RELATE_DATABASE") or PROJECT_DIR / "memory.rl"),
        embedder=LocalEmbedder(),
        tokens=HFTokenCounter(),
    )


@st.cache_resource
def load_llm() -> LLM:
    """Return the shared LLM client."""
    return LLM(LLMSettings.from_env())


def show_steps(steps: list[StepRecord]) -> None:
    """Show, under a reply, the tool calls that answered it (reasoning memory).

    ✓ the call found something; ★ it led to the answer (only ★ calls are
    reused for similar questions later). Nothing is shown for a reply made
    without tools.
    """
    calls = [(step.step_number, call) for step in steps for call in step.calls]
    if not calls:
        return
    rounds = len(steps)
    with st.expander(f"🔧 How this was answered: {len(calls)} tool calls in {rounds} round{'s' * (rounds > 1)}"):
        for number, call in calls:
            mark = "★ led to the answer" if call.useful else ("✓ found something" if call.found else "✗ found nothing")
            st.markdown(f"round {number} · `{format_call(call)}` · {mark}")
            st.code(call.result, language="text")


def save_feedback(user_id: str, trace_id: str, key: str) -> None:
    """Store the thumbs the user just clicked (1 = up, 0 = down, None = cleared)."""
    value = st.session_state.get(key)
    memory.reasoning.set_feedback(user_id, trace_id, {1: "up", 0: "down"}.get(value))


def show_feedback(user_id: str, trace_id: str | None, feedback: str | None) -> None:
    """Show 👍/👎 under a reply; after 👎, the stored facts the answer relied on.

    👎 keeps the answer from being reused as a past task, 👍 prefers it. Facts
    are not changed: the user corrects a wrong one by saying so in the chat.
    """
    if not trace_id:  # recording was off for this reply
        return
    key = f"feedback-{trace_id}"
    value = st.feedback(
        "thumbs", key=key, default={"up": 1, "down": 0}.get(feedback),
        on_change=save_feedback, args=(user_id, trace_id, key),
    )
    if value == 0:
        facts = memory.reasoning.facts_used(user_id, trace_id)
        if facts:
            listed = " · ".join(fact + ("" if current else " (no longer true)") for fact, current in facts)
            st.caption(f"This answer relied on: {listed}. If one is wrong, correct it in the chat, "
                       'e.g. "Actually, ...". This answer won\'t be reused.')
        else:
            st.caption("Its tools used no stored facts. Say in the chat what was wrong, and it will "
                       "be remembered. This answer won't be reused.")


def show_memory_update(update: MemoryUpdate) -> None:
    """Show small grey lines under the reply: what this turn added to long-term memory."""
    if update.entities:
        st.caption("Linked to: " + ", ".join(f"{e.name} ({e.type.lower()})" for e in update.entities))
    if update.relations:
        st.caption("Facts: " + " · ".join(f"{r.source} {r.type} {r.target}" for r in update.relations))
    for change in update.preference_changes:
        if change.action == "replaced" and change.replaced:
            st.caption(f"Preference changed: ~~{change.replaced.preference}~~ → {change.preference.preference}")
        elif change.action == "added":
            st.caption(f"Preference saved: {change.preference.preference}")
    for match in update.entity_matches:
        evidence = ", ".join(match.shared)
        if match.action == "merged":
            st.caption(f"Merged: {match.other} → {match.kept} (shared: {evidence})")
        else:
            st.caption(f"Maybe the same: {match.kept} ~ {match.other} (shared: {evidence})")
    for end in update.ended_facts:
        how = "corrected" if end.correction else "changed"
        new = f" → {end.replaced_by}" if end.replaced_by else ""
        st.caption(f"Fact {how}: ~~{end.fact}~~{new}")
    if update.dropped:
        st.caption("Not stored (not in the ontology): " + " · ".join(f"{r.source} {r.type} {r.target}" for r in update.dropped))
    if update.unsupported:
        st.caption("Not stored (no words in the message say it): " + " · ".join(update.unsupported))
    for error in update.errors:
        st.warning(f"Memory not updated for the {error}", icon="⚠️")


def show_knowledge_graph(user_id: str) -> None:
    """Draw the user's knowledge graph in the page, with options to show more."""
    st.title("Knowledge graph")
    columns = st.columns(5)
    show_topics = columns[0].toggle(
        "Topics", value=True,
        help="Graph analytics: each color is a topic (Louvain: groups of things linked more to each other "
             "than to the rest); bigger means more important (PageRank).",
    )
    include_ended = columns[1].toggle("Ended facts", help="Facts and preferences that changed or were corrected, in grey.")
    include_preferences = columns[2].toggle("Preferences", value=True)
    include_messages = columns[3].toggle("Messages", help="The messages that stated each fact.")
    include_traces = columns[4].toggle(
        "Answers", help="The latest answers (decision traces) and what their tools looked up: "
                        "green = you marked it right, red = wrong.",
    )
    st.caption(
        f"User '{user_id}'. Facts are nodes: (Anna) -SUBJECT_OF-> (RECOMMENDED) -OBJECT-> (Hotel Granvia). "
        "Drag to move, scroll to zoom, click a node to see its properties."
    )
    analysis = analyze_user(memory.db, user_id, save=False) if show_topics else None
    html = knowledge_graph_html(
        memory.db, user_id, include_ended=include_ended,
        include_preferences=include_preferences, include_messages=include_messages,
        include_traces=include_traces, topics=analysis,
    )
    if html is None:
        st.info("Nothing to draw yet: chat a little, and the people, places and facts will appear here.")
    else:
        # The page holds text from memory (names, messages). neo4j-viz writes "<" as
        # \u003c in its data, so that text can't close the script and run (tested).
        st.iframe(html, height=620)
        if analysis is not None and analysis.communities:
            show_topics_list(analysis)


def show_topics_list(analysis) -> None:
    """List the topics in their graph colors, and the most important entities."""
    important = [e for e in analysis.entities if e.community is not None][:6]
    st.markdown("**Most important** (PageRank): " + ", ".join(f"{e.name} ({e.pagerank:.2f})" for e in important))
    lines = []
    for c in analysis.communities:
        if len(c.members) < 2:
            continue  # one-entity topics add nothing to read
        names = ", ".join(html.escape(n) for n in c.members[:8]) + (" …" if len(c.members) > 8 else "")
        lines.append(f'<span style="color:{topic_color(c.id)}">●</span> <b>Topic {c.id + 1}</b>: {names}')
    if lines:
        # Names come from chats, so they are escaped before going into the HTML.
        st.markdown("<br>".join(lines), unsafe_allow_html=True)
    st.caption(f"Modularity {analysis.modularity:.2f}: how clearly the graph splits into topics "
               "(about 0.3 or more is a clear split). The user is linked to everything, so belongs to no topic.")


memory = load_memory()

with st.sidebar:
    view = st.radio("View", ["Chat", "Knowledge graph"], horizontal=True)

    # A stand-in for a real login: whoever is typed here is the user.
    user_id = st.text_input("User", value="default", help="Each user's memory is separate.").strip() or "default"
    agent = Agent(memory, load_llm(), user_id=user_id)

    # The chosen conversation lives in the page's state; switching user starts fresh.
    if st.session_state.get("user_id") != user_id:
        st.session_state["user_id"] = user_id
        st.session_state.pop("session_id", None)
        st.session_state.pop("last_sent", None)

    if st.button("New chat", use_container_width=True):
        st.session_state["session_id"] = new_session_id()
        st.session_state.pop("last_sent", None)

    conversations = memory.short_term.list_conversations(user_id)
    if "session_id" not in st.session_state:
        # Open the most recent conversation, or a new one for a new user.
        st.session_state["session_id"] = conversations[0].session_id if conversations else new_session_id()
    session_id = st.session_state["session_id"]

    if conversations:
        ids = [c.session_id for c in conversations]
        titles = {c.session_id: c.title[:40] for c in conversations}
        if session_id not in ids:  # a new chat that has no messages yet
            ids.insert(0, session_id)
            titles[session_id] = "(new chat)"
        session_id = st.radio(
            "Your chats", ids, index=ids.index(session_id), format_func=lambda sid: titles[sid]
        )
        st.session_state["session_id"] = session_id

    show_prompt = st.toggle("Show what was sent to the LLM")

    # "Maybe the same" pairs: memory wasn't sure two entities are one, so it asks.
    pending = memory.long_term.resolver.pending(user_id)
    if pending:
        with st.expander(f"Maybe the same? ({len(pending)})", expanded=True):
            st.caption("Memory wasn't sure these are one thing, so it kept both. Your answer is remembered.")
            for pair in pending:
                st.markdown(f"**{pair.a_name} = {pair.b_name}?**")
                if pair.shared:
                    st.caption("Why: both " + ", ".join(pair.shared))
                for name, facts in ((pair.a_name, pair.a_facts), (pair.b_name, pair.b_facts)):
                    st.caption(f"{name}: " + (" · ".join(facts) or "no other facts"))
                same, different = st.columns(2)
                key = f"{pair.a_id}-{pair.b_id}"
                if same.button("Same", key=f"same-{key}", use_container_width=True):
                    memory.long_term.resolver.settle(user_id, pair.a_id, pair.b_id, same=True)
                    st.rerun()
                if different.button("Different", key=f"different-{key}", use_container_width=True):
                    memory.long_term.resolver.settle(user_id, pair.a_id, pair.b_id, same=False)
                    st.rerun()

    # Reasoning memory: how this user's answers were found.
    with st.expander("How the agent works (reasoning memory)"):
        stats = memory.reasoning.tool_stats(user_id)
        if not stats:
            st.caption("No tools used yet.")
        for tool in stats:
            st.caption(
                f"**{tool.name}**: {tool.total_calls} calls, {tool.failed_calls} errors, "
                f"{tool.found_rate:.0%} found something, {tool.avg_duration_ms:.0f} ms avg"
            )
        touched = memory.reasoning.most_touched(user_id, limit=5)
        if touched:
            st.caption("Most used memories: " + ", ".join(f"{e['name']} ({e['times']})" for e in touched))
        right, wrong = memory.reasoning.feedback_counts(user_id)
        if right or wrong:
            st.caption(f"Your verdicts on answers: {right} 👍 · {wrong} 👎")
    if st.button("Delete this chat"):
        memory.short_term.delete_conversation(user_id, session_id)
        memory.reasoning.delete_session_traces(user_id, session_id)
        st.session_state.pop("session_id", None)
        st.session_state.pop("last_sent", None)
        st.rerun()

if view == "Knowledge graph":
    show_knowledge_graph(user_id)
    st.stop()  # the chat below is not drawn in this view

st.title("Relate Memory Chat")
st.caption(f"{agent.llm.settings.model} · user '{user_id}' · session {session_id[:8]}")

# The history shown here is read from the memory graph, not kept in the page: the
# messages, and under each reply the tool calls that answered it.
steps_by_question = memory.reasoning.session_steps(user_id, session_id)
feedback_by_question = memory.reasoning.session_feedback(user_id, session_id)
question_id = None
for message in memory.short_term.get_conversation(user_id, session_id):
    with st.chat_message(message.role):
        st.markdown(message.content)
        if message.role == "assistant" and question_id:
            show_steps(steps_by_question.get(question_id, []))
            answer = feedback_by_question.get(question_id)
            show_feedback(user_id, answer.trace_id if answer else None, answer.feedback if answer else None)
    if message.role == "user":
        question_id = message.id

if text := st.chat_input("Type a message"):
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                turn = agent.handle_turn(session_id, text)
            st.markdown(turn.reply)
            show_steps(turn.steps)
            show_feedback(user_id, turn.trace_id, None)
            show_memory_update(turn.memory_update)
            st.session_state["last_sent"] = turn.messages_sent
        except Exception as error:  # wrong key, wrong model, network...
            st.error(f"LLM error: {error}")

if show_prompt and "last_sent" in st.session_state:
    with st.expander("Last exchange with the LLM", expanded=True):
        for sent in st.session_state["last_sent"]:
            st.markdown(f"**{sent['role']}**")
            if sent.get("content"):
                st.code(sent["content"], language="markdown")
            for call in sent.get("tool_calls", []):  # the LLM asking for a tool
                st.code(f"→ {call['function']['name']}({call['function']['arguments']})", language="text")
