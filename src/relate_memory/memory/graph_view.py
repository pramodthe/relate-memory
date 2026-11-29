"""Draw one user's knowledge graph as an interactive web page.

    html = knowledge_graph_html(memory.db, "alice", include_ended=True)

The page shows what memory knows: people, places and things, linked through
their fact nodes, `(Anna)-[:SUBJECT_OF]->(RECOMMENDED)-[:OBJECT]->(Hotel
Granvia)`, and optionally the user's preferences and the messages that stated
each fact. It can be dragged, zoomed and searched; clicking a node shows its
properties. Drawing uses neo4j-viz (through Relate's `relate.viz` helper).
"""

from __future__ import annotations

from typing import Any

from relate.viz import to_visualization_graph

from relate_memory.graph import Database

from . import graph_view_cypher as cypher
from .analytics import GraphAnalysis

# What each kind of node is captioned with (the property shown on the node).
CAPTIONS = {"Entity": "name", "Fact": "type", "Preference": "preference", "User": "id"}
# Long lists of numbers, useless on screen and heavy in the page.
HIDDEN_PROPERTIES = {"embedding", "task_embedding", "alias_keys"}
ENDED_COLOR = "#C8C8C8"
# Answers (reasoning traces), by the user's verdict: 👍, 👎, none.
TRACE_COLORS = {"up": "#2E9E5B", "down": "#D64545", None: "#8C8C99"}
# With topics: one color per topic (repeating after ten), the user in slate, facts in light grey.
TOPIC_COLORS = ["#4C8BF5", "#34A853", "#F29900", "#9C5BD6", "#E5508A",
                "#12A4AF", "#D9534F", "#8D6E63", "#7CB342", "#5C6BC0"]
USER_COLOR = "#607D8B"
FACT_COLOR = "#B0BEC5"


def topic_color(community: int | None) -> str:
    """Return the color of a topic (Louvain community) in the graph view; the user's for None."""
    return USER_COLOR if community is None else TOPIC_COLORS[community % len(TOPIC_COLORS)]  # ended facts and preferences are drawn grey


def knowledge_graph_html(
    db: Database,
    user_id: str,
    include_ended: bool = False,
    include_preferences: bool = True,
    include_messages: bool = False,
    include_traces: bool = False,
    limit: int = 300,
    height: int = 600,
    topics: GraphAnalysis | None = None,
) -> str | None:
    """Return one user's knowledge graph as a standalone HTML page.

    Only this user's nodes are drawn. Facts are nodes of their own (labelled
    with their type, e.g. RECOMMENDED); an ended fact or preference is grey
    and says "(ended)", with an arrow to the one that replaced it.

    Args:
        db: The memory database.
        user_id: Whose memory, e.g. "default".
        include_ended: Also draw facts and preferences that are no longer true.
        include_preferences: Draw the user's preferences.
        include_messages: Draw the messages that stated each fact (captioned
            with their first words; click one to read it all).
        include_traces: Draw the latest answers (reasoning memory, at most
            30): each question, its tool rounds and the entities they looked
            up; green if the user marked it right (👍), red if wrong (👎).
        limit: The most rows read per part (facts, preferences, messages),
            e.g. 300; a large memory is cut, not drawn whole.
        height: The drawing's height in pixels.
        topics: The user's graph analysis (analytics.analyze_user); when
            given, each entity is colored by its topic and sized by its
            importance (PageRank), and facts are drawn small and grey.

    Returns:
        The HTML page, or None if this user's memory has nothing to draw yet.
    """
    params: dict[str, Any] = {"user_id": user_id, "include_ended": include_ended, "limit": limit}
    rows = db.run_raw(cypher.FACTS, **params)
    if include_preferences:
        rows += db.run_raw(cypher.PREFERENCES, **params)
    if include_messages:
        rows += db.run_raw(cypher.MESSAGES, **params)
    if include_traces:
        rows += db.run_raw(cypher.TRACES, **params)
    try:
        graph = to_visualization_graph(rows, node_caption=CAPTIONS)
    except ValueError:  # no nodes or relationships at all
        return None
    for node in graph.nodes:
        for key in HIDDEN_PROPERTIES & node.properties.keys():
            del node.properties[key]
        labels = node.properties.get("labels", [])
        if "Message" in labels:  # its first words, quoted, so it can't be mistaken for an entity
            text = str(node.properties.get("content", ""))
            node.caption = f'"{text[:30]}…"' if len(text) > 30 else f'"{text}"'
        if "ReasoningTrace" in labels:  # the question, and the user's verdict as its color
            text = str(node.properties.get("task", ""))
            node.caption = f"? {text[:30]}…" if len(text) > 30 else f"? {text}"
            node.color = TRACE_COLORS.get(node.properties.get("feedback"), TRACE_COLORS[None])
        if "ReasoningStep" in labels:
            node.caption = f"step {node.properties.get('step_number', '')}"
        if ("Fact" in labels or "Preference" in labels) and node.properties.get("valid_until") is not None:
            node.caption = f"{node.caption} (ended)"
            node.color = ENDED_COLOR
    if topics is not None:
        _color_by_topic(graph, topics)
    # neo4j-viz returns an IPython HTML object; .data is the page itself.
    return graph.render(width="100%", height=f"{height}px").data


def _color_by_topic(graph: Any, analysis: GraphAnalysis) -> None:
    # Entities: the topic's color, and a size that grows with importance; every
    # entity is big enough to show its name (the user, the biggest, is capped
    # so the rest stay readable). Facts: small and grey. The legend lists the
    # topics in their colors, instead of the default one by node label.
    found = {e.id: e for e in analysis.entities}
    top = max((e.pagerank for e in analysis.entities if e.community is not None), default=0.0) or 1.0
    for node in graph.nodes:
        labels = node.properties.get("labels", [])
        entity = found.get(node.properties.get("id")) if "Entity" in labels else None
        if entity is not None:
            node.color = topic_color(entity.community)
            node.size = 24 + 26 * min(1.0, (entity.pagerank / top) ** 0.5)
            node.caption_size = 2
            node.properties["importance"] = round(entity.pagerank, 3)
            node.properties["topic"] = None if entity.community is None else entity.community + 1
        elif "Fact" in labels and node.properties.get("valid_until") is None:
            node.color = FACT_COLOR
            node.size = 8
    legend = {"you": USER_COLOR}
    for community in analysis.communities:
        if len(community.members) > 1:
            name = f"Topic {community.id + 1}: {community.members[0]}"
            legend[name[:32] + ("…" if len(name) > 32 else "")] = topic_color(community.id)
    legend["fact"] = FACT_COLOR
    graph.set_legend(nodes=legend)
