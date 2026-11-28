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

# What each kind of node is captioned with (the property shown on the node).
CAPTIONS = {"Entity": "name", "Fact": "type", "Preference": "preference", "User": "id"}
# Long lists of numbers, useless on screen and heavy in the page.
HIDDEN_PROPERTIES = {"embedding", "task_embedding", "alias_keys"}
ENDED_COLOR = "#C8C8C8"  # ended facts and preferences are drawn grey


def knowledge_graph_html(
    db: Database,
    user_id: str,
    include_ended: bool = False,
    include_preferences: bool = True,
    include_messages: bool = False,
    limit: int = 300,
    height: int = 600,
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
        limit: The most rows read per part (facts, preferences, messages),
            e.g. 300; a large memory is cut, not drawn whole.
        height: The drawing's height in pixels.

    Returns:
        The HTML page, or None if this user's memory has nothing to draw yet.
    """
    params: dict[str, Any] = {"user_id": user_id, "include_ended": include_ended, "limit": limit}
    rows = db.run_raw(cypher.FACTS, **params)
    if include_preferences:
        rows += db.run_raw(cypher.PREFERENCES, **params)
    if include_messages:
        rows += db.run_raw(cypher.MESSAGES, **params)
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
        if ("Fact" in labels or "Preference" in labels) and node.properties.get("valid_until") is not None:
            node.caption = f"{node.caption} (ended)"
            node.color = ENDED_COLOR
    # neo4j-viz returns an IPython HTML object; .data is the page itself.
    return graph.render(width="100%", height=f"{height}px").data
