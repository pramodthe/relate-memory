"""The memory graph viewer: one user's memory as an interactive graph, in one web page.

    html = memory.graph_html("alice")     # the page, to save, serve or show in a notebook
    memory.show_graph("alice")            # write it to a file and open it in the browser

The page shows the people, places and things memory knows, linked by the facts
about them; facts that changed or were corrected (dashed, with what replaced
them); the user's preferences; and, for anything clicked, the words it came
from, with the chat and date. A timeline shows memory as it was after each chat.

It is one self-contained file (no network, no libraries), and the Kotlin
package fills in the same page from the same data (graphHtml), so it looks the
same in a browser, a notebook, Streamlit and an Android app's WebView.
"""

from __future__ import annotations

import json
import tempfile
import webbrowser
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any

from relate_memory.graph import Database
from relate_memory.memory import graph_view_cypher as cypher
from relate_memory.memory.sources import label as source_label

# The name memory gives the user's own entity.
USER_ENTITY = "user"


def _time(value: Any) -> str | None:
    """An ISO 8601 time, as the page reads it; None stays None."""
    if value is None:
        return None
    return value.isoformat() if isinstance(value, datetime) else str(value)


def graph_data(db: Database, user_id: str) -> dict[str, Any]:
    """Return one user's memory as the viewer's data (what the page draws).

    Reads everything of this user: their entities, all facts (current and
    ended), preferences, chats and the "maybe the same" pairs. Not limited, so
    a very large memory makes a large page.

    Args:
        db: The memory's database, e.g. memory.client.db.
        user_id: Whose memory, e.g. "alice".

    Returns:
        A JSON-ready dict: "user"; "entities" (id, name, type, aliases,
        importance and topic if graph analytics ran, else None, and "you" for
        the user's own entity); "facts" (id, type, source and target entity
        ids, validFrom, validUntil, ended ("changed"/"corrected"/None),
        replacedBy, confidence, and the first message that stated it: quote,
        message, saidAt, chat); "preferences" (likewise); "chats" (id, first
        message time, and "source": how to name it if it is a note, document or
        email, e.g. 'note "Kyoto trip"', else None; oldest first); "answers" (the latest 30 answers: question,
        answer, feedback ("up"/"down"/None), chat, when asked, and the ids of
        the entities their tools looked up); "maybeSame" (pairs of entity ids
        memory is unsure about); "mentionedOnly" (names of entities without facts).
        Lists are empty when memory knows nothing yet.
    """
    params = {"user_id": user_id}
    entities = db.run(cypher.VIEW_ENTITIES, **params)
    facts = db.run(cypher.VIEW_FACTS, **params)
    with_facts = {f["source"] for f in facts} | {f["target"] for f in facts if f["target"]}
    return {
        "user": user_id,
        "entities": [
            {"id": e["id"], "name": e["name"], "type": e["type"], "aliases": list(e["aliases"] or []),
             "importance": e["importance"], "topic": e["topic"], "you": e["name"] == USER_ENTITY}
            for e in entities if e["id"] in with_facts
        ],
        "facts": [
            {"id": f["id"], "type": f["type"], "source": f["source"], "target": f["target"], "value": f["value"],
             "validFrom": _time(f["valid_from"]), "validUntil": _time(f["valid_until"]), "ended": f["ended"],
             "replacedBy": f["replaced_by"], "confidence": f["confidence"], "quote": f["quote"],
             "message": f["message"], "saidAt": _time(f["said_at"]), "chat": f["chat"]}
            for f in facts
        ],
        "preferences": [
            {"id": p["id"], "category": p["category"], "text": p["text"], "context": p["context"],
             "validFrom": _time(p["valid_from"]), "validUntil": _time(p["valid_until"]), "replacedBy": p["replaced_by"],
             "quote": p["quote"], "message": p["message"], "saidAt": _time(p["said_at"]), "chat": p["chat"]}
            for p in db.run(cypher.VIEW_PREFERENCES, **params)
        ],
        "chats": [
            {"id": c["chat"], "at": _time(c["first"]),
             "source": source_label(c["kind"], c["title"], c["author"]) if c["is_source"] else None}
            for c in db.run(cypher.VIEW_CHATS, **params)
        ],
        "answers": [
            {"id": a["id"], "question": a["question"], "answer": a["answer"], "feedback": a["feedback"],
             "chat": a["chat"], "at": _time(a["at"]), "touched": sorted(a["touched"] or [])}
            for a in db.run(cypher.VIEW_ANSWERS, **params)
        ],
        "maybeSame": [{"a": p["a"], "b": p["b"]} for p in db.run(cypher.VIEW_MAYBE_SAME, **params)],
        "mentionedOnly": sorted(e["name"] for e in entities if e["id"] not in with_facts and e["name"] != USER_ENTITY),
    }


def graph_page(data: dict[str, Any], *, title: str = "Memory graph", theme: str | None = None,
               embedded: bool = False) -> str:
    """Return the viewer page for some graph data (from graph_data).

    Args:
        data: The graph data, e.g. graph_data(db, "alice").
        title: Shown top left, e.g. "Alice's memory".
        theme: "light" or "dark"; None follows the viewer's system setting.
        embedded: True hides the title bar's text (when the page sits inside an app).

    Returns:
        The page, one HTML document with the data in it.

    Raises:
        ValueError: If theme is not "light", "dark" or None.
    """
    if theme not in (None, "light", "dark"):
        raise ValueError(f'theme must be "light", "dark" or None, not {theme!r}')
    template = resources.files("relate_memory.viewer").joinpath("memory_graph.html").read_text(encoding="utf-8")
    # "</" inside the data would end the page's script early.
    as_js = lambda value: json.dumps(value, ensure_ascii=False).replace("</", "<\\/")  # noqa: E731
    options = {"title": title, "theme": theme, "embedded": embedded}
    return template.replace("/*__DATA__*/null", as_js(data), 1).replace("/*__OPTIONS__*/{}", as_js(options), 1)


def show(html: str, path: str | Path | None = None) -> Path:
    """Write a viewer page to a file and open it in the default browser.

    Args:
        html: The page, e.g. memory.graph_html("alice").
        path: Where to write it; None makes a temporary file.

    Returns:
        The file written.
    """
    if path is None:
        with tempfile.NamedTemporaryFile("w", suffix=".html", prefix="memory-graph-", delete=False, encoding="utf-8") as f:
            f.write(html)
            target = Path(f.name)
    else:
        target = Path(path)
        target.write_text(html, encoding="utf-8")
    webbrowser.open(target.resolve().as_uri())
    return target
