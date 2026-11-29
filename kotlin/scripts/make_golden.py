"""Record what the Python package outputs for fixed inputs, for the Kotlin parity test.

The Kotlin port must give the same prompts, parsing, ranking and formatting.
This script runs the Python code on fixed inputs and writes the results to
core/src/test/resources/golden.json; GoldenParityTest checks Kotlin against
it. Run it from the repo root after changing either side:

    python kotlin/scripts/make_golden.py
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from relate_memory.agent.prompts import SYSTEM_PROMPT, TOOLS_GUIDE
from relate_memory.ingestion.extractor import EntityExtractor, normalize_value, parse_extraction, supported_by
from relate_memory.ingestion.prompts import entity_types_section, relation_types_section, value_types_section
from relate_memory.memory import (
    Entity, EntitySearchResult, Message, PastTask, Preference, Relation, ToolCallRecord, Trace, format_call,
    normalize_relation_type, out_of_date_note, past_tasks_block,
)
from relate_memory.memory.context import _line, _time_ago
from relate_memory.memory.conversations import SEARCH_MODES, rank_candidates
from relate_memory.memory.preferences import _numbers, preferences_block
from relate_memory.memory.reasoning import _shorten
from relate_memory.memory.entities import search_words
from relate_memory.memory.sources import Source, label as source_label, split_into_parts
from relate_memory.agent.tools import _who_said
from relate_memory.memory.resolution import contains_words, decide, judge_alias, judge_role, keep_on_same, name_words
from relate_memory.ontology import load_ontology
from relate_memory.providers import ApproxTokenCounter
from relate_memory.text import has_word, split_into_chunks, words

OUT = Path(__file__).resolve().parents[1] / "core/src/test/resources/golden.json"
UTC = timezone.utc
NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


class CapturingLLM:
    """Returns a fixed reply and keeps the system prompt it was sent."""

    def __init__(self) -> None:
        self.prompt = ""

    def chat(self, messages, temperature=None):
        self.prompt = messages[0]["content"]
        return "{}"


def when(value):
    return value.isoformat() if isinstance(value, (datetime, date)) else value


def extraction(found) -> dict:
    return {
        "entities": [[e.name, e.type, e.aliases] for e in found.entities],
        "relations": [[str(r), r.confidence, r.evidence] for r in found.relations],
        "preferences": [[p.category, p.preference, p.context, p.replaces, p.confidence, p.evidence]
                        for p in found.preferences],
        "dropped": [str(r) for r in found.dropped],
        "ended": [[str(e.fact), e.correction] for e in found.ended],
        "values": [[v.source, v.type, v.kind, when(v.value), v.value_text, v.unit] for v in found.values],
        "unsupported": found.unsupported,
    }


def main() -> None:
    ontology = load_ontology()
    golden: dict = {}

    golden["chunks"] = [[t, split_into_chunks(t)] for t in [
        "", "Hi!", "Thanks! See you.\nBye", "One. Two? Three! " * 12,
        "I went hiking on Saturday with my old friends from college and we walked for hours along the ridge "
        "until the sun went down. I now lead a team of five engineers. Wow.",
    ]]

    rows = [
        {"id": "a", "whole_score": 0.9, "chunk_score": 0.6},
        {"id": "b", "whole_score": 0.7, "chunk_score": 0.95},
        {"id": "c", "whole_score": 0.4, "chunk_score": None},
        {"id": "d", "whole_score": 0.55, "chunk_score": 0.8},
        {"id": "e", "whole_score": 0.3, "chunk_score": 0.45},
    ]
    golden["rank"] = {"rows": rows, "results": {
        mode: [list(p) for p in rank_candidates(rows, mode, 0.5)] for mode in SEARCH_MODES
    }}

    golden["normalize_value"] = [
        [kind, raw, unit, (lambda n: None if n is None else [when(n[0]), n[1], n[2]])(normalize_value(kind, raw, unit))]
        for kind, raw, unit in [
            ("datetime", "2024-03-22 16:30", None), ("datetime", "2024-03-22T16:30:45+02:00", None),
            ("datetime", "2024-03-22", None), ("date", "2024-04-22", None), ("date", "next friday", None),
            ("amount", "5,500", "usd"), ("amount", 5500, None), ("number", "5", "Engineers"),
            ("number", "10-12", "hours"), ("number", "10 to 12.5", "classes"), ("number", "about 1234567", None),
            ("number", "0.00001", None), ("number", "lots", None), ("amount", "$-3.5", "eur"),
        ]
    ]

    golden["supported_by"] = [
        [q, t, supported_by(q, t)] for q, t in [
            ("I hate apples", "Honestly, I HATE apples!"), ("Anna", "My sister Anna’s hotel"),
            ("Anna's hotel", "My sister Anna’s hotel"), ("café", "Meet at the CAFÉ."), ("", "x"),
            ("über cool", "Das ist Über-cool!"), ("5,500 dollars", "about 5500 dollars"),
        ]
    ]

    known = {"tokyo": "LOCATION", "anna": "PERSON"}
    text = "Correction: Tokyo is not in the USA, it's in Japan. I love sushi and I'm allergic to peanuts!"
    replies = [
        "not json", '```json\n{"entities": "nope"}\n```', "[1, 2]",
        json.dumps({
            "entities": [{"name": "Japan", "type": "location", "aliases": ["Nippon", "japan", 3, "null"]},
                         {"name": "Sushi", "type": "OBJECT"}, {"name": "Ghost", "type": "SPIRIT"}, "junk"],
            "relations": [
                {"source": "Tokyo", "type": "located in", "target": "Japan", "confidence": "0.7", "evidence": "it's in Japan"},
                {"source": "user", "type": "LIKES", "target": "Sushi", "confidence": 7, "evidence": "I love sushi"},
                {"source": "Japan", "type": "ALLERGIC_TO", "target": "Sushi", "confidence": True, "evidence": "love sushi"},
                {"source": "user", "type": "VISITED", "target": "Japan", "evidence": "I flew to Japan"},
                {"source": "Narnia", "type": "LOCATED_IN", "target": "Japan", "evidence": "in Japan"},
                {"source": "Anna", "type": "SIBLING_OF", "target": "user", "evidence": None},
            ],
            "preferences": [
                {"category": "Diet_Health", "preference": "allergic to peanuts", "evidence": "I'm allergic to peanuts",
                 "context": "null", "replaces": "", "confidence": None},
                {"category": "space", "preference": "likes sushi", "evidence": "I love sushi"},
                {"category": "food", "preference": "hates fish", "evidence": "I hate fish"},
                {"category": "food", "preference": None},
            ],
            "ended": [{"source": "Tokyo", "type": "LOCATED_IN", "target": "USA", "correction": True,
                       "evidence": "Tokyo is not in the USA"},
                      {"source": "Tokyo", "type": "LOCATED_IN", "target": "France", "correction": "true",
                       "evidence": "Tokyo is not in the USA"},
                      {"source": "Tokyo", "type": "LOCATED_IN", "target": "Mars", "evidence": "not on Mars"}],
            "values": [{"subject": "Tokyo", "type": "SCHEDULED_AT", "value": "2024-03-22 16:30", "evidence": "Tokyo"}],
        }),
    ]
    golden["parse"] = [[r, text, extraction(parse_extraction(r, ontology, text=text, known=known))] for r in replies]
    golden["parse_no_text"] = extraction(parse_extraction(replies[3], ontology, text=None, known=None))

    earlier = [Message("m1", "user", "We stayed at the Granvia last time.", 0, NOW - timedelta(days=1)),
               Message("m2", "assistant", "Hotel Granvia is near Kyoto Station.", 1, NOW)]
    known_entities = [Entity("Hotel Granvia", "LOCATION"), Entity("Kyoto Station", "LOCATION")]
    preferences = [Preference("p1", "food", "loves apples"), Preference("p2", "budget", "about $150 a night", "in Kyoto")]
    candidates = [EntitySearchResult("Hotel Granvia", "LOCATION", ["Anna RECOMMENDED Hotel Granvia"], 1.0),
                  EntitySearchResult("Anna", "PERSON", ["Anna SIBLING_OF user", "Anna RECOMMENDED Hotel Granvia"], 0.5),
                  EntitySearchResult("Kyoto", "LOCATION", [], 0.2)]
    facts = [Relation("Anna", "RECOMMENDED", "Hotel Granvia"), Relation("user", "RESIDES_AT", "Tokyo")]
    prompts = []
    for value_facts, kwargs in [
        (False, {}),
        (False, dict(role="assistant", earlier=earlier, known=known_entities, candidates=candidates,
                     written_at=datetime(2024, 3, 15, 9, 0, tzinfo=UTC))),
        (True, dict(earlier=earlier, known=[], preferences=preferences, candidates=candidates, facts=facts,
                    written_at=datetime(2024, 3, 16, 9, 0, tzinfo=UTC))),
        # A part of the user's own note, and of someone else's email.
        (False, dict(source=Source("note-1", "alice", "note", title="Kyoto trip"),
                     written_at=datetime(2024, 3, 17, 9, 0, tzinfo=UTC))),
        (False, dict(role="source", source=Source("mail-1", "alice", "email", author="Anna"))),
    ]:
        llm = CapturingLLM()
        EntityExtractor(llm, ontology, value_facts=value_facts).extract("Any text", **kwargs)
        prompts.append(llm.prompt)
    golden["extract_prompts"] = prompts
    golden["sections"] = [entity_types_section(ontology), relation_types_section(ontology), value_types_section(ontology)]

    golden["system_prompt"] = SYSTEM_PROMPT.format(
        today=f"{datetime(2024, 3, 15, 9, 5, tzinfo=UTC):%A %Y-%m-%d %H:%M}", context="<ctx/>", tools_guide=TOOLS_GUIDE)

    golden["time_ago"] = [[s, _time_ago(NOW - timedelta(seconds=s), NOW)]
                          for s in [0, 59, 60, 3599, 3600, 7200, 86399, 86400, 172799, 172800, 10 * 86400]]
    golden["time_ago_none"] = _time_ago(None, NOW)
    golden["line"] = _line(Message("m", "user", "Hello there", 3, datetime(2024, 3, 1, 8, 7, tzinfo=UTC)), NOW)

    calls = [ToolCallRecord("find_entities", {"query": "hotel", "n": 3, "deep": True, "x": None, "names": ["a", "é"]},
                            "Hotel Granvia (location):   Anna RECOMMENDED Hotel Granvia\n" + "word " * 40, found=True, useful=True),
             ToolCallRecord("summarize_conversation", {}, "short", found=True, useful=True)]
    golden["format_call"] = [format_call(c) for c in calls]
    past = [PastTask(Trace("t1", "s1", "  Which hotel did my sister suggest? ", "Anna suggested " * 30, True, 1,
                           completed_at=datetime(2024, 3, 2, tzinfo=UTC), score=0.87654, feedback="up"), calls),
            PastTask(Trace("t2", "s2", "Where do I live?", "Tokyo.", True, 1, score=0.8), calls[:1]),
            PastTask(Trace("t3", "s3", "Imported question", "Yes.", True, 1, score=0.81,
                           completed_at=datetime(2026, 1, 5, tzinfo=UTC), asked_at=datetime(2023, 7, 9, tzinfo=UTC)), calls[:1])]
    golden["past_tasks_block"] = past_tasks_block(past)
    golden["shorten"] = [[t, n, _shorten(t, n)] for t, n in [("a  b\n c", 10), ("x" * 50, 10), ("", 5), ("abcdefghij", 10)]]

    golden["preferences_block"] = preferences_block([
        Preference("p1", "food", "dislikes apples", valid_from=datetime(2024, 1, 2, 3, 4, tzinfo=UTC)),
        Preference("p2", "budget", "about $150 a night", "in Kyoto"),
    ])
    golden["numbers"] = [[a, b, _numbers(a, b)] for a, b in [("budget $1,500 a night", None), ("2 kids, 3.5 stars", "from 10 to 12")]]

    golden["out_of_date_note"] = out_of_date_note([
        Relation("Tokyo", "LOCATED_IN", "USA", ended="corrected", replaced_by="Tokyo LOCATED_IN Japan"),
        Relation("Ben", "WORKS_AT", "Acme", ended="changed"),
    ])

    tokens = ApproxTokenCounter()
    long_text = "The quick brown fox jumps over the lazy dog. " * 20
    golden["tokens"] = [[t, n, tokens.count(t), tokens.keep_last(t, n)] for t, n in [
        ("", 5), ("short", 5), (long_text, 10), ("x" * 100, 5), ("a" * 30 + " " + "b" * 9, 4)]]

    golden["names"] = [[a, b, name_words(a), contains_words(a, b), decide(a, b, 2), decide(a, b, 1)] for a, b in [
        ("The Hotel-Granvia!", "Hotel Granvia"), ("Granvia", "Hotel Granvia"), ("Java", "JavaScript"),
        ("Kyoto Station", "Station Kyoto"), ("the", "The"), ("A", "an apple"),
        ("Zürich", "Zürich Airport"), ("Zürich", "Züri"), ("José Müller", "Müller"), ("प्रमोद", "प्रमोद Thebe"),
        ("東京タワー", "東京"), ("Straße", "Hauptstraße"),
    ]]
    texts = ["The Hotel-Granvia!", "Café Ørsted, Zürich", "प्रमोद ने कहा", "東京タワー と 大阪", "C++ and C#, 3.5 stars",
             "Straße ÄÖÜ İstanbul", "e\u0301 combining", "under_score don't", ""]
    golden["words"] = [[t, words(t)] for t in texts]
    golden["search_words"] = [[t, search_words(t)] for t in texts + [" ".join(f"word{i} the a" for i in range(40))]]
    golden["has_word"] = [[t, p, has_word(t, p)] for t, p in [
        ("you could try c++ or rust", "c++"), ("ask annabelle", "anna"), ("ask anna.", "anna"), ("c# rocks", "c#"),
        ("anna", "anna"), ("x", ""), ("zürich airport", "zürich"), ("prezürich", "zürich"), ("a anna", "anna"),
    ]]
    named = lambda name, flagged=False, aliased=False: {"id": name.lower(), "name": name, "flagged": flagged, "aliased": aliased}
    golden["judge_role"] = [[row, [[m.action, m.kept, m.other, m.shared] for m in judge_role(row)]] for row in [
        {"role": "sister", "relation": "SIBLING_OF", "named": [named("Anna", aliased=True)]},
        {"role": "brother", "relation": "SIBLING_OF", "named": [named("Anna")]},
        {"role": "mom", "relation": "PARENT_OF", "named": [named("Linda"), named("Rosa", flagged=True)]},
        {"role": "sister", "relation": "SIBLING_OF", "named": [named("Anna", aliased=True), named("Eva", aliased=True)]},
    ]]
    golden["keep_on_same"] = [[a, b, keep_on_same(a, b)] for a, b in [
        ("sister", "Anna"), ("Anna", "sister"), ("Granvia", "Hotel Granvia"), ("Hotel Granvia", "Granvia"),
        ("mom", "dad"), ("Bob", "Robert"),
    ]]
    golden["judge_alias"] = [[row, (lambda m: m and [m.action, m.kept, m.other, m.shared])(judge_alias(row))] for row in [
        {"alias": "Bob", "name": "Robert", "by_user": True, "flagged": False},
        {"alias": "Bob", "name": "Robert", "by_user": False, "flagged": False},
        {"alias": "Bob", "name": "Robert", "by_user": False, "flagged": True},
    ]]
    golden["relation_types"] = [[n, normalize_relation_type(n)] for n in
                                ["recommended", "Located in", "near-by", "  __x__ ", "Ünïcode rel", ""]]

    golden["split_into_parts"] = [[t, n, split_into_parts(t, n)] for t, n in [
        ("  \n\n ", 1200), ("One.\n\nTwo.\r\n\r\nThree.", 1200), ("One.\n\nTwo.", 6),
        ("Aa bb. Cc dd. Ee ff.", 13), ("aaaa bbbb cccc", 9), ("abcdefghij", 4),
        ("Para one is here.\n \t\nPara two! Is longer? Yes. " + "word " * 12, 30),
        ("Tabs\tand  spaces.\fNext. Ünïcode wörds — ok.", 12),
        ("\u00a0Non-breaking\u00a0 space.\n\nx", 40),
    ]]
    golden["source_labels"] = [[k, t, a, source_label(k, t, a)] for k, t, a in [
        ("note", None, None), ("note", "Kyoto trip", None), ("email", "Moving!", "Anna"), ("document", None, "Ken")]]
    golden["who_said"] = [[u, a, n, _who_said(Relation("A", "KNOWS", "B", support=n, user_support=u, assistant_support=a))]
                          for u, a, n in [(1, 0, 1), (0, 1, 1), (0, 0, 2), (2, 1, 4), (0, 0, 0)]]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
