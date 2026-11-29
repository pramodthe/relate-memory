"""Graph analytics: PageRank and Louvain, checked against networkx, then on a real memory."""

from __future__ import annotations

import random

import networkx as nx
import pytest

from relate_memory import Memory
from relate_memory.memory.analytics import fastrp, knn, louvain, modularity, pagerank

from .conftest import HashEmbedder, ScriptedLLM, entity, fact


def to_graph(g: nx.Graph) -> dict[str, dict[str, float]]:
    """A networkx graph in our format: node -> {neighbour: weight}, string names."""
    out: dict[str, dict[str, float]] = {str(v): {} for v in g}
    for a, b, data in g.edges(data=True):
        w = float(data.get("weight", 1.0))
        out[str(a)][str(b)] = w
        out[str(b)][str(a)] = w
    return out


def random_weighted_graph(seed: int) -> nx.Graph:
    rng = random.Random(seed)
    g = nx.gnm_random_graph(40, 90, seed=seed)
    g.add_node(99)  # a node without links
    for a, b in g.edges:
        g[a][b]["weight"] = rng.choice([0.5, 1.0, 2.0, 3.0])
    return g


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_pagerank_matches_networkx(seed: int) -> None:
    g = random_weighted_graph(seed)
    ours = pagerank(to_graph(g))
    theirs = nx.pagerank(g, alpha=0.85, weight="weight", tol=1e-12, max_iter=500)
    assert abs(sum(ours.values()) - 1.0) < 1e-9
    assert max(abs(ours[str(v)] - theirs[v]) for v in g) < 1e-8


def test_pagerank_ranks_a_hub_first() -> None:
    star = {"hub": {f"s{i}": 1.0 for i in range(5)}, **{f"s{i}": {"hub": 1.0} for i in range(5)}}
    ranks = pagerank(star)
    assert max(ranks, key=ranks.get) == "hub"
    assert pagerank({}) == {}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_modularity_matches_networkx(seed: int) -> None:
    g = random_weighted_graph(seed)
    split = louvain(to_graph(g))
    groups = [{v for v in g if split[str(v)] == c} for c in set(split.values())]
    assert abs(modularity(to_graph(g), split) - nx.community.modularity(g, groups, weight="weight")) < 1e-9


def test_louvain_finds_the_communities() -> None:
    # Two groups of five, each fully linked inside, joined by one link: two communities.
    g = nx.Graph()
    for group in (range(5), range(5, 10)):
        g.add_edges_from((a, b) for a in group for b in group if a < b)
    g.add_edge(4, 5)
    split = louvain(to_graph(g))
    assert len(set(split.values())) == 2
    assert len({split[str(v)] for v in range(5)}) == 1 and len({split[str(v)] for v in range(5, 10)}) == 1


def test_louvain_is_as_good_as_networkx_on_the_karate_club() -> None:
    # The classic test graph (Zachary's karate club, 34 people): a good split has modularity about 0.42.
    g = nx.karate_club_graph()
    ours = modularity(to_graph(g), louvain(to_graph(g)))
    theirs = nx.community.modularity(g, nx.community.louvain_communities(g, seed=1))
    assert ours > 0.38 and ours >= theirs - 0.02


def test_louvain_keeps_unlinked_nodes_apart_and_handles_empty_graphs() -> None:
    assert louvain({}) == {}
    split = louvain({"a": {"b": 1.0}, "b": {"a": 1.0}, "lonely": {}})
    assert split["a"] == split["b"] != split["lonely"]


TRIP = ("Anna recommended Hotel Granvia", {
    "entities": [entity("Anna", "PERSON"), entity("Hotel Granvia", "LOCATION"), entity("Kyoto", "LOCATION")],
    "relations": [fact("Anna", "RECOMMENDED", "Hotel Granvia", "Anna recommended Hotel Granvia"),
                  fact("Hotel Granvia", "LOCATED_IN", "Kyoto", "Hotel Granvia in Kyoto")],
})
WORK = ("I work at Acme with Ben", {
    "entities": [entity("user", "PERSON"), entity("Acme", "ORGANIZATION"), entity("Ben", "PERSON")],
    "relations": [fact("user", "EMPLOYED_BY", "Acme", "I work at Acme"),
                  fact("Ben", "EMPLOYED_BY", "Acme", "I work at Acme with Ben")],
})


def test_analyze_finds_topics_and_saves_them() -> None:
    with Memory(":memory:", llm=ScriptedLLM([TRIP, WORK]), embedder=HashEmbedder()) as memory:
        memory.add("Anna recommended Hotel Granvia in Kyoto.", user_id="alice")
        memory.add("I work at Acme with Ben.", user_id="alice")
        result = memory.analyze("alice")

        assert sorted(e.name for e in result.entities) == ["Acme", "Anna", "Ben", "Hotel Granvia", "Kyoto", "user"]
        assert result.entities == sorted(result.entities, key=lambda e: -e.pagerank)
        topics = sorted(sorted(c.members) for c in result.communities)
        assert topics == [["Acme", "Ben"], ["Anna", "Hotel Granvia", "Kyoto"]]  # the user is in no topic
        assert next(e for e in result.entities if e.name == "user").community is None
        assert result.modularity > 0.3

        saved = memory.client.db.run(
            "MATCH (e:Entity {user_id: 'alice'}) RETURN e.name AS n, e.pagerank AS p, e.community AS c")
        assert all(r["p"] > 0 for r in saved)
        assert memory.analyze("bob").entities == []  # another user: nothing


def test_fastrp_gives_the_same_vector_to_nodes_with_the_same_neighbours() -> None:
    g = {"a": {"x": 1.0, "y": 1.0}, "b": {"x": 1.0, "y": 1.0}, "c": {"z": 1.0},
         "x": {"a": 1.0, "b": 1.0}, "y": {"a": 1.0, "b": 1.0}, "z": {"c": 1.0}, "lone": {}}
    vectors = fastrp(g)
    assert all(len(v) == 64 for v in vectors.values())
    assert not any(vectors["lone"])  # nothing to describe a node without links
    near = knn(vectors, k=10)
    assert dict(near["a"])["b"] == pytest.approx(1.0)  # the same neighbours: the same place
    assert near["lone"] == [] and all(u != "lone" for v in near.values() for u, _ in v)
    assert fastrp(g) == vectors  # the same seed, the same vectors
    assert fastrp(g, seed=7) != vectors


def test_fastrp_tells_the_two_groups_apart() -> None:
    # Two groups of five, fully linked inside, joined by one link: a node's
    # closest matches are in its own group.
    g = nx.Graph()
    for group in (range(5), range(5, 10)):
        g.add_edges_from((a, b) for a in group for b in group if a < b)
    g.add_edge(4, 5)
    near = knn(fastrp(to_graph(g)), k=3)
    for v in ("0", "1", "8", "9"):
        assert all((int(u) < 5) == (int(v) < 5) for u, _ in near[v])


INN = ("Anna said the inn is in Kyoto", {
    "entities": [entity("Anna", "PERSON"), entity("the inn", "LOCATION"), entity("Kyoto", "LOCATION")],
    "relations": [fact("Anna", "RECOMMENDED", "the inn", "Anna said the inn"),
                  fact("the inn", "LOCATED_IN", "Kyoto", "the inn is in Kyoto")],
})


def test_similar_entities_finds_a_duplicate_with_another_name() -> None:
    with Memory(":memory:", llm=ScriptedLLM([TRIP, INN, WORK]), embedder=HashEmbedder()) as memory:
        memory.add("Anna recommended Hotel Granvia in Kyoto.", user_id="alice")
        memory.add("Anna said the inn is in Kyoto.", user_id="alice")
        memory.add("I work at Acme with Ben.", user_id="alice")
        pairs = memory.similar_entities("alice", min_similarity=0.8)
        assert {pairs[0].a, pairs[0].b} == {"Hotel Granvia", "the inn"}  # no shared word: the name rule misses it
        assert {"Anna", "Kyoto"} <= set(pairs[0].shared)
        # Never two linked entities (Kyoto is linked to both), never two types (Anna is a person).
        assert all({p.a, p.b} not in ({"Kyoto", "the inn"}, {"Kyoto", "Hotel Granvia"}) for p in pairs)
        assert memory.similar_entities("bob") == []
