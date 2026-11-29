"""Graph analytics on one user's memory: which entities matter most, and what topics there are.

Two classic graph algorithms, run on the user's entity graph:

    PageRank   importance: an entity scores high when well-connected
               entities link to it (Anna, linked to the hotel, the trip and
               the user, beats a station mentioned once)
    Louvain    topics (communities): groups of entities linked more tightly
               to each other than to the rest ("the Kyoto trip", "work")
    FastRP     a vector per entity that describes its place in the graph
               (its neighbours and theirs), so two entities with similar
               surroundings get similar vectors
    kNN        each entity's most similar entities by those vectors: possible
               duplicates whose names don't match ("my flat", "the apartment")

The graph: one node per entity (merged-away names left out); two entities
are linked by each current fact between them (weight 1) and by each message
that mentions both (weight 0.5). Relate has no graph algorithm library, and
one user's graph is small (hundreds to thousands of entities), so both run
here in plain Python, in milliseconds. The results are saved on the entities
(`pagerank`, `community`), so queries can use them.

    analysis = analyze_user(memory.client.db, "alice")
    analysis.entities[:5]       # the most important entities
    analysis.communities        # the topics, biggest first
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field

from relate_memory.graph import Database

from . import analytics_cypher as cypher

# How much each kind of link counts: a stated fact more than a shared mention.
FACT_WEIGHT = 1.0
MENTION_WEIGHT = 0.5

# A weighted, undirected graph: node -> {neighbour: weight}. A node linked to
# itself (only in Louvain's merged graphs) stores the loop's weight once.
Graph = dict[str, dict[str, float]]


@dataclass
class RankedEntity:
    """One entity with its importance and its topic."""

    id: str  # the entity node's id
    name: str
    type: str  # PERSON, LOCATION, ...
    pagerank: float  # importance, 0 to 1; all of the user's entities add up to 1
    community: int | None  # its topic's number (communities[i].id); None for the user


@dataclass
class Community:
    """A topic: entities more tightly linked to each other than to the rest."""

    id: int  # 0 for the biggest topic, then 1, 2, ...
    members: list[str] = field(default_factory=list)  # entity names, most important first


@dataclass
class SimilarPair:
    """Two entities of the same type with similar surroundings in the graph: maybe the same thing."""

    a: str  # entity names
    b: str
    similarity: float  # cosine of their FastRP vectors, -1 to 1; 1 = the same surroundings
    shared: list[str] = field(default_factory=list)  # neighbours both are linked to


@dataclass
class GraphAnalysis:
    """The result of analyze_user()."""

    entities: list[RankedEntity]  # all of the user's entities, most important first
    communities: list[Community]  # the topics, biggest first
    modularity: float  # how clearly the graph splits into topics: about 0.3 or more is a clear split


def pagerank(graph: Graph, damping: float = 0.85, tol: float = 1e-10, max_iter: int = 200) -> dict[str, float]:
    """Score how important each node is, by where a random walk spends its time.

    The walker follows a link (more often a heavier one) with probability
    `damping`, and otherwise jumps to a random node. A node scores high when
    the walker keeps arriving, i.e. when important nodes link to it. A node
    with no links sends its walker to a random node.

    Args:
        graph: Weighted, undirected: node -> {neighbour: weight}, each link in both directions.
        damping: The chance of following a link instead of jumping, e.g. 0.85 (the usual value).
        tol: Stop when the scores change by less than this, per node.
        max_iter: Stop after this many rounds in any case.

    Returns:
        node -> score; the scores add up to 1. Empty for an empty graph.
    """
    nodes = sorted(graph)
    n = len(nodes)
    if n == 0:
        return {}
    degree = {v: sum(graph[v].values()) for v in nodes}
    rank = {v: 1.0 / n for v in nodes}
    for _ in range(max_iter):
        # The walkers on nodes without links jump anywhere, like the ones that don't follow a link.
        lost = sum(rank[v] for v in nodes if degree[v] == 0)
        new = {v: (1.0 - damping) / n + damping * lost / n for v in nodes}
        for v in nodes:
            if degree[v]:
                share = damping * rank[v] / degree[v]
                for u, weight in graph[v].items():
                    new[u] += share * weight
        change = sum(abs(new[v] - rank[v]) for v in nodes)
        rank = new
        if change < n * tol:
            break
    return rank


def modularity(graph: Graph, communities: dict[str, int], resolution: float = 1.0) -> float:
    """Measure how well a split into communities fits the graph, from -0.5 to 1.

    The share of link weight inside communities, minus what a random graph
    with the same node degrees would put inside them. 0 means no better than
    chance; about 0.3 or more is a clear community structure.

    Args:
        graph: Weighted, undirected: node -> {neighbour: weight}.
        communities: node -> community number.
        resolution: Above 1 favours smaller communities, below 1 bigger ones.

    Returns:
        The modularity. 0 for a graph without links.
    """
    total = _total_weight(graph)
    if total == 0:
        return 0.0
    inside: dict[int, float] = defaultdict(float)  # link weight inside each community, each link once
    degree: dict[int, float] = defaultdict(float)  # the summed degree of each community's nodes
    for v, neighbours in graph.items():
        degree[communities[v]] += _degree(graph, v)
        for u, weight in neighbours.items():
            if communities[u] == communities[v] and (u > v or u == v):
                inside[communities[v]] += weight
    return sum(inside[c] / total - resolution * (degree[c] / (2 * total)) ** 2 for c in degree)


def louvain(graph: Graph, resolution: float = 1.0) -> dict[str, int]:
    """Split the graph into communities with the Louvain method.

    Two steps, repeated until nothing improves:
    1. Local moves: each node moves to the neighbouring community that raises
       modularity most (or stays), until no move helps.
    2. Merge: each community becomes one node of a smaller graph (the links
       inside it become a loop), so step 1 can now move whole groups.
    Nodes are visited in sorted order, so the same graph always gives the
    same split.

    Args:
        graph: Weighted, undirected: node -> {neighbour: weight}.
        resolution: Above 1 favours smaller communities, below 1 bigger ones.

    Returns:
        node -> community number (0, 1, ...; the biggest community first). A
        node without links is a community of its own. Empty for an empty graph.
    """
    # Which original nodes each node of the current (merged) graph stands for.
    members: dict[str, list[str]] = {v: [v] for v in graph}
    current = graph
    while True:
        moved, partition = _local_moves(current, resolution)
        if not moved:
            break
        merged_members: dict[str, list[str]] = defaultdict(list)
        for v, c in partition.items():
            merged_members[f"c{c}"].extend(members[v])
        current = _merge(current, partition)
        members = dict(merged_members)
    groups = sorted(members.values(), key=lambda g: (-len(g), min(g)))
    return {v: i for i, group in enumerate(groups) for v in group}


def _local_moves(graph: Graph, resolution: float) -> tuple[bool, dict[str, int]]:
    """Step 1 of Louvain. Returns whether any node moved, and node -> community."""
    nodes = sorted(graph)
    total = _total_weight(graph)
    community = {v: i for i, v in enumerate(nodes)}
    if total == 0:
        return False, community
    degree = {v: _degree(graph, v) for v in nodes}
    community_degree = {community[v]: degree[v] for v in nodes}  # Σ_tot: summed degree in each community
    any_move = False
    improved = True
    while improved:
        improved = False
        for v in nodes:
            old = community[v]
            # Take v out of its community, then weigh every neighbouring community (and the old one).
            community_degree[old] -= degree[v]
            links: dict[int, float] = defaultdict(float)  # weight from v into each community
            for u, weight in graph[v].items():
                if u != v:
                    links[community[u]] += weight
            links.setdefault(old, 0.0)

            # Modularity gain of joining each community c, up to a factor that is the same for every c.
            gains = {c: links[c] - resolution * community_degree[c] * degree[v] / (2 * total) for c in links}
            best = max(gains, key=lambda c: (gains[c], c == old, -c))
            if gains[best] <= gains[old]:
                best = old
            community[v] = best
            community_degree[best] += degree[v]
            if best != old:
                improved = any_move = True
    return any_move, community


def _merge(graph: Graph, community: dict[str, int]) -> Graph:
    """Step 2 of Louvain: one node per community; links inside a community become its loop."""
    merged: Graph = defaultdict(lambda: defaultdict(float))
    for v, neighbours in graph.items():
        cv = f"c{community[v]}"
        merged[cv]  # a community without outside links still becomes a node
        for u, weight in neighbours.items():
            cu = f"c{community[u]}"
            if u == v:
                merged[cv][cv] += weight  # an existing loop, stored once
            elif cu == cv:
                if u > v:  # a link inside the community, counted once
                    merged[cv][cv] += weight
            else:
                merged[cv][cu] += weight
    return {v: dict(n) for v, n in merged.items()}


def _degree(graph: Graph, v: str) -> float:
    # A loop adds to both of its ends, so it counts twice.
    return sum(w * (2 if u == v else 1) for u, w in graph[v].items())


def _total_weight(graph: Graph) -> float:
    # Each link once (it is stored at both ends); each loop once.
    return sum(_degree(graph, v) for v in graph) / 2


def fastrp(
    graph: Graph,
    dimensions: int = 64,
    iteration_weights: tuple[float, ...] = (0.0, 1.0, 1.0),
    seed: int = 42,
) -> dict[str, list[float]]:
    """Give each node a vector that describes its place in the graph (FastRP).

    Fast Random Projection (Chen et al., 2019): each node starts with a
    random, very sparse vector; then, round after round, each node takes the
    weighted average of its neighbours' vectors (normalized to length 1). The
    result adds up the rounds, each with its weight. With the default
    weights, the random start counts 0, the 1-hop average 1 and the 2-hop
    average 1, so two nodes with similar neighbours, or neighbours of
    neighbours, get similar vectors. A node's random start depends only on its
    name and the seed, so adding nodes doesn't change the others' starts.

    Args:
        graph: Weighted, undirected: node -> {neighbour: weight}.
        dimensions: The vector size, e.g. 64.
        iteration_weights: How much the start and each round count, e.g.
            (0.0, 1.0, 1.0): rounds 1 and 2 (the usual choice, as in Neo4j GDS).
        seed: For the random start; the same seed gives the same vectors.

    Returns:
        node -> vector of `dimensions` numbers. A node without links gets
        zeros (nothing to describe it). Empty for an empty graph.
    """
    nodes = sorted(graph)
    # The random start: sqrt(3) * (+1 with chance 1/6, -1 with 1/6, 0 otherwise),
    # the very sparse projection of Achlioptas (2003) that FastRP uses.
    current = {}
    for v in nodes:
        rng = random.Random(f"{seed}:{v}")
        current[v] = _unit([math.sqrt(3) * rng.choice((1, -1, 0, 0, 0, 0)) for _ in range(dimensions)])
    result = {v: [iteration_weights[0] * x for x in current[v]] for v in nodes}
    for weight in iteration_weights[1:]:
        following = {}
        for v in nodes:
            degree = sum(w for u, w in graph[v].items() if u != v)
            total = [0.0] * dimensions
            for u, w in graph[v].items():
                if u != v:
                    total = [t + w * x for t, x in zip(total, current[u], strict=True)]
            following[v] = _unit([t / degree for t in total]) if degree else total
        current = following
        result = {v: [r + weight * x for r, x in zip(result[v], current[v], strict=True)] for v in nodes}
    return result


def knn(vectors: dict[str, list[float]], k: int = 3, min_similarity: float = 0.0) -> dict[str, list[tuple[str, float]]]:
    """Find each node's most similar nodes by cosine similarity (k-nearest neighbours).

    Compares every pair, so its cost grows with the square of the number of
    nodes: fine for one user's graph (thousands), not for millions.

    Args:
        vectors: node -> vector, e.g. from fastrp().
        k: How many neighbours per node, e.g. 3.
        min_similarity: Leave out neighbours less similar than this, -1 to 1, e.g. 0.8.

    Returns:
        node -> [(other node, similarity)], most similar first. A node whose
        vector is all zeros has no neighbours (and is nobody's).
    """
    unit = {v: _unit(x) for v, x in vectors.items() if any(x)}
    found: dict[str, list[tuple[str, float]]] = {v: [] for v in vectors}
    names = sorted(unit)
    for v in names:
        scores = [(u, sum(a * b for a, b in zip(unit[v], unit[u], strict=True))) for u in names if u != v]
        scores = [(u, s) for u, s in scores if s >= min_similarity]
        found[v] = sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:k]
    return found


def _unit(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector] if length else vector


def user_graph(db: Database, user_id: str) -> tuple[Graph, dict[str, dict]]:
    """Read one user's entity graph from memory.

    Args:
        db: The memory database.
        user_id: Whose memory, e.g. "alice".

    Returns:
        The weighted graph (entity id -> {entity id: weight}), and each
        entity's id -> {"name", "type", "key"}. Both empty for a new user.
    """
    entities = {row["id"]: row for row in db.run(cypher.GET_ENTITIES, user_id=user_id)}
    graph: Graph = {v: {} for v in entities}

    def link(a: str, b: str, weight: float) -> None:
        if a in graph and b in graph and a != b:
            graph[a][b] = graph[a].get(b, 0.0) + weight
            graph[b][a] = graph[b].get(a, 0.0) + weight

    for row in db.run(cypher.GET_FACT_LINKS, user_id=user_id):
        link(row["a"], row["b"], FACT_WEIGHT * row["facts"])
    for row in db.run(cypher.GET_CO_MENTIONS, user_id=user_id):
        link(row["a"], row["b"], MENTION_WEIGHT * row["messages"])
    return graph, entities


def analyze_user(db: Database, user_id: str, save: bool = True) -> GraphAnalysis:
    """Find one user's most important entities (PageRank) and topics (Louvain).

    PageRank runs on the whole graph. Louvain runs without the user's own
    entity ("user"), which is linked to nearly everything and would glue all
    topics into one; the user gets no topic. Reads the whole graph each time:
    milliseconds for a personal memory, slower for very large ones.

    Args:
        db: The memory database.
        user_id: Whose memory, e.g. "alice".
        save: Also store `pagerank` and `community` on each entity.

    Returns:
        The entities, most important first, each with its topic; the topics,
        biggest first; and the split's modularity. Empty lists (and 0.0) for a
        user without entities.
    """
    graph, entities = user_graph(db, user_id)
    ranks = pagerank(graph)
    user_ids = {v for v, e in entities.items() if e["key"] == "user"}
    without_user = {v: {u: w for u, w in n.items() if u not in user_ids} for v, n in graph.items() if v not in user_ids}
    topics = louvain(without_user)

    ranked = sorted(entities, key=lambda v: (-ranks[v], entities[v]["name"]))
    communities: dict[int, Community] = {}
    for v in ranked:
        if v in topics:
            communities.setdefault(topics[v], Community(topics[v])).members.append(entities[v]["name"])
    if save and entities:
        db.run(cypher.SAVE_RESULTS, user_id=user_id, rows=[
            {"id": v, "pagerank": ranks[v], "community": topics.get(v)} for v in entities
        ])
    return GraphAnalysis(
        entities=[RankedEntity(v, entities[v]["name"], entities[v]["type"], ranks[v], topics.get(v)) for v in ranked],
        communities=[communities[c] for c in sorted(communities)],
        modularity=modularity(without_user, topics) if without_user else 0.0,
    )


def similar_entities(db: Database, user_id: str, min_similarity: float = 0.8, limit: int = 20) -> list[SimilarPair]:
    """Find pairs of the user's entities that sit in similar places in the graph (FastRP).

    Possible duplicates that the name rule can't see ("my flat" and "the
    apartment" share no word, but both are linked to the same landlord and
    street). Only entities of the same type are compared, and never two that
    are linked to each other (a fact between them means they are two things).
    The user's own entity is left out, as in Louvain: everything is linked to it.

    Similar surroundings are a hint, not proof: two different friends who
    know the same people also look alike. Treat the pairs as suggestions to
    check (with their names, or by asking the user), never as merges.

    Args:
        db: The memory database.
        user_id: Whose entities, e.g. "alice".
        min_similarity: Keep pairs at least this similar, -1 to 1, e.g. 0.8.
        limit: The most pairs to return, e.g. 20.

    Returns:
        The pairs, most similar first, each with the neighbours both share.
        Empty if none is similar enough.
    """
    graph, entities = user_graph(db, user_id)
    users = {v for v, e in entities.items() if e["key"] == "user"}
    graph = {v: {u: w for u, w in n.items() if u not in users} for v, n in graph.items() if v not in users}
    vectors = {v: _unit(x) for v, x in fastrp(graph).items() if any(x)}
    nodes = sorted(vectors)
    pairs = []
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            if entities[a]["type"] != entities[b]["type"] or b in graph[a]:
                continue
            similarity = sum(x * y for x, y in zip(vectors[a], vectors[b], strict=True))
            if similarity >= min_similarity:
                shared = sorted(entities[u]["name"] for u in set(graph[a]) & set(graph[b]))
                pairs.append(SimilarPair(entities[a]["name"], entities[b]["name"], similarity, shared))
    return sorted(pairs, key=lambda p: (-p.similarity, p.a, p.b))[:limit]

