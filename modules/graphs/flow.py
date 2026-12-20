"""Maximum flow and bipartite matching.

Theory in one paragraph
-----------------------
A flow assigns each directed edge a value between 0 and its capacity,
conserving flow at every vertex except source s and sink t.  The
*residual graph* keeps, for each edge, the spare capacity forward and
the cancellable flow backward; an s-t path in it is an *augmenting
path*.  Max-flow/min-cut theorem: a flow is maximum iff no augmenting
path exists, and then the vertices reachable from s in the residual
graph form a minimum s-t cut whose capacity equals the flow value.
Every algorithm below is a strategy for choosing augmenting paths;
they differ only in the guarantee on how many augmentations occur:

================  ============================  ======================
algorithm         augmenting-path choice        time
================  ============================  ======================
Ford-Fulkerson    any (DFS)                     O(E * |f*|) pseudo-poly
Edmonds-Karp      shortest (BFS, fewest edges)  O(V E^2)
Dinic             blocking flow in level graph  O(V^2 E)
Hopcroft-Karp     shortest augmenting paths,    O(E sqrt(V)) matching
                  batched, on a unit network
================  ============================  ======================
"""

from __future__ import annotations

import sys
from collections import deque
from typing import Dict, Hashable, List, Optional, Set, Tuple

Node = Hashable


class FlowNetwork:
    """Directed capacitated network with residual edges stored in pairs.

    Each ``add_edge(u, v, cap)`` appends a forward edge object
    ``[to, residual_capacity, reverse_index]`` to ``adj[u]`` and its
    residual twin ``[u, 0, forward_index]`` to ``adj[v]``.  Augmenting
    by delta decreases the forward residual and increases the twin by
    delta -- the bookkeeping that makes flow cancellation possible.
    Nodes are mapped to small ints internally for speed; the public API
    accepts any hashable.
    """

    def __init__(self) -> None:
        self._index: Dict[Node, int] = {}
        self._names: List[Node] = []
        self.adj: List[List[list]] = []
        self._original: List[Tuple[Node, Node, float, int, int]] = []

    def _id(self, node: Node) -> int:
        idx = self._index.get(node)
        if idx is None:
            idx = len(self._names)
            self._index[node] = idx
            self._names.append(node)
            self.adj.append([])
        return idx

    def add_node(self, node: Node) -> None:
        self._id(node)

    def add_edge(self, u: Node, v: Node, capacity: float) -> None:
        """Add a directed edge u->v with the given capacity (>= 0)."""
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        ui, vi = self._id(u), self._id(v)
        forward = [vi, float(capacity), len(self.adj[vi])]
        backward = [ui, 0.0, len(self.adj[ui])]
        self.adj[ui].append(forward)
        self.adj[vi].append(backward)
        self._original.append((u, v, float(capacity), ui, len(self.adj[ui]) - 1))

    @property
    def node_count(self) -> int:
        return len(self._names)

    def flow_on_edges(self) -> List[Tuple[Node, Node, float, float]]:
        """``(u, v, flow, capacity)`` for each original edge, post-solve."""
        out = []
        for u, v, cap, ui, ei in self._original:
            residual = self.adj[ui][ei][1]
            out.append((u, v, cap - residual, cap))
        return out

    def reachable_from(self, source: Node) -> Set[Node]:
        """Vertices reachable from source in the residual graph.

        After a max-flow computation this is the source side of a
        minimum cut (see module docstring).
        """
        if source not in self._index:
            return set()
        start = self._index[source]
        seen = {start}
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for to, cap, _rev in self.adj[u]:
                if cap > 0 and to not in seen:
                    seen.add(to)
                    queue.append(to)
        return {self._names[i] for i in seen}

    def min_cut(self, source: Node) -> Tuple[Set[Node], List[Tuple[Node, Node, float]]]:
        """``(source_side, cut_edges)`` after max flow has been computed.

        ``cut_edges`` are original edges from the reachable side to the
        rest; their capacities sum to the max-flow value (the tests
        assert exactly this identity against brute force).
        """
        side = self.reachable_from(source)
        cut = [
            (u, v, cap)
            for (u, v, _flow, cap) in self.flow_on_edges()
            if u in side and v not in side
        ]
        return side, cut


def _augment(net: FlowNetwork, parent: List[Optional[Tuple[int, int]]], s: int, t: int) -> float:
    """Push the bottleneck along the parent chain t -> s; return delta."""
    bottleneck = float("inf")
    v = t
    while v != s:
        u, ei = parent[v]  # type: ignore[misc]
        bottleneck = min(bottleneck, net.adj[u][ei][1])
        v = u
    v = t
    while v != s:
        u, ei = parent[v]  # type: ignore[misc]
        edge = net.adj[u][ei]
        edge[1] -= bottleneck
        net.adj[v][edge[2]][1] += bottleneck
        v = u
    return bottleneck


def ford_fulkerson_naive(net: FlowNetwork, source: Node, sink: Node) -> float:
    """Plain Ford-Fulkerson with DFS augmenting paths -- the baseline.

    Correct by the max-flow/min-cut theorem, but the number of
    augmentations can be as large as the flow value itself (with unit
    capacities that is fine; with capacities ~10^9 it is a disaster).
    Kept as the benchmark's naive baseline and as a cross-check oracle.
    Mutates ``net`` (residual capacities encode the final flow).
    """
    s, t = net._id(source), net._id(sink)
    total = 0.0
    while True:
        parent: List[Optional[Tuple[int, int]]] = [None] * net.node_count
        parent[s] = (-1, -1)
        stack = [s]
        while stack and parent[t] is None:
            u = stack.pop()
            for ei, (to, cap, _rev) in enumerate(net.adj[u]):
                if cap > 0 and parent[to] is None:
                    parent[to] = (u, ei)
                    stack.append(to)
        if parent[t] is None:
            return total
        total += _augment(net, parent, s, t)


def edmonds_karp(net: FlowNetwork, source: Node, sink: Node) -> float:
    """Edmonds-Karp: always augment along a *shortest* (fewest-edge) path.

    Complexity O(V E^2), independent of capacities.  Proof sketch: BFS
    distances from s in the residual graph never decrease across
    augmentations.  An edge that becomes saturated (a "critical" edge
    on the augmenting path) can only reappear after the distance to
    its tail grows by at least 2, so each edge is critical O(V) times;
    every augmentation saturates at least one edge, giving O(V E)
    augmentations at O(E) per BFS.
    """
    s, t = net._id(source), net._id(sink)
    total = 0.0
    while True:
        parent: List[Optional[Tuple[int, int]]] = [None] * net.node_count
        parent[s] = (-1, -1)
        queue = deque([s])
        while queue and parent[t] is None:
            u = queue.popleft()
            for ei, (to, cap, _rev) in enumerate(net.adj[u]):
                if cap > 0 and parent[to] is None:
                    parent[to] = (u, ei)
                    queue.append(to)
        if parent[t] is None:
            return total
        total += _augment(net, parent, s, t)


def dinic(net: FlowNetwork, source: Node, sink: Node) -> float:
    """Dinic's algorithm: blocking flows in BFS level graphs.  O(V^2 E).

    Each phase builds the level graph (edges going from BFS level k to
    k+1 in the residual graph) and pushes a *blocking flow* -- one that
    saturates at least one edge on every s-t level path -- using DFS
    with a current-arc pointer per vertex, so dead edges are never
    rescanned within a phase: O(V E) per phase.  After a phase, the
    shortest augmenting path is strictly longer than before, and path
    lengths are bounded by V, so there are O(V) phases.  On unit
    networks (matching) the bound improves to O(E sqrt(V)).
    """
    s, t = net._id(source), net._id(sink)
    total = 0.0
    n = net.node_count
    INF = float("inf")

    def bfs_levels() -> Optional[List[int]]:
        level = [-1] * n
        level[s] = 0
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for to, cap, _rev in net.adj[u]:
                if cap > 0 and level[to] < 0:
                    level[to] = level[u] + 1
                    queue.append(to)
        return level if level[t] >= 0 else None

    def dfs(u: int, pushed: float, level: List[int], it: List[int]) -> float:
        if u == t:
            return pushed
        while it[u] < len(net.adj[u]):
            edge = net.adj[u][it[u]]
            to, cap, rev = edge
            if cap > 0 and level[to] == level[u] + 1:
                sent = dfs(to, min(pushed, cap), level, it)
                if sent > 0:
                    edge[1] -= sent
                    net.adj[to][rev][1] += sent
                    return sent
            it[u] += 1
        return 0.0
 
    # DFS depth is bounded by the level count (<= V); make room for it.
    old_limit = sys.getrecursionlimit()
    if old_limit < n + 1000:
        sys.setrecursionlimit(n + 1000)
    try:
        while True:
            level = bfs_levels()
            if level is None:
                return total
            it = [0] * n
            while True:
                sent = dfs(s, INF, level, it)
                if sent == 0:
                    break
                total += sent
    finally:
        sys.setrecursionlimit(old_limit)


# ----------------------------------------------------------------------
# Bipartite matching
# ----------------------------------------------------------------------
def hopcroft_karp(
    adjacency: Dict[Node, List[Node]],
) -> Tuple[Dict[Node, Node], Dict[Node, Node]]:
    """Maximum bipartite matching, Hopcroft-Karp.  O(E sqrt(V)).

    ``adjacency`` maps each left vertex to its right neighbours.
    Returns ``(match_left, match_right)``, inverse dictionaries holding
    only matched pairs.

    Idea: a matching is maximum iff no augmenting path exists (Berge).
    Instead of augmenting one path at a time (Kuhn: O(V E)), each phase
    BFS-layers the *alternating* graph from all free left vertices and
    DFS-finds a maximal set of vertex-disjoint *shortest* augmenting
    paths.  After a phase the shortest augmenting path grows longer;
    once its length exceeds sqrt(V), fewer than sqrt(V) augmentations
    remain (the symmetric difference with an optimum decomposes into
    disjoint augmenting paths, so few vertices => few paths).  Hence
    O(sqrt(V)) phases at O(E) each.

    Implementation follows the canonical NIL-sentinel form: ``pair_v``
    maps a right vertex to its matched left vertex or to NIL (free),
    and ``dist`` layers left vertices plus NIL itself, so BFS/DFS
    treat "reach a free right vertex" as reaching NIL.
    """
    NIL = object()
    pair_u: Dict[object, object] = {u: NIL for u in adjacency}
    pair_v: Dict[object, object] = {}
    dist: Dict[object, float] = {}
    INF = float("inf")

    def bfs() -> bool:
        queue = deque()
        for u in adjacency:
            if pair_u[u] is NIL:
                dist[u] = 0
                queue.append(u)
            else:
                dist[u] = INF
        dist[NIL] = INF
        while queue:
            u = queue.popleft()
            if dist[u] < dist[NIL]:
                for v in adjacency[u]:  # type: ignore[index]
                    w = pair_v.get(v, NIL)
                    if dist.get(w, INF) == INF:
                        dist[w] = dist[u] + 1
                        queue.append(w)
        return dist[NIL] != INF

    def dfs(u: object) -> bool:
        if u is NIL:
            return True
        for v in adjacency[u]:  # type: ignore[index]
            w = pair_v.get(v, NIL)
            if dist.get(w, INF) == dist[u] + 1 and dfs(w):
                pair_u[u] = v
                pair_v[v] = u
                return True
        dist[u] = INF
        return False

    # DFS depth is bounded by the augmenting-path length (<= |left|+1).
    old_limit = sys.getrecursionlimit()
    if old_limit < len(adjacency) + 1000:
        sys.setrecursionlimit(len(adjacency) + 1000)
    try:
        while bfs():
            for u in adjacency:
                if pair_u[u] is NIL:
                    dfs(u)
    finally:
        sys.setrecursionlimit(old_limit)
    match_left = {u: v for u, v in pair_u.items() if v is not NIL}
    match_right = {v: u for u, v in match_left.items()}
    return match_left, match_right  # type: ignore[return-value]


def kuhn_matching(
    adjacency: Dict[Node, List[Node]],
) -> Tuple[Dict[Node, Node], Dict[Node, Node]]:
    """Kuhn's algorithm: one DFS augmenting-path search per left vertex.

    O(V E).  Simpler than Hopcroft-Karp and the natural baseline /
    oracle for it.  Correct by Berge's theorem: when no left vertex
    admits an augmenting path, the matching is maximum.  (Reordering
    left vertices by degree is a common constant-factor optimisation;
    omitted here to keep the baseline honest.)
    """
    match_right: Dict[Node, Node] = {}

    def try_kuhn(u: Node, seen: Set[Node]) -> bool:
        for v in adjacency[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in match_right or try_kuhn(match_right[v], seen):
                match_right[v] = u
                return True
        return False

    # Augmenting-path DFS depth is bounded by |left|; a 1500-vertex
    # instance overflows the default recursion limit without this.
    old_limit = sys.getrecursionlimit()
    if old_limit < len(adjacency) + 1000:
        sys.setrecursionlimit(len(adjacency) + 1000)
    try:
        for u in adjacency:
            try_kuhn(u, set())
    finally:
        sys.setrecursionlimit(old_limit)
    match_left = {u: v for v, u in match_right.items()}
    return match_left, match_right
