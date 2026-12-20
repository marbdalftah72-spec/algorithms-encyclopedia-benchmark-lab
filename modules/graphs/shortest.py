"""Shortest paths: Dijkstra, Bellman-Ford, Floyd-Warshall, A*.

The shared engine is *relaxation*: ``dist[v] = min(dist[v], dist[u] + w)``.
Every algorithm here differs only in the order it relaxes edges and in
what it may assume about weights:

===========  ====================  ==================  =================
algorithm    assumption            order               time
===========  ====================  ==================  =================
Dijkstra     w >= 0                increasing dist     O((V+E) log V)
Bellman-Ford none (detect <0 cyc)  V-1 full rounds     Theta(V E)
Floyd-W.     none (detect <0 cyc)  intermediate vertex Theta(V^3)
A*           w >= 0, admissible h  increasing dist+h   <= Dijkstra's work
===========  ====================  ==================  =================
"""

from __future__ import annotations

import heapq
import itertools
import math
from typing import Callable, Dict, List, Optional, Tuple

from .graph import INF, Graph, Node

Parent = Dict[Node, Optional[Node]]


def reconstruct_path(parent: Parent, start: Node, goal: Node) -> Optional[List[Node]]:
    """Walk parent pointers goal -> start and reverse; None if no path."""
    if goal not in parent:
        return None
    path: List[Node] = []
    node: Optional[Node] = goal
    seen = set()
    while node is not None:
        if node in seen:  # defensive: a parent cycle means corrupt input
            return None
        seen.add(node)
        path.append(node)
        if node == start:
            path.reverse()
            return path
        node = parent.get(node)
    return None


# ----------------------------------------------------------------------
# Dijkstra
# ----------------------------------------------------------------------
def dijkstra(
    graph: Graph,
    start: Node,
    target: Optional[Node] = None,
    record_visited: bool = False,
) -> Tuple[Dict[Node, float], Parent, List[Node]]:
    """Dijkstra's algorithm with a binary heap (lazy deletion).

    Returns ``(dist, parent, settled_order)``.  ``dist`` covers every
    node (INF when unreachable); ``settled_order`` is the order nodes
    were finalised (only filled when ``record_visited`` or always --
    it is cheap and the visualizer needs it).  With ``target`` given,
    stops as soon as the target is settled; unsettled nodes may then
    hold non-final distances.

    Correctness proof sketch: maintain the invariant that every settled
    node has its final shortest distance, and ``dist[x]`` for unsettled
    x is the shortest path whose internal vertices are all settled.
    Let u be the unsettled node with smallest ``dist``.  Any alternative
    path to u must first leave the settled set through some unsettled
    y, costing at least ``dist[y] >= dist[u]``, and then only grow
    (weights are non-negative) -- so it cannot beat ``dist[u]``.  Hence
    u can be settled.  Negative weights break exactly this step.

    Complexity: each edge causes at most one successful relaxation and
    one heap push; each push/pop is O(log V).  Total O((V + E) log V),
    space Theta(V).  Lazy deletion (push a new entry instead of
    decrease-key, skip stale pops) keeps the constant small.
    """
    dist: Dict[Node, float] = {n: INF for n in graph.nodes}
    parent: Parent = {}
    settled: List[Node] = []
    if start not in graph:
        return dist, parent, settled
    dist[start] = 0.0
    parent[start] = None
    counter = itertools.count()  # tie-breaker: never compare nodes
    heap: List[Tuple[float, int, Node]] = [(0.0, next(counter), start)]
    done = set()
    while heap:
        d, _tie, u = heapq.heappop(heap)
        if u in done:
            continue
        if d > dist[u]:
            continue  # stale entry superseded by a shorter one
        done.add(u)
        settled.append(u)
        if target is not None and u == target:
            break
        for v, w in graph.neighbors(u):
            if w < 0:
                raise ValueError("Dijkstra requires non-negative weights")
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, next(counter), v))
    return dist, parent, settled


def dijkstra_naive(graph: Graph, start: Node) -> Tuple[Dict[Node, float], Parent]:
    """O(V^2) Dijkstra without a heap -- the benchmark baseline.

    Same invariant as :func:`dijkstra`; the minimum unsettled node is
    found by a linear scan, so selection costs Theta(V^2) overall while
    relaxations cost Theta(E).  On dense graphs (E ~ V^2) this is
    actually competitive; on sparse graphs the heap wins by a log factor
    on every operation.  Kept deliberately simple and correct so the
    benchmark compares data structures, not bugs.
    """
    nodes = graph.nodes
    dist: Dict[Node, float] = {n: INF for n in nodes}
    parent: Parent = {}
    if start not in graph:
        return dist, parent
    dist[start] = 0.0
    parent[start] = None
    done = set()
    for _ in range(len(nodes)):
        u: Optional[Node] = None
        best = INF
        for n in nodes:
            if n not in done and dist[n] < best:
                best = dist[n]
                u = n
        if u is None:
            break
        done.add(u)
        for v, w in graph.neighbors(u):
            if w < 0:
                raise ValueError("Dijkstra requires non-negative weights")
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                parent[v] = u
    return dist, parent


# ----------------------------------------------------------------------
# Bellman-Ford
# ----------------------------------------------------------------------
def bellman_ford(
    graph: Graph, start: Node
) -> Tuple[Dict[Node, float], Parent, Optional[List[Node]]]:
    """Bellman-Ford: shortest paths with possibly negative weights.

    Returns ``(dist, parent, negative_cycle)`` where ``negative_cycle``
    is None, or one concrete reachable negative cycle as a node list
    (first == last) when one exists.  Distances of nodes on/after such
    a cycle are meaningless (-infinity) and are left as computed.

    Correctness: after round k, ``dist[v]`` equals the shortest path
    from start to v using at most k edges (induction on k: round k
    extends every (k-1)-edge optimum by one edge, and takes the min).
    A shortest *simple* path uses at most V-1 edges, so V-1 rounds
    suffice when no negative cycle is reachable.  If round V can still
    relax some edge, that improvement uses a walk with >= V edges,
    which repeats a vertex; the repeated segment must be a negative
    cycle (removing it would otherwise give a no-worse shorter walk).

    Complexity Theta(V * E) time, Theta(V) space.  Early exit when a
    round changes nothing (common in practice, same worst case).
    """
    dist: Dict[Node, float] = {n: INF for n in graph.nodes}
    parent: Parent = {}
    if start not in graph:
        return dist, parent, None
    dist[start] = 0.0
    parent[start] = None
    # Directed view of edges: for undirected graphs each edge relaxes
    # both ways (note: a negative undirected edge is a negative 2-cycle).
    arcs: List[Tuple[Node, Node, float]] = []
    for u, v, w in graph.edges:
        arcs.append((u, v, w))
        if not graph.directed and u != v:
            arcs.append((v, u, w))
    n = len(graph)
    last_relaxed: Optional[Node] = None
    for _round in range(n - 1):
        changed = False
        for u, v, w in arcs:
            if dist[u] != INF and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                parent[v] = u
                changed = True
                last_relaxed = v
        if not changed:
            break
    # One more round: any relaxation now proves a negative cycle.
    cycle_node: Optional[Node] = None
    for u, v, w in arcs:
        if dist[u] != INF and dist[u] + w < dist[v]:
            parent[v] = u
            cycle_node = v
            break
    if cycle_node is None:
        return dist, parent, None
    # Walk parents V times to land inside the cycle, then collect it.
    x = cycle_node
    for _ in range(n):
        x = parent[x]  # type: ignore[assignment]
    cycle = [x]
    y = parent[x]
    while y != x and y is not None:
        cycle.append(y)
        y = parent[y]
    cycle.append(x)
    cycle.reverse()
    return dist, parent, cycle


# ----------------------------------------------------------------------
# Floyd-Warshall
# ----------------------------------------------------------------------
def floyd_warshall(
    graph: Graph,
) -> Tuple[List[Node], List[List[float]], List[List[Optional[int]]]]:
    """All-pairs shortest paths.  Returns ``(nodes, dist, nxt)``.

    ``dist[i][j]`` is the shortest distance nodes[i] -> nodes[j]
    (INF if unreachable; a negative ``dist[i][i]`` proves a negative
    cycle through i).  ``nxt[i][j]`` is the index of the next node
    after i on a shortest i->j path, for reconstruction.

    Correctness (dynamic programming): let D_k[i][j] be the shortest
    i->j path whose *intermediate* vertices lie in {0..k-1}.  Such a
    path either avoids vertex k-1, or splits as i -> (k-1) -> j with
    both halves using only earlier intermediates.  Hence
    D_k = min(D_{k-1}, D_{k-1}[i][k-1] + D_{k-1}[k-1][j]), and D_V is
    the unrestricted optimum.  The in-place triple loop is safe because
    row/column k do not improve during iteration k (using k twice would
    be a cycle, never beneficial without negative cycles).

    Complexity Theta(V^3) time, Theta(V^2) space -- the right tool for
    dense graphs or when all pairs are genuinely needed; running
    Dijkstra from every source is O(V E log V), better when sparse.
    """
    nodes = graph.nodes
    index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    dist = [[INF] * n for _ in range(n)]
    nxt: List[List[Optional[int]]] = [[None] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0.0
        nxt[i][i] = i
    for u, v, w in graph.edges:
        i, j = index[u], index[v]
        if w < dist[i][j]:
            dist[i][j] = w
            nxt[i][j] = j
        if not graph.directed and u != v and w < dist[j][i]:
            dist[j][i] = w
            nxt[j][i] = i
    for k in range(n):
        dk = dist[k]
        for i in range(n):
            dik = dist[i][k]
            if dik == INF:
                continue
            di = dist[i]
            nik = nxt[i][k]
            for j in range(n):
                nd = dik + dk[j]
                if nd < di[j]:
                    di[j] = nd
                    nxt[i][j] = nik
    return nodes, dist, nxt


def floyd_path(
    nodes: List[Node],
    nxt: List[List[Optional[int]]],
    source: Node,
    target: Node,
) -> Optional[List[Node]]:
    """Reconstruct one shortest source..target path from ``nxt``."""
    index = {node: i for i, node in enumerate(nodes)}
    if source not in index or target not in index:
        return None
    i, j = index[source], index[target]
    if nxt[i][j] is None:
        return None
    path = [nodes[i]]
    guard = 0
    while i != j:
        i = nxt[i][j]  # type: ignore[assignment]
        if i is None or guard > len(nodes) + 1:
            return None
        path.append(nodes[i])
        guard += 1
    return path


# ----------------------------------------------------------------------
# A*
# ----------------------------------------------------------------------
def astar(
    graph: Graph,
    start: Node,
    goal: Node,
    heuristic: Callable[[Node, Node], float],
) -> Tuple[Optional[List[Node]], float, List[Node]]:
    """A* search.  Returns ``(path, cost, settled_order)``.

    ``heuristic(node, goal)`` must be *admissible* (never overestimate
    the true remaining cost) for optimality, and *consistent*
    (h(u) <= w(u,v) + h(v) for every edge) for the no-reopening
    guarantee used here.  Manhattan distance on a 4-connected unit grid
    and Euclidean distance with weights >= geometric length are both.

    Why it works: A* is Dijkstra on reduced costs w'(u,v) =
    w(u,v) + h(v) - h(u), which are non-negative exactly when h is
    consistent.  Ordering the heap by f = g + h is ordering by reduced
    distance from the start, so Dijkstra's settling argument applies
    verbatim and the goal is optimal when settled.  With h == 0, A*
    degenerates to Dijkstra -- a useful sanity check in the tests.

    Complexity: same worst case O((V+E) log V), but a good heuristic
    settles only nodes with f < optimal cost, often a tiny fraction.
    """
    if start not in graph or goal not in graph:
        return None, INF, []
    g_score: Dict[Node, float] = {start: 0.0}
    parent: Parent = {start: None}
    settled: List[Node] = []
    done = set()
    counter = itertools.count()
    heap: List[Tuple[float, float, int, Node]] = [
        (heuristic(start, goal), 0.0, next(counter), start)
    ]
    while heap:
        _f, g, _tie, u = heapq.heappop(heap)
        if u in done:
            continue
        if g > g_score.get(u, INF):
            continue
        done.add(u)
        settled.append(u)
        if u == goal:
            return reconstruct_path(parent, start, goal), g, settled
        for v, w in graph.neighbors(u):
            if w < 0:
                raise ValueError("A* requires non-negative weights")
            ng = g + w
            if ng < g_score.get(v, INF):
                g_score[v] = ng
                parent[v] = u
                heapq.heappush(
                    heap, (ng + heuristic(v, goal), ng, next(counter), v)
                )
    return None, INF, settled


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """|dx| + |dy| -- admissible/consistent for 4-connected unit grids."""
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def euclidean(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Straight-line distance; admissible when edge weights >= length."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def zero_heuristic(_a: Node, _b: Node) -> float:
    """h == 0: turns A* into Dijkstra (used by tests/benchmark)."""
    return 0.0
