"""Eulerian trails: Hierholzer's algorithm.

An Eulerian trail uses every edge exactly once.  Existence (Euler,
1736 -- the Königsberg bridges):

* Undirected: the graph is connected when isolated vertices are
  ignored, and 0 vertices have odd degree (circuit) or exactly 2 do
  (open trail between them).  Necessity is immediate -- each interior
  visit to a vertex consumes two incident edges.  Sufficiency is
  Hierholzer's construction below.
* Directed: weakly connected (ignoring isolates), every vertex with
  nonzero degree belongs to one SCC of the underlying... precisely,
  in-degree == out-degree everywhere (circuit), or one vertex has
  out-in == 1 (start), one has in-out == 1 (end), the rest balance,
  and every edge lies in one weakly connected component with the
  balance conditions then implying strong-enough connectivity.

Hierholzer: walk unused edges until stuck -- with balanced degrees you
can only get stuck back at the start, forming a circuit.  If unused
edges remain, some vertex on the circuit touches one; grow a second
circuit there and splice it in.  The iterative stack version below
does the splicing implicitly by emitting vertices in postorder.
Each edge is consumed once: Theta(V + E).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .graph import Graph, Node


def _degrees(graph: Graph) -> Tuple[Dict[Node, int], Dict[Node, int]]:
    """(out_degree, in_degree); self-loops add 2 undirected, 1+1 directed."""
    out_deg: Dict[Node, int] = {n: 0 for n in graph.nodes}
    in_deg: Dict[Node, int] = {n: 0 for n in graph.nodes}
    for u, v, _w in graph.edges:
        if graph.directed:
            out_deg[u] += 1
            in_deg[v] += 1
        elif u == v:
            out_deg[u] += 2
            in_deg[u] += 2
        else:
            out_deg[u] += 1
            out_deg[v] += 1
            in_deg[u] += 1
            in_deg[v] += 1
    return out_deg, in_deg


def _edges_connected(graph: Graph) -> bool:
    """All vertices with nonzero degree lie in one weak component."""
    neighbours: Dict[Node, List[Node]] = defaultdict(list)
    active = set()
    for u, v, _w in graph.edges:
        neighbours[u].append(v)
        neighbours[v].append(u)
        active.add(u)
        active.add(v)
    if not active:
        return True
    start = next(iter(active))
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in neighbours[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return active <= seen


def eulerian_status(graph: Graph) -> str:
    """``'circuit'``, ``'path'`` or ``'none'`` -- which trail exists."""
    if graph.edge_count == 0:
        return "circuit"  # trivial empty circuit
    if not _edges_connected(graph):
        return "none"
    out_deg, in_deg = _degrees(graph)
    if graph.directed:
        starts = [n for n in graph.nodes if out_deg[n] - in_deg[n] == 1]
        ends = [n for n in graph.nodes if in_deg[n] - out_deg[n] == 1]
        balanced = all(abs(out_deg[n] - in_deg[n]) <= 1 for n in graph.nodes)
        if not balanced:
            return "none"
        if not starts and not ends:
            return "circuit"
        if len(starts) == 1 and len(ends) == 1:
            return "path"
        return "none"
    odd = [n for n in graph.nodes if out_deg[n] % 2 == 1]
    if len(odd) == 0:
        return "circuit"
    if len(odd) == 2:
        return "path"
    return "none"


def _start_vertex(graph: Graph) -> Optional[Node]:
    """A valid trail start: odd/out-heavy vertex if any, else any active."""
    out_deg, in_deg = _degrees(graph)
    fallback: Optional[Node] = None
    for n in graph.nodes:
        if out_deg[n] == 0 and in_deg[n] == 0:
            continue
        if fallback is None:
            fallback = n
        if graph.directed and out_deg[n] - in_deg[n] == 1:
            return n
        if not graph.directed and out_deg[n] % 2 == 1:
            return n
    return fallback


def eulerian_trail(graph: Graph) -> Optional[List[Node]]:
    """An Eulerian trail as a vertex list (len == E + 1), or None.

    Hierholzer with an explicit stack.  Adjacency is stored as stacks
    of (neighbour, edge_id); edge ids make parallel edges and
    self-loops unambiguous, and a ``used`` set ensures each undirected
    edge is traversed once even though it appears in two stacks.
    Vertices are emitted when their stack empties (postorder), then
    reversed -- this is the circuit-splicing step, done for free.
    """
    if eulerian_status(graph) == "none":
        return None
    if graph.edge_count == 0:
        nodes = graph.nodes
        return [nodes[0]] if nodes else []
    adj: Dict[Node, List[Tuple[Node, int]]] = {n: [] for n in graph.nodes}
    for eid, (u, v, _w) in enumerate(graph.edges):
        adj[u].append((v, eid))
        if not graph.directed and u != v:
            adj[v].append((u, eid))
    start = _start_vertex(graph)
    assert start is not None
    used = [False] * graph.edge_count
    stack: List[Node] = [start]
    circuit: List[Node] = []
    while stack:
        u = stack[-1]
        # Discard already-used edges from the top of u's stack.
        while adj[u] and used[adj[u][-1][1]]:
            adj[u].pop()
        if not adj[u]:
            circuit.append(stack.pop())
        else:
            v, eid = adj[u].pop()
            if used[eid]:
                continue
            used[eid] = True
            stack.append(v)
    circuit.reverse()
    if len(circuit) != graph.edge_count + 1:
        return None  # disconnected edges slipped past the check
    return circuit


def is_eulerian_trail(graph: Graph, trail: List[Node]) -> bool:
    """Verify ``trail`` uses every edge of ``graph`` exactly once.

    Independent checker (multiset of edges), used by the tests so the
    construction is validated by code that shares no logic with it.
    """
    from collections import Counter

    if len(trail) != graph.edge_count + 1:
        return False
    if graph.edge_count == 0:
        return True
    want: Counter = Counter()
    for u, v, _w in graph.edges:
        key = (u, v) if graph.directed else frozenset((u, v)) if u != v else (u, u)
        want[key] += 1
    got: Counter = Counter()
    for a, b in zip(trail, trail[1:]):
        key = (a, b) if graph.directed else frozenset((a, b)) if a != b else (a, a)
        got[key] += 1
    return want == got
