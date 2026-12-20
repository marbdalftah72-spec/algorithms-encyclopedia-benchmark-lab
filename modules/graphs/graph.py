"""Core graph representation for the Algorithms Encyclopedia (Module 2/8).

Representation choice
---------------------
Adjacency lists: ``dict[node, list[(neighbour, weight)]]``.

* Memory Theta(V + E) -- optimal for sparse graphs, unlike an adjacency
  matrix's Theta(V^2).
* Iterating the neighbours of ``u`` costs Theta(deg(u)), so a full scan of
  every adjacency list costs Theta(V + E).  Almost every algorithm in this
  package is built on exactly that scan, which is why their running times
  are stated in terms of V and E.
* Testing whether a specific edge ``(u, v)`` exists costs Theta(deg(u))
  (a linear scan); no algorithm here needs that operation in a hot loop.

Nodes may be any hashable object (ints, strings, tuples such as grid
coordinates).  Weights are numbers; unweighted algorithms ignore them.

Edge storage invariant
----------------------
``self._edges`` holds each *logical* edge exactly once, as added.  For an
undirected graph the adjacency lists contain both directions, but
``_edges`` contains one ``(u, v, w)`` triple.  Algorithms that must see
each undirected edge once (Kruskal, bridges via edge ids, Eulerian trails)
rely on this; algorithms that traverse rely on the adjacency lists.
Self-loops are stored once in ``_edges`` and once in the adjacency list
(not twice), so degree counting for Eulerian trails adds 2 explicitly.
"""

from __future__ import annotations

from typing import Dict, Hashable, Iterable, Iterator, List, Tuple

Node = Hashable
Edge = Tuple[Node, Node, float]

INF = float("inf")


class Graph:
    """A weighted graph with hashable nodes and adjacency-list storage.

    Parameters
    ----------
    directed:
        If True, ``add_edge(u, v)`` creates only the arc u -> v.
        If False (default), the edge is traversable in both directions.
    """

    def __init__(self, directed: bool = False) -> None:
        self.directed = directed
        self._adj: Dict[Node, List[Tuple[Node, float]]] = {}
        self._edges: List[Edge] = []

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def add_node(self, node: Node) -> Node:
        """Insert ``node`` if absent.  Amortised O(1).  Returns the node."""
        if node not in self._adj:
            self._adj[node] = []
        return node

    def add_nodes(self, nodes: Iterable[Node]) -> None:
        """Insert every node in ``nodes``.  O(len(nodes)) amortised."""
        for node in nodes:
            self.add_node(node)

    def add_edge(self, u: Node, v: Node, weight: float = 1.0) -> None:
        """Add edge u-v (or arc u->v) with ``weight``.  Amortised O(1).

        Parallel edges are allowed and preserved: multigraphs matter for
        bridges (a parallel edge means neither copy is a bridge) and for
        Eulerian trails.  Callers that need a simple graph simply do not
        add duplicates.
        """
        self.add_node(u)
        self.add_node(v)
        self._adj[u].append((v, weight))
        if not self.directed and u != v:
            self._adj[v].append((u, weight))
        self._edges.append((u, v, weight))

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def __contains__(self, node: Node) -> bool:
        return node in self._adj

    def __len__(self) -> int:
        """Number of vertices, |V|."""
        return len(self._adj)

    def __iter__(self) -> Iterator[Node]:
        return iter(self._adj)

    @property
    def nodes(self) -> List[Node]:
        """All vertices, in insertion order.  O(V) to materialise."""
        return list(self._adj)

    @property
    def edges(self) -> List[Edge]:
        """Each logical edge once, as ``(u, v, weight)``.  O(E) copy."""
        return list(self._edges)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def neighbors(self, u: Node) -> List[Tuple[Node, float]]:
        """``[(neighbour, weight), ...]`` for ``u`` (empty if unknown)."""
        return self._adj.get(u, [])

    def adjacency(self) -> Dict[Node, List[Tuple[Node, float]]]:
        """The live adjacency mapping.  Treat as read-only."""
        return self._adj

    def degree(self, u: Node) -> int:
        """Out-degree for directed graphs, degree for undirected ones.

        A self-loop contributes 1 here (it is stored once); Eulerian code
        accounts for the conventional +2 separately.
        """
        return len(self._adj.get(u, []))

    def in_degrees(self) -> Dict[Node, int]:
        """In-degree of every node.  Theta(V + E).

        For an undirected graph in-degree equals degree (each adjacency
        entry is counted), which is the convention Kahn's algorithm and
        the directed Eulerian test rely on when handed a directed graph.
        """
        indeg = {node: 0 for node in self._adj}
        for u in self._adj:
            for v, _w in self._adj[u]:
                indeg[v] += 1
        return indeg

    def reversed(self) -> "Graph":
        """A new graph with every arc flipped.  Theta(V + E).

        For undirected graphs this returns an equivalent copy.  Kosaraju's
        SCC algorithm is the main consumer.
        """
        rev = Graph(directed=self.directed)
        rev.add_nodes(self._adj)
        for u, v, w in self._edges:
            if self.directed:
                rev.add_edge(v, u, w)
            else:
                rev.add_edge(u, v, w)
        return rev

    def copy(self) -> "Graph":
        """Independent copy with the same nodes, edges and direction."""
        clone = Graph(directed=self.directed)
        clone.add_nodes(self._adj)
        for u, v, w in self._edges:
            clone.add_edge(u, v, w)
        return clone

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        kind = "directed" if self.directed else "undirected"
        return f"Graph({kind}, |V|={len(self)}, |E|={self.edge_count})"


def graph_from_edges(
    edges: Iterable[Tuple[Node, Node, float]],
    directed: bool = False,
    nodes: Iterable[Node] = (),
) -> Graph:
    """Build a :class:`Graph` from ``(u, v, weight)`` triples.

    Two-tuples ``(u, v)`` are also accepted and get weight 1.
    """
    g = Graph(directed=directed)
    g.add_nodes(nodes)
    for edge in edges:
        if len(edge) == 2:  # type: ignore[arg-type]
            u, v = edge  # type: ignore[misc]
            g.add_edge(u, v, 1.0)
        else:
            u, v, w = edge
            g.add_edge(u, v, w)
    return g


def grid_graph(
    rows: int,
    cols: int,
    obstacles: Iterable[Tuple[int, int]] = (),
    weighted: bool = False,
    seed: int = 0,
) -> Graph:
    """A 4-connected ``rows`` x ``cols`` lattice graph, nodes ``(r, c)``.

    Used by the A* tests, the benchmark and the visualizer.  With
    ``weighted=True`` each cell gets a deterministic pseudo-random entry
    cost in 1..9 (seeded, so runs are reproducible); moving into a cell
    costs that cell's cost.  The graph is undirected but the two
    directions of an edge may then carry different weights -- which is
    exactly why :meth:`Graph.add_edge` cannot express it, so the
    adjacency lists are built directly here and ``_edges`` records the
    cheaper direction.  Shortest-path algorithms only read adjacency
    lists, so they see the true asymmetric costs.
    """
    import random

    blocked = set(obstacles)
    rng = random.Random(seed)
    cost = {}
    g = Graph(directed=False)
    for r in range(rows):
        for c in range(cols):
            if (r, c) in blocked:
                continue
            g.add_node((r, c))
            cost[(r, c)] = rng.randint(1, 9) if weighted else 1
    for r in range(rows):
        for c in range(cols):
            if (r, c) in blocked:
                continue
            for dr, dc in ((1, 0), (0, 1)):
                nr, nc = r + dr, c + dc
                if nr >= rows or nc >= cols or (nr, nc) in blocked:
                    continue
                # Direct adjacency writes: asymmetric entry costs.
                g._adj[(r, c)].append(((nr, nc), float(cost[(nr, nc)])))
                g._adj[(nr, nc)].append(((r, c), float(cost[(r, c)])))
                g._edges.append(((r, c), (nr, nc), float(cost[(nr, nc)])))
    return g
