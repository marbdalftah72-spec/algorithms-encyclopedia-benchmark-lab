"""Minimum spanning trees/forests: Prim and Kruskal.

Both algorithms are greedy applications of the *cut property*: for any
partition of the vertices into two non-empty sets, a minimum-weight
edge crossing the cut belongs to some MST.  (Proof: take an MST without
it; adding it creates a cycle that must cross the cut again through an
edge at least as heavy; swapping cannot increase the total.)  Prim
grows one tree and repeatedly takes the cheapest edge leaving it;
Kruskal scans edges globally in increasing order and takes each edge
that joins two different components -- each such edge is the cheapest
crossing the cut of its component, so the cut property licenses it.

Disconnected input yields a minimum spanning *forest* (one tree per
component) rather than an error: that is the mathematically correct
generalisation and what callers usually want.
"""

from __future__ import annotations

import heapq
import itertools
from typing import List, Tuple

from .graph import Graph, Node
from .union_find import UnionFind

MSTEdge = Tuple[Node, Node, float]


def prim(graph: Graph) -> Tuple[float, List[MSTEdge]]:
    """Prim's algorithm with a binary heap.  O(E log V).

    Invariant: ``in_tree`` induces a subtree of some MST, and the heap
    holds every edge from ``in_tree`` to outside it (lazy deletion:
    entries whose far end has since joined are skipped).  Popping the
    minimum live entry therefore yields the cheapest cut-crossing edge,
    which the cut property certifies.  Restarting from an unvisited
    vertex extends the result to a forest.

    Each edge is pushed at most once from each endpoint and popped
    once: O(E log V) time, Theta(V + E) space in the worst case.
    """
    in_tree = set()
    forest: List[MSTEdge] = []
    total = 0.0
    counter = itertools.count()
    for root in graph.nodes:
        if root in in_tree:
            continue
        in_tree.add(root)
        heap: List[Tuple[float, int, Node, Node]] = []
        for v, w in graph.neighbors(root):
            heapq.heappush(heap, (w, next(counter), root, v))
        while heap:
            w, _tie, u, v = heapq.heappop(heap)
            if v in in_tree:
                continue
            in_tree.add(v)
            forest.append((u, v, w))
            total += w
            for to, w2 in graph.neighbors(v):
                if to not in in_tree:
                    heapq.heappush(heap, (w2, next(counter), v, to))
    return total, forest


def prim_naive(graph: Graph) -> Tuple[float, List[MSTEdge]]:
    """O(V^2) Prim without a heap -- benchmark baseline.

    Maintains ``best[v]`` = cheapest edge from the tree to v and scans
    all vertices to pick the minimum each round: Theta(V^2 + E).  On
    dense graphs this beats the heap version; on sparse graphs it does
    not.  Handles forests by restarting when no vertex is reachable.
    """
    nodes = graph.nodes
    in_tree = set()
    forest: List[MSTEdge] = []
    total = 0.0
    INF = float("inf")
    for root in nodes:
        if root in in_tree:
            continue
        best = {n: INF for n in nodes}
        via = {}
        best[root] = 0.0
        while True:
            u = None
            best_w = INF
            for n in nodes:
                if n not in in_tree and best[n] < best_w:
                    best_w = best[n]
                    u = n
            if u is None:
                break
            in_tree.add(u)
            if u != root:
                forest.append((via[u], u, best[u]))
                total += best[u]
            for v, w in graph.neighbors(u):
                if v not in in_tree and w < best[v]:
                    best[v] = w
                    via[v] = u
    return total, forest


def kruskal(graph: Graph) -> Tuple[float, List[MSTEdge]]:
    """Kruskal's algorithm.  O(E log E), dominated by the sort.

    Edges are considered in non-decreasing weight; an edge is taken
    iff its endpoints lie in different union-find components (taking it
    otherwise would close a cycle, and it is the heaviest edge on that
    cycle, so no MST needs it -- the cycle property).  Union-find
    operations cost alpha(V) amortised each, so the sort dominates.

    Self-loops are never taken (both endpoints trivially connected).
    """
    uf = UnionFind(graph.nodes)
    forest: List[MSTEdge] = []
    total = 0.0
    for u, v, w in sorted(graph.edges, key=lambda e: e[2]):
        if uf.union(u, v):
            forest.append((u, v, w))
            total += w
            if len(forest) == max(0, len(graph) - 1):
                # A spanning tree is complete; further edges can only
                # form cycles.  (For a forest we simply run out.)
                if uf.component_count == 1:
                    break
    return total, forest
