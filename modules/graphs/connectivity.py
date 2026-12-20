"""Strong connectivity, articulation points and bridges.

All algorithms here are Theta(V + E).  The unifying concept is the DFS
tree plus, for each vertex v, ``low[v]`` = the smallest discovery time
reachable from v's subtree by tree edges followed by at most one back
edge.  low[] is exactly the information needed to decide whether a
subtree can "escape" to an ancestor without passing through a given
vertex or edge -- which is what SCCs, articulation points and bridges
all ask, in slightly different forms.
"""

from __future__ import annotations

import sys
from typing import Dict, List, Set, Tuple

from .graph import Graph, Node
from .traversal import dfs_forest


# ----------------------------------------------------------------------
# Kosaraju
# ----------------------------------------------------------------------
def kosaraju(graph: Graph) -> List[List[Node]]:
    """Strongly connected components, Kosaraju's two-pass algorithm.

    Pass 1: DFS on G, record finish times.  Pass 2: process vertices
    in decreasing finish time, DFS on the reversed graph G^R; each
    tree is one SCC.

    Proof sketch: contract each SCC to a supernode; the result is a
    DAG.  Claim: the vertex with the largest finish time lies in a
    *source* SCC of the DAG (no incoming arcs from other SCCs) --
    otherwise a predecessor SCC would contain a vertex finishing even
    later.  In G^R that SCC is a sink, so DFS from it cannot leave it,
    and reaches all of it (mutual reachability is preserved by
    reversal).  Remove it and induct.

    Theta(V + E) time; Theta(V + E) extra space for the reversed graph.
    Components are returned in reverse topological order of the
    condensation (sources first).
    """
    _order, _parent, _disc, finished = dfs_forest(graph)
    rev = graph.reversed()
    seen: Set[Node] = set()
    components: List[List[Node]] = []
    for node in sorted(graph.nodes, key=lambda n: finished[n], reverse=True):
        if node in seen:
            continue
        # Iterative DFS on the reversed graph.
        component: List[Node] = []
        stack = [node]
        seen.add(node)
        while stack:
            u = stack.pop()
            component.append(u)
            for v, _w in rev.neighbors(u):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        components.append(component)
    return components


# ----------------------------------------------------------------------
# Tarjan SCC
# ----------------------------------------------------------------------
def tarjan_scc(graph: Graph) -> List[List[Node]]:
    """Strongly connected components, Tarjan's single-pass algorithm.

    One DFS maintains ``index[v]`` (discovery order) and ``low[v]``
    (smallest index reachable from v's subtree via tree edges plus one
    back/cross edge to a vertex still on the stack).  Vertices are
    pushed on a stack when discovered and popped when their SCC is
    emitted.  v is the root of its SCC iff ``low[v] == index[v]``:
    nothing in v's subtree reaches above v, so v's SCC is exactly the
    stack segment from v upward.

    Theta(V + E) time, Theta(V) extra space, no reversed graph.
    Components come out in reverse topological order (sinks first).
    Implemented iteratively so deep graphs cannot overflow the stack.
    """
    index: Dict[Node, int] = {}
    low: Dict[Node, int] = {}
    on_stack: Set[Node] = set()
    stack: List[Node] = []
    components: List[List[Node]] = []
    counter = 0

    for root in graph.nodes:
        if root in index:
            continue
        # Work items: (vertex, neighbour-iterator).  A vertex is
        # initialised when first pushed.
        work: List[Tuple[Node, object]] = []
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work.append((root, iter(graph.neighbors(root))))
        while work:
            u, it = work[-1]
            advanced = False
            for v, _w in it:  # type: ignore[union-attr]
                if v not in index:
                    index[v] = low[v] = counter
                    counter += 1
                    stack.append(v)
                    on_stack.add(v)
                    work.append((v, iter(graph.neighbors(v))))
                    advanced = True
                    break
                elif v in on_stack:
                    low[u] = min(low[u], index[v])
            if advanced:
                continue
            # All neighbours processed: finish u.
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[u])
            if low[u] == index[u]:
                component: List[Node] = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    component.append(w)
                    if w == u:
                        break
                components.append(component)
    return components


def condensation_order(graph: Graph) -> List[List[Node]]:
    """SCCs in topological order (sources first) via Kosaraju."""
    return kosaraju(graph)


# ----------------------------------------------------------------------
# Articulation points and bridges (undirected)
# ----------------------------------------------------------------------
def _lowlink(graph: Graph) -> Tuple[Dict[Node, int], Dict[Node, int], Dict[Node, object], List[Tuple[Node, Node, int]]]:
    """DFS discovery times, low values, parents, and tree edges.

    Edges are identified by an integer id (position in ``graph.edges``)
    rather than by endpoint pair, so *parallel edges* are handled
    correctly: the second copy of a doubled edge is a back edge, which
    lowers low[] and correctly prevents either copy being a bridge.
    Self-loops are ignored (they affect neither property).
    """
    # Build adjacency with edge ids.
    adj: Dict[Node, List[Tuple[Node, int]]] = {n: [] for n in graph.nodes}
    for eid, (u, v, _w) in enumerate(graph.edges):
        if u == v:
            continue
        adj[u].append((v, eid))
        if not graph.directed:
            adj[v].append((u, eid))
    disc: Dict[Node, int] = {}
    low: Dict[Node, int] = {}
    parent: Dict[Node, object] = {}
    tree_edges: List[Tuple[Node, Node, int]] = []
    clock = 0
    for root in graph.nodes:
        if root in disc:
            continue
        parent[root] = None
        disc[root] = low[root] = clock
        clock += 1
        # Stack frames: (vertex, incoming edge id, neighbour iterator)
        work: List[Tuple[Node, int, object]] = [(root, -1, iter(adj[root]))]
        while work:
            u, in_eid, it = work[-1]
            advanced = False
            for v, eid in it:  # type: ignore[union-attr]
                if eid == in_eid:
                    continue
                if v not in disc:
                    parent[v] = u
                    disc[v] = low[v] = clock
                    clock += 1
                    tree_edges.append((u, v, eid))
                    work.append((v, eid, iter(adj[v])))
                    advanced = True
                    break
                elif disc[v] < disc[u]:
                    # Back edge to an ancestor (count each once).
                    low[u] = min(low[u], disc[v])
            if advanced:
                continue
            work.pop()
            if work:
                p = work[-1][0]
                low[p] = min(low[p], low[u])
    return disc, low, parent, tree_edges


def articulation_points(graph: Graph) -> Set[Node]:
    """Vertices whose removal increases the number of components.

    Characterisation via DFS lowlink (undirected graph):
    * a DFS root is an articulation point iff it has >= 2 tree
      children (subtrees of a root only meet at the root);
    * a non-root u is one iff it has a tree child v with
      ``low[v] >= disc[u]`` -- v's subtree cannot reach a strict
      ancestor of u, so every path from it to the rest passes through u.

    Theta(V + E).  For directed input the underlying undirected graph
    is used (articulation is an undirected notion here).
    """
    disc, low, parent, tree_edges = _lowlink(graph)
    children: Dict[Node, List[Node]] = {n: [] for n in graph.nodes}
    for u, v, _eid in tree_edges:
        children[u].append(v)
    points: Set[Node] = set()
    for u in graph.nodes:
        if parent.get(u) is None:
            if len(children[u]) >= 2:
                points.add(u)
        else:
            for v in children[u]:
                if low[v] >= disc[u]:
                    points.add(u)
                    break
    return points


def bridges(graph: Graph) -> List[Tuple[Node, Node]]:
    """Edges whose removal increases the number of components.

    A tree edge (u, v) with v the child is a bridge iff
    ``low[v] > disc[u]``: v's subtree has no back edge to u or above,
    so (u, v) is the only connection.  Non-tree edges are never bridges
    (they lie on the cycle formed with the tree path).  Parallel edges
    are handled by edge ids in :func:`_lowlink`, so neither copy of a
    doubled edge is reported.  Theta(V + E).
    """
    disc, low, _parent, tree_edges = _lowlink(graph)
    return [(u, v) for (u, v, _eid) in tree_edges if low[v] > disc[u]]


def biconnected_components(graph: Graph) -> List[List[Node]]:
    """Edge-biconnected components (bridge-less components), via union-find.

    Two vertices are in the same bridge-less component iff every path
    between them... equivalently, iff they stay connected after removing
    any single edge.  Contracting all non-bridge edges with union-find
    gives exactly these components: bridges are the only edges between
    components.  Returns vertex groups.  Theta(V + E) plus alpha.
    """
    from .union_find import UnionFind

    bridge_set = {frozenset(e) for e in bridges(graph)}
    # Parallel edges: frozenset collapses them, but a doubled edge is
    # never a bridge, so it never enters bridge_set -- safe.
    uf = UnionFind(graph.nodes)
    for u, v, _w in graph.edges:
        if frozenset((u, v)) not in bridge_set:
            uf.union(u, v)
    return [sorted(group, key=repr) for group in uf.groups().values()]  # type: ignore[return-value]
