"""Traversal: BFS, DFS, topological sort, components, bipartiteness.

All traversals here are Theta(V + E) time and Theta(V) extra space:
each vertex is enqueued/pushed and removed once, and each adjacency
entry is examined once, when its tail vertex is processed.  That single
accounting argument is the whole complexity proof for BFS and DFS.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

from .graph import Graph, Node


def bfs(graph: Graph, start: Node) -> Tuple[List[Node], Dict[Node, int], Dict[Node, Optional[Node]]]:
    """Breadth-first search from ``start``.

    Returns ``(order, dist, parent)``: visitation order, hop distance
    (``dist[start] == 0``; unreachable nodes are absent), and BFS-tree
    parent (``parent[start] is None``).

    Correctness invariant: the FIFO queue always holds vertices in
    non-decreasing ``dist`` order, and a vertex is labelled the first
    time it is discovered.  Induction on layers shows the label equals
    the true fewest-hops distance: every vertex at distance d is
    discovered from a vertex at distance d-1 before any vertex at
    distance d+1 can be discovered, because all distance-(d-1) vertices
    leave the queue first.  Hence BFS also yields shortest paths in
    unweighted graphs.
    """
    order: List[Node] = []
    dist: Dict[Node, int] = {}
    parent: Dict[Node, Optional[Node]] = {}
    if start not in graph:
        return order, dist, parent
    dist[start] = 0
    parent[start] = None
    queue = deque([start])
    while queue:
        u = queue.popleft()
        order.append(u)
        for v, _w in graph.neighbors(u):
            if v not in dist:
                dist[v] = dist[u] + 1
                parent[v] = u
                queue.append(v)
    return order, dist, parent


def bfs_path(graph: Graph, start: Node, goal: Node) -> Optional[List[Node]]:
    """A fewest-hops path start..goal, or None if unreachable."""
    _order, dist, parent = bfs(graph, start)
    if goal not in dist:
        return None
    path = []
    node: Optional[Node] = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path


def dfs(graph: Graph, start: Node) -> Tuple[List[Node], Dict[Node, Optional[Node]]]:
    """Iterative depth-first search; returns ``(preorder, parent)``.

    The explicit stack of iterators mirrors recursion exactly, so the
    preorder matches the recursive version while avoiding Python's
    recursion limit on deep graphs (a 10k-node path would overflow a
    recursive DFS).  Invariant: a vertex is marked when first pushed,
    so it is pushed and popped exactly once.
    """
    order: List[Node] = []
    parent: Dict[Node, Optional[Node]] = {}
    if start not in graph:
        return order, parent
    parent[start] = None
    stack: List[Tuple[Node, object]] = [(start, iter(graph.neighbors(start)))]
    order.append(start)
    while stack:
        u, it = stack[-1]
        advanced = False
        for v, _w in it:  # type: ignore[union-attr]
            if v not in parent:
                parent[v] = u
                order.append(v)
                stack.append((v, iter(graph.neighbors(v))))
                advanced = True
                break
        if not advanced:
            stack.pop()
    return order, parent


def dfs_forest(graph: Graph) -> Tuple[List[Node], Dict[Node, Optional[Node]], Dict[Node, int], Dict[Node, int]]:
    """DFS over every component with discovery/finish timestamps.

    Returns ``(preorder, parent, discovered, finished)`` where the
    timestamps come from one global counter incremented on both events.
    The parenthesis property -- intervals [discovered, finished] are
    either nested or disjoint -- is what makes finish-time order a
    topological order and what Tarjan's SCC/articulation algorithms
    build on.
    """
    order: List[Node] = []
    parent: Dict[Node, Optional[Node]] = {}
    discovered: Dict[Node, int] = {}
    finished: Dict[Node, int] = {}
    clock = 0
    for root in graph.nodes:
        if root in parent:
            continue
        parent[root] = None
        discovered[root] = clock
        clock += 1
        order.append(root)
        stack: List[Tuple[Node, object]] = [(root, iter(graph.neighbors(root)))]
        while stack:
            u, it = stack[-1]
            advanced = False
            for v, _w in it:  # type: ignore[union-attr]
                if v not in parent:
                    parent[v] = u
                    discovered[v] = clock
                    clock += 1
                    order.append(v)
                    stack.append((v, iter(graph.neighbors(v))))
                    advanced = True
                    break
            if not advanced:
                finished[u] = clock
                clock += 1
                stack.pop()
    return order, parent, discovered, finished


def connected_components(graph: Graph) -> List[List[Node]]:
    """Connected components (weakly connected if directed).  Theta(V+E).

    For a directed graph this runs BFS on the underlying undirected
    version.  Each BFS tree is exactly one component: BFS reaches every
    vertex connected to the start (induction on path length) and no
    vertex outside it (every traversed edge stays inside).
    """
    if graph.directed:
        undirected = Graph(directed=False)
        undirected.add_nodes(graph.nodes)
        for u, v, w in graph.edges:
            undirected.add_edge(u, v, w)
        graph = undirected
    seen = set()
    components: List[List[Node]] = []
    for node in graph.nodes:
        if node in seen:
            continue
        order, _dist, _parent = bfs(graph, node)
        seen.update(order)
        components.append(order)
    return components


def topological_sort(graph: Graph) -> Optional[List[Node]]:
    """Kahn's algorithm.  Returns a topological order, or None if cyclic.

    Proof sketch: a finite DAG always has a source (in-degree 0) --
    follow predecessor links; they cannot repeat (acyclic) so they must
    stop.  Emitting a source and deleting its out-edges leaves a smaller
    DAG, so induction gives a full order.  Conversely, if Kahn stalls
    with vertices left, every remaining vertex has in-degree >= 1 within
    the remainder, and following predecessors inside a finite set must
    eventually repeat a vertex: a directed cycle.  So "stalls" is an
    exact cycle detector, not a heuristic.

    Theta(V + E): in-degrees are computed in one scan; each vertex is
    emitted once and each edge relaxes one in-degree once.
    """
    indeg = graph.in_degrees()
    queue = deque([n for n in graph.nodes if indeg[n] == 0])
    order: List[Node] = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v, _w in graph.neighbors(u):
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if len(order) != len(graph):
        return None
    return order


def topological_sort_dfs(graph: Graph) -> Optional[List[Node]]:
    """Topological order by decreasing DFS finish time; None if cyclic.

    For every arc u->v in a DAG, finish[v] < finish[u]: when u is
    discovered, v is either undiscovered (then v becomes a descendant
    and finishes first), already finished, or still open -- but "open"
    would mean v is an ancestor of u, i.e. a path v..u plus arc u->v is
    a cycle.  Sorting by decreasing finish time therefore puts u before
    v for every arc.  Cycle detection uses the same open-vertex test
    (a back edge to a grey vertex).
    """
    WHITE, GREY, BLACK = 0, 1, 2
    color = {n: WHITE for n in graph.nodes}
    finish_order: List[Node] = []
    for root in graph.nodes:
        if color[root] != WHITE:
            continue
        color[root] = GREY
        stack: List[Tuple[Node, object]] = [(root, iter(graph.neighbors(root)))]
        while stack:
            u, it = stack[-1]
            advanced = False
            for v, _w in it:  # type: ignore[union-attr]
                if color[v] == GREY:
                    return None  # back edge => directed cycle
                if color[v] == WHITE:
                    color[v] = GREY
                    stack.append((v, iter(graph.neighbors(v))))
                    advanced = True
                    break
            if not advanced:
                color[u] = BLACK
                finish_order.append(u)
                stack.pop()
    finish_order.reverse()
    return finish_order


def has_cycle_directed(graph: Graph) -> bool:
    """True iff the directed graph contains a directed cycle."""
    return topological_sort(graph) is None


def is_bipartite(graph: Graph) -> Tuple[bool, Dict[Node, int]]:
    """Two-colouring test.  Returns ``(ok, colour)`` with colours 0/1.

    A graph is bipartite iff it has no odd cycle.  BFS colouring by
    distance parity forces adjacent vertices to opposite colours; the
    only possible conflict is an edge joining equal colours, which
    closes an odd cycle (two equal-length paths plus that edge), and
    any odd cycle forces such a conflict.  Theta(V + E).
    """
    if graph.directed:  # bipartiteness is about the underlying graph
        undirected = Graph(directed=False)
        undirected.add_nodes(graph.nodes)
        for u, v, w in graph.edges:
            undirected.add_edge(u, v, w)
        graph = undirected
    colour: Dict[Node, int] = {}
    for root in graph.nodes:
        if root in colour:
            continue
        colour[root] = 0
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v, _w in graph.neighbors(u):
                if v not in colour:
                    colour[v] = colour[u] ^ 1
                    queue.append(v)
                elif colour[v] == colour[u]:
                    return False, colour
    return True, colour
