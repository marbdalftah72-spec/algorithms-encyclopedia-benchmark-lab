"""Graphs module -- Algorithms Encyclopedia, Module 2/8.

Pure Python standard library, implemented from scratch:

* traversal   -- BFS, DFS, topological sort (Kahn + DFS), components,
                 bipartiteness
* shortest    -- Dijkstra (heap + naive), Bellman-Ford, Floyd-Warshall,
                 A* (Manhattan / Euclidean / zero heuristics)
* mst         -- Prim (heap + naive), Kruskal
* flow        -- Edmonds-Karp, Dinic, naive Ford-Fulkerson,
                 Hopcroft-Karp and Kuhn bipartite matching, min cut
* connectivity-- SCC by Kosaraju and Tarjan, articulation points,
                 bridges, bridge-less components
* eulerian    -- Hierholzer trails (directed and undirected)
* union_find  -- disjoint-set union, path compression + union by size
* visualizer  -- Dijkstra vs A* grid exploration as SVG/HTML
* bench       -- large-graph benchmarks vs naive baselines

Every algorithm carries a docstring with its complexity and a proof
sketch (invariant / exchange argument / DP recurrence).  Property
tests in ``tests/`` check each algorithm against brute-force oracles
on random graphs.
"""

from .connectivity import (
    articulation_points,
    biconnected_components,
    bridges,
    condensation_order,
    kosaraju,
    tarjan_scc,
)
from .eulerian import eulerian_status, eulerian_trail, is_eulerian_trail
from .flow import (
    FlowNetwork,
    dinic,
    edmonds_karp,
    ford_fulkerson_naive,
    hopcroft_karp,
    kuhn_matching,
)
from .graph import INF, Graph, graph_from_edges, grid_graph
from .mst import kruskal, prim, prim_naive
from .shortest import (
    astar,
    bellman_ford,
    dijkstra,
    dijkstra_naive,
    euclidean,
    floyd_path,
    floyd_warshall,
    manhattan,
    reconstruct_path,
    zero_heuristic,
)
from .traversal import (
    bfs,
    bfs_path,
    connected_components,
    dfs,
    dfs_forest,
    has_cycle_directed,
    is_bipartite,
    topological_sort,
    topological_sort_dfs,
)
from .union_find import UnionFind

__all__ = [
    "INF",
    "Graph",
    "graph_from_edges",
    "grid_graph",
    "UnionFind",
    "bfs",
    "bfs_path",
    "dfs",
    "dfs_forest",
    "connected_components",
    "topological_sort",
    "topological_sort_dfs",
    "has_cycle_directed",
    "is_bipartite",
    "dijkstra",
    "dijkstra_naive",
    "bellman_ford",
    "floyd_warshall",
    "floyd_path",
    "astar",
    "manhattan",
    "euclidean",
    "zero_heuristic",
    "reconstruct_path",
    "prim",
    "prim_naive",
    "kruskal",
    "FlowNetwork",
    "ford_fulkerson_naive",
    "edmonds_karp",
    "dinic",
    "hopcroft_karp",
    "kuhn_matching",
    "kosaraju",
    "tarjan_scc",
    "condensation_order",
    "articulation_points",
    "bridges",
    "biconnected_components",
    "eulerian_status",
    "eulerian_trail",
    "is_eulerian_trail",
]
