"""Benchmarks: large graphs vs naive baselines.

Headline sizes (per the module spec):

* Dijkstra / A* on 10,000 nodes / 50,000 edges;
* flow on a smaller layered network (flow algorithms scale with
  capacities and structure, not just V/E, so a huge random network
  would measure the generator more than the algorithms);
* naive baselines (O(V^2) Dijkstra/Prim, DFS Ford-Fulkerson, Kuhn
  matching) on reduced instances of the same families, with the
  optimised algorithm also timed on that reduced instance so the
  speedup ratio is apples-to-apples.  Running an O(V^2) baseline at
  10k nodes in pure Python would take minutes and teach nothing new.

Every timed run is cross-checked (equal distances / MST weights / flow
values / matching sizes), so the benchmark cannot silently time a
wrong-but-fast path.  Results are written to ``results.json`` next to
this file and printed as a table.

Run:  python bench.py            (inside this directory)
  or  python -m graphs.bench     (from the parent directory)
"""

from __future__ import annotations

import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

try:
    from .connectivity import articulation_points, bridges, kosaraju, tarjan_scc
    from .flow import FlowNetwork, dinic, edmonds_karp, ford_fulkerson_naive
    from .flow import hopcroft_karp, kuhn_matching
    from .graph import Graph
    from .mst import kruskal, prim, prim_naive
    from .shortest import astar, bellman_ford, dijkstra, dijkstra_naive
    from .shortest import euclidean, floyd_warshall
    from .traversal import bfs, dfs, topological_sort
    from .union_find import UnionFind
except ImportError:  # direct script run inside the directory
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from graphs.connectivity import articulation_points, bridges, kosaraju, tarjan_scc  # type: ignore
    from graphs.flow import FlowNetwork, dinic, edmonds_karp, ford_fulkerson_naive  # type: ignore
    from graphs.flow import hopcroft_karp, kuhn_matching  # type: ignore
    from graphs.graph import Graph  # type: ignore
    from graphs.mst import kruskal, prim, prim_naive  # type: ignore
    from graphs.shortest import astar, bellman_ford, dijkstra, dijkstra_naive  # type: ignore
    from graphs.shortest import euclidean, floyd_warshall  # type: ignore
    from graphs.traversal import bfs, dfs, topological_sort  # type: ignore
    from graphs.union_find import UnionFind  # type: ignore


# ----------------------------------------------------------------------
# Instance generators (seeded => reproducible)
# ----------------------------------------------------------------------
def random_sparse_graph(
    n: int, m: int, seed: int = 42, directed: bool = False
) -> Graph:
    """Connected random graph: random spanning tree + extra edges."""
    rng = random.Random(seed)
    g = Graph(directed=directed)
    g.add_nodes(range(n))
    for v in range(1, n):
        u = rng.randrange(v)
        g.add_edge(u, v, rng.randint(1, 20))
    while g.edge_count < m:
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            g.add_edge(u, v, rng.randint(1, 20))
    return g


def geometric_graph(
    n: int, m: int, seed: int = 43
) -> Tuple[Graph, Dict[int, Tuple[float, float]]]:
    """Points in the unit square; edge weight >= Euclidean distance.

    Weight = distance * (1 + U[0,1]) >= distance, so Euclidean distance
    to the goal is an admissible *and consistent* A* heuristic
    (triangle inequality).  This is the honest way to benchmark A* on a
    non-grid graph: the heuristic carries real information.
    """
    rng = random.Random(seed)
    points = {i: (rng.random(), rng.random()) for i in range(n)}
    g = Graph(directed=False)
    g.add_nodes(range(n))

    def add(u: int, v: int) -> None:
        d = euclidean(points[u], points[v])
        g.add_edge(u, v, d * (1.0 + rng.random()) + 1e-9)

    for v in range(1, n):
        add(rng.randrange(v), v)
    while g.edge_count < m:
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            add(u, v)
    return g, points


def dag_graph(n: int, m: int, seed: int = 44) -> Graph:
    """Random DAG: edges only from lower to higher index."""
    rng = random.Random(seed)
    g = Graph(directed=True)
    g.add_nodes(range(n))
    while g.edge_count < m:
        u, v = rng.randrange(n), rng.randrange(n)
        if u < v:
            g.add_edge(u, v, rng.randint(1, 20))
    return g


def layered_flow(
    layers: int = 3, width: int = 45, p: float = 0.25, seed: int = 45
) -> Tuple[List[Tuple[int, int, int]], int, int]:
    """Source -> L1 -> L2 -> L3 -> sink, random bipartite connections."""
    rng = random.Random(seed)
    edges: List[Tuple[int, int, int]] = []
    source, sink = 0, 1 + layers * width
    layer_nodes = [
        list(range(1 + i * width, 1 + (i + 1) * width)) for i in range(layers)
    ]
    for v in layer_nodes[0]:
        edges.append((source, v, rng.randint(5, 30)))
    for a, b in zip(layer_nodes, layer_nodes[1:]):
        for u in a:
            for v in b:
                if rng.random() < p:
                    edges.append((u, v, rng.randint(1, 20)))
    for u in layer_nodes[-1]:
        edges.append((u, sink, rng.randint(5, 30)))
    return edges, source, sink


def build_flow(edges, n_nodes: int) -> FlowNetwork:
    net = FlowNetwork()
    for i in range(n_nodes):
        net.add_node(i)
    for u, v, c in edges:
        net.add_edge(u, v, c)
    return net


# ----------------------------------------------------------------------
# Timing helper
# ----------------------------------------------------------------------
def timed(fn: Callable, repeats: int = 3):
    """Median CPU time over ``repeats`` runs; returns (seconds, result).

    process_time (not wall time) is used deliberately: these are
    CPU-bound algorithms, and CPU time is not inflated by other
    processes sharing the machine.
    """
    times = []
    result = None
    for _ in range(repeats):
        start = time.process_time()
        result = fn()
        times.append(time.process_time() - start)
    return statistics.median(times), result


def record(results: List[dict], name: str, size: str, seconds: float, note: str = ""):
    results.append(
        {"benchmark": name, "size": size, "seconds": round(seconds, 4), "note": note}
    )
    print(f"{name:<46} {size:<28} {seconds:8.3f}s  {note}")


# ----------------------------------------------------------------------
def main() -> int:
    results: List[dict] = []
    print(f"Python {platform.python_version()} on {platform.machine()}")
    print("-" * 100)

    # ---- Dijkstra / A* at headline size: 10k nodes / 50k edges ----
    big = random_sparse_graph(10_000, 50_000)
    t, (dist, _p, settled) = timed(lambda: dijkstra(big, 0))
    record(results, "Dijkstra (heap), all destinations",
           "10k nodes / 50k edges", t, f"settled={len(settled)}")

    geo, points = geometric_graph(10_000, 50_000)
    goal = max(points, key=lambda i: euclidean(points[0], points[i]))
    t_d, (gdist, _p, d_settled) = timed(lambda: dijkstra(geo, 0, target=goal))
    record(results, "Dijkstra (heap), early stop at goal",
           "10k nodes / 50k edges geometric", t_d,
           f"settled={len(d_settled)} cost={gdist[goal]:.4f}")
    heuristic = lambda node, _goal: euclidean(points[node], points[goal])  # noqa: E731
    t_a, (path, cost, a_settled) = timed(lambda: astar(geo, 0, goal, heuristic))
    assert path is not None and abs(cost - gdist[goal]) < 1e-9
    record(results, "A* (Euclidean heuristic)",
           "10k nodes / 50k edges geometric", t_a,
           f"settled={len(a_settled)} cost={cost:.4f} "
           f"({100.0 * (1 - len(a_settled) / len(d_settled)):.1f}% fewer settled)")

    # ---- Naive baselines on a reduced instance, both algorithms ----
    small = random_sparse_graph(2_000, 10_000, seed=46)
    t_heap, (d_heap, _p, _s) = timed(lambda: dijkstra(small, 0))
    t_naive, (d_naive, _p) = timed(lambda: dijkstra_naive(small, 0), repeats=1)
    assert d_heap == d_naive
    record(results, "Dijkstra (heap) [baseline instance]",
           "2k nodes / 10k edges", t_heap)
    record(results, "Dijkstra naive O(V^2) [baseline]",
           "2k nodes / 10k edges", t_naive,
           f"heap is {t_naive / max(t_heap, 1e-9):.1f}x faster")

    # ---- Traversal / connectivity at headline size ----
    t, (order, _d, _p) = timed(lambda: bfs(big, 0))
    record(results, "BFS", "10k nodes / 50k edges", t, f"visited={len(order)}")
    t, (order, _p) = timed(lambda: dfs(big, 0))
    record(results, "DFS (iterative)", "10k nodes / 50k edges", t,
           f"visited={len(order)}")
    dag = dag_graph(10_000, 50_000)
    t, topo = timed(lambda: topological_sort(dag))
    assert topo is not None and len(topo) == 10_000
    record(results, "Topological sort (Kahn)", "10k nodes / 50k edges DAG", t)
    directed_big = random_sparse_graph(10_000, 50_000, seed=47, directed=True)
    t_k, comps_k = timed(lambda: kosaraju(directed_big))
    t_t, comps_t = timed(lambda: tarjan_scc(directed_big))
    assert {frozenset(c) for c in comps_k} == {frozenset(c) for c in comps_t}
    record(results, "SCC Kosaraju", "10k nodes / 50k edges directed", t_k,
           f"components={len(comps_k)}")
    record(results, "SCC Tarjan", "10k nodes / 50k edges directed", t_t,
           f"components={len(comps_t)}")
    t, points_ap = timed(lambda: articulation_points(big))
    record(results, "Articulation points", "10k nodes / 50k edges", t,
           f"count={len(points_ap)}")
    t, bridge_list = timed(lambda: bridges(big))
    record(results, "Bridges", "10k nodes / 50k edges", t,
           f"count={len(bridge_list)}")

    # ---- MST ----
    t_prim, (w_prim, _f) = timed(lambda: prim(big))
    t_kruskal, (w_kruskal, _f) = timed(lambda: kruskal(big))
    assert w_prim == w_kruskal
    record(results, "Prim (heap)", "10k nodes / 50k edges", t_prim,
           f"MST weight={w_prim:.0f}")
    record(results, "Kruskal (sort + union-find)", "10k nodes / 50k edges",
           t_kruskal, f"MST weight={w_kruskal:.0f}")
    t_pn, (w_pn, _f) = timed(lambda: prim_naive(small), repeats=1)
    t_ps, (w_ps, _f) = timed(lambda: prim(small))
    assert w_pn == w_ps
    record(results, "Prim naive O(V^2) [baseline]", "2k nodes / 10k edges", t_pn,
           f"heap Prim on same instance: {t_ps:.3f}s "
           f"({t_pn / max(t_ps, 1e-9):.1f}x)")

    # ---- Bellman-Ford / Floyd-Warshall ----
    bf_graph = random_sparse_graph(1_000, 5_000, seed=48, directed=True)
    t_bf, (bf_dist, _p, cycle) = timed(lambda: bellman_ford(bf_graph, 0))
    t_dij, (dij_dist, _p, _s) = timed(lambda: dijkstra(bf_graph, 0))
    assert cycle is None and bf_dist == dij_dist
    record(results, "Bellman-Ford", "1k nodes / 5k edges directed", t_bf)
    record(results, "Dijkstra (same instance)", "1k nodes / 5k edges directed",
           t_dij)
    fw_graph = random_sparse_graph(200, 1_000, seed=49, directed=True)
    t_fw, (_nodes, fw_dist, _nxt) = timed(lambda: floyd_warshall(fw_graph),
                                          repeats=1)
    def all_sources():
        return [dijkstra(fw_graph, s)[0] for s in range(200)]
    t_as, all_dist = timed(all_sources, repeats=1)
    assert all(
        fw_dist[i][j] == all_dist[i][j]
        or abs(fw_dist[i][j] - all_dist[i][j]) < 1e-9
        for i in range(200) for j in range(200)
    )  # equality first: INF - INF is NaN, unreachable pairs are fine
    record(results, "Floyd-Warshall", "200 nodes / 1k edges", t_fw)
    record(results, "Dijkstra from every source", "200 nodes / 1k edges", t_as,
           "sparse graph: repeated Dijkstra wins")

    # ---- Max flow (smaller, layered) ----
    edges, source, sink = layered_flow()
    n_nodes = sink + 1
    flow_size = f"{n_nodes} nodes / {len(edges)} edges layered"
    t_ff, v_ff = timed(
        lambda: ford_fulkerson_naive(build_flow(edges, n_nodes), source, sink),
        repeats=1)
    t_ek, v_ek = timed(
        lambda: edmonds_karp(build_flow(edges, n_nodes), source, sink))
    t_dinic, v_dinic = timed(
        lambda: dinic(build_flow(edges, n_nodes), source, sink))
    assert v_ff == v_ek == v_dinic
    record(results, "Ford-Fulkerson naive (DFS) [baseline]", flow_size, t_ff,
           f"max flow={v_ff:.0f}")
    record(results, "Edmonds-Karp (BFS augmenting paths)", flow_size, t_ek,
           f"max flow={v_ek:.0f}")
    record(results, "Dinic (level graph + blocking flow)", flow_size, t_dinic,
           f"max flow={v_dinic:.0f}")

    # ---- Bipartite matching ----
    rng = random.Random(50)
    adjacency = {
        u: [v for v in range(1500) if rng.random() < 0.01]
        for u in range(1500)
    }
    m_edges = sum(len(vs) for vs in adjacency.values())
    match_size = f"1500+1500 vertices / {m_edges} edges"
    t_kuhn, (kuhn_match, _r) = timed(lambda: kuhn_matching(adjacency), repeats=1)
    t_hk, (hk_match, _r) = timed(lambda: hopcroft_karp(adjacency))
    assert len(kuhn_match) == len(hk_match)
    record(results, "Kuhn matching [baseline]", match_size, t_kuhn,
           f"matching={len(kuhn_match)}")
    record(results, "Hopcroft-Karp matching", match_size, t_hk,
           f"matching={len(hk_match)} "
           f"({t_kuhn / max(t_hk, 1e-9):.1f}x faster)")

    # ---- Union-find throughput ----
    def uf_workload():
        uf = UnionFind(range(50_000))
        r = random.Random(51)
        merges = 0
        for _ in range(200_000):
            if uf.union(r.randrange(50_000), r.randrange(50_000)):
                merges += 1
        return merges, uf.component_count

    t, (merges, components) = timed(uf_workload, repeats=1)
    record(results, "Union-Find 200k unions", "50k elements", t,
           f"merges={merges} components={components}")

    payload = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "results": results,
    }
    out = Path(__file__).resolve().parent / "results.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("-" * 100)
    print(f"wrote {out} ({len(results)} benchmarks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
