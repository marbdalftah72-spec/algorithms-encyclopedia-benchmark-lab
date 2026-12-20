"""Property tests: every algorithm vs a brute-force oracle on random graphs.

Oracles are deliberately naive and share no code with the
implementations (enumerate all simple paths / edge subsets / vertex
subsets / colourings / matchings, or remove-and-recount).  Random
instances are seeded, so failures reproduce exactly.

Run from the parent of this package:
    python -m unittest discover -s graphs/tests -v
or from anywhere:
    python -m unittest discover -s <path-to>/graphs/tests -v
"""

import itertools
import random
import sys
import unittest
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from graphs import (  # noqa: E402
    FlowNetwork,
    Graph,
    UnionFind,
    articulation_points,
    astar,
    bellman_ford,
    bfs,
    bridges,
    connected_components,
    dfs,
    dijkstra,
    dijkstra_naive,
    dinic,
    edmonds_karp,
    eulerian_status,
    eulerian_trail,
    floyd_path,
    floyd_warshall,
    ford_fulkerson_naive,
    grid_graph,
    hopcroft_karp,
    is_bipartite,
    is_eulerian_trail,
    kosaraju,
    kruskal,
    kuhn_matching,
    manhattan,
    prim,
    prim_naive,
    reconstruct_path,
    tarjan_scc,
    topological_sort,
    topological_sort_dfs,
    zero_heuristic,
)

INF = float("inf")


# ----------------------------------------------------------------------
# Random instance generators + brute-force oracles
# ----------------------------------------------------------------------
def random_graph(rng, n, p, directed=False, wlo=1, whi=9):
    g = Graph(directed=directed)
    g.add_nodes(range(n))
    for u in range(n):
        for v in range(n):
            if u == v:
                continue
            if not directed and v <= u:
                continue
            if rng.random() < p:
                g.add_edge(u, v, rng.randint(wlo, whi))
    return g


def brute_shortest(graph, start):
    """Shortest distances by enumerating all simple paths (n small)."""
    best = {node: INF for node in graph.nodes}
    best[start] = 0.0
    stack = [(start, 0.0, frozenset([start]))]
    while stack:
        u, d, seen = stack.pop()
        if d < best[u]:
            best[u] = d
        for v, w in graph.neighbors(u):
            if v not in seen:
                stack.append((v, d + w, seen | {v}))
    return best


def brute_reachable(graph, start):
    seen = {start}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v, _w in graph.neighbors(u):
            if v not in seen:
                seen.add(v)
                queue.append(v)
    return seen


def brute_components(graph, banned_vertex=None, banned_edge=None):
    """Component count of the underlying undirected graph, with removals."""
    nodes = [n for n in graph.nodes if n != banned_vertex]
    adj = {n: [] for n in nodes}
    edges = list(graph.edges)
    for i, (u, v, _w) in enumerate(edges):
        if i == banned_edge or u == banned_vertex or v == banned_vertex:
            continue
        if u != v:
            adj[u].append(v)
            adj[v].append(u)
    seen = set()
    count = 0
    for n in nodes:
        if n in seen:
            continue
        count += 1
        stack = [n]
        seen.add(n)
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
    return count


def brute_mst_weight(graph):
    """Minimum spanning forest weight by enumerating edge subsets."""
    edges = [e for e in graph.edges if e[0] != e[1]]
    n_comp = brute_components(graph)
    need = len(graph) - n_comp
    best = INF
    for subset in itertools.combinations(edges, need):
        uf = UnionFind(graph.nodes)
        ok = True
        for u, v, _w in subset:
            if not uf.union(u, v):
                ok = False
                break
        if ok and uf.component_count == n_comp:
            best = min(best, sum(w for _u, _v, w in subset))
    return 0.0 if need == 0 else best


def brute_min_cut(n, edges, s, t):
    """Minimum s-t cut capacity by enumerating the source side."""
    others = [v for v in range(n) if v != s and v != t]
    best = INF
    for r in range(len(others) + 1):
        for extra in itertools.combinations(others, r):
            side = {s} | set(extra)
            cap = sum(c for u, v, c in edges if u in side and v not in side)
            best = min(best, cap)
    return best


def brute_matching_size(adjacency):
    """Maximum bipartite matching by DP over subsets of the right side."""
    left = list(adjacency)
    right = sorted({v for vs in adjacency.values() for v in vs}, key=repr)
    index = {v: i for i, v in enumerate(right)}
    # dp[mask] = reachable using some prefix of left vertices; iterate.
    reachable = {0}
    for u in left:
        nxt = set(reachable)
        for mask in reachable:
            for v in adjacency[u]:
                bit = 1 << index[v]
                if not mask & bit:
                    nxt.add(mask | bit)
        reachable = nxt
    return max(bin(mask).count("1") for mask in reachable)


def random_flow(rng, n, p, cap_hi=20):
    edges = []
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < p:
                edges.append((u, v, rng.randint(1, cap_hi)))
    return edges


def build_flow(n, edges):
    net = FlowNetwork()
    for i in range(n):
        net.add_node(i)
    for u, v, c in edges:
        net.add_edge(u, v, c)
    return net


# ----------------------------------------------------------------------
class TestTraversal(unittest.TestCase):
    def test_bfs_distances_vs_brute(self):
        rng = random.Random(101)
        for _ in range(200):
            n = rng.randint(1, 8)
            g = random_graph(rng, n, rng.choice([0.2, 0.4, 0.6]),
                             directed=rng.random() < 0.5, wlo=1, whi=1)
            start = rng.randrange(n)
            order, dist, parent = bfs(g, start)
            brute = brute_shortest(g, start)
            for node in g.nodes:
                expected = brute[node]
                if expected == INF:
                    self.assertNotIn(node, dist)
                else:
                    self.assertEqual(dist[node], expected)
            self.assertEqual(set(order), set(dist))
            self.assertIsNone(parent[start])

    def test_dfs_visits_exactly_reachable(self):
        rng = random.Random(102)
        for _ in range(200):
            n = rng.randint(1, 12)
            g = random_graph(rng, n, 0.3, directed=rng.random() < 0.5)
            start = rng.randrange(n)
            order, parent = dfs(g, start)
            self.assertEqual(set(order), brute_reachable(g, start))
            self.assertEqual(len(order), len(set(order)))

    def test_connected_components_vs_brute(self):
        rng = random.Random(103)
        for _ in range(200):
            n = rng.randint(0, 12)
            g = random_graph(rng, n, rng.choice([0.1, 0.3, 0.6]),
                             directed=rng.random() < 0.5)
            comps = connected_components(g)
            self.assertEqual(len(comps), brute_components(g))
            flat = [x for comp in comps for x in comp]
            self.assertEqual(sorted(flat), list(range(n)))

    def test_topological_sort_valid_or_cycle(self):
        rng = random.Random(104)
        for _ in range(250):
            n = rng.randint(1, 7)
            if rng.random() < 0.5:
                # Guaranteed DAG: edges only forward in a random order.
                perm = list(range(n))
                rng.shuffle(perm)
                pos = {node: i for i, node in enumerate(perm)}
                g = Graph(directed=True)
                g.add_nodes(range(n))
                for u in range(n):
                    for v in range(n):
                        if pos[u] < pos[v] and rng.random() < 0.3:
                            g.add_edge(u, v)
            else:
                g = random_graph(rng, n, 0.25, directed=True)
            for algo in (topological_sort, topological_sort_dfs):
                order = algo(g)
                if order is None:
                    # Brute: no permutation is a valid topo order.
                    for perm in itertools.permutations(range(n)):
                        pos = {node: i for i, node in enumerate(perm)}
                        self.assertFalse(
                            all(pos[u] < pos[v] for u, v, _w in g.edges),
                            f"{algo.__name__} reported cycle but {perm} works",
                        )
                else:
                    self.assertEqual(sorted(order), list(range(n)))
                    pos = {node: i for i, node in enumerate(order)}
                    for u, v, _w in g.edges:
                        self.assertLess(pos[u], pos[v])

    def test_bipartite_vs_brute_colourings(self):
        rng = random.Random(105)
        for _ in range(200):
            n = rng.randint(1, 8)
            g = random_graph(rng, n, rng.choice([0.3, 0.5, 0.8]))
            ok, colour = is_bipartite(g)
            brute_ok = any(
                all(bits[u] != bits[v] for u, v, _w in g.edges if u != v)
                for bits in itertools.product([0, 1], repeat=n)
            ) and all(u != v for u, v, _w in g.edges)
            self.assertEqual(ok, brute_ok)
            if ok:
                for u, v, _w in g.edges:
                    self.assertNotEqual(colour[u], colour[v])


class TestShortestPaths(unittest.TestCase):
    def test_dijkstra_vs_brute_and_naive(self):
        rng = random.Random(201)
        for _ in range(200):
            n = rng.randint(1, 8)
            g = random_graph(rng, n, rng.choice([0.25, 0.5, 0.8]),
                             directed=rng.random() < 0.5)
            start = rng.randrange(n)
            dist, parent, settled = dijkstra(g, start)
            self.assertEqual(dist, brute_shortest(g, start))
            naive_dist, _ = dijkstra_naive(g, start)
            self.assertEqual(dist, naive_dist)
            # Settled order is non-decreasing in distance.
            settled_dists = [dist[x] for x in settled]
            self.assertEqual(settled_dists, sorted(settled_dists))
            # Parent paths really achieve the distances.
            for node in g.nodes:
                if dist[node] < INF and node != start:
                    path = reconstruct_path(parent, start, node)
                    self.assertIsNotNone(path)
                    self.assertEqual(path[0], start)
                    self.assertEqual(path[-1], node)

    def test_dijkstra_rejects_negative(self):
        g = Graph(directed=True)
        g.add_edge(0, 1, -1)
        with self.assertRaises(ValueError):
            dijkstra(g, 0)

    def test_bellman_ford_negative_weights_no_cycle(self):
        rng = random.Random(202)
        for _ in range(200):
            n = rng.randint(2, 9)
            # DAG with negative weights: no cycles at all.
            perm = list(range(n))
            rng.shuffle(perm)
            pos = {node: i for i, node in enumerate(perm)}
            g = Graph(directed=True)
            g.add_nodes(range(n))
            for u in range(n):
                for v in range(n):
                    if pos[u] < pos[v] and rng.random() < 0.4:
                        g.add_edge(u, v, rng.randint(-5, 9))
            start = perm[0]
            dist, _parent, cycle = bellman_ford(g, start)
            self.assertIsNone(cycle)
            self.assertEqual(dist, brute_shortest(g, start))

    def test_bellman_ford_detects_negative_cycle(self):
        rng = random.Random(203)
        for _ in range(100):
            n = rng.randint(3, 8)
            g = random_graph(rng, n, 0.4, directed=True, wlo=1, whi=5)
            # Plant a reachable negative cycle 0 -> a -> b -> 0.
            a, b = rng.sample(range(1, n), 2) if n > 3 else (1, 2)
            g.add_edge(0, a, 1)
            g.add_edge(a, b, 1)
            g.add_edge(b, 0, -10)
            _dist, _parent, cycle = bellman_ford(g, 0)
            self.assertIsNotNone(cycle)
            self.assertEqual(cycle[0], cycle[-1])
            # The reported cycle really has negative total weight
            # (using the cheapest parallel edge for each step).
            cheapest = {}
            for u, v, w in g.edges:
                cheapest[(u, v)] = min(w, cheapest.get((u, v), INF))
            total = sum(cheapest[(x, y)] for x, y in zip(cycle, cycle[1:]))
            self.assertLess(total, 0)

    def test_floyd_warshall_vs_brute_all_pairs(self):
        rng = random.Random(204)
        for _ in range(80):
            n = rng.randint(1, 7)
            directed = rng.random() < 0.5
            g = random_graph(rng, n, rng.choice([0.3, 0.5]),
                             directed=directed, wlo=1, whi=9)
            nodes, dist, nxt = floyd_warshall(g)
            index = {node: i for i, node in enumerate(nodes)}
            for s in range(n):
                brute = brute_shortest(g, s)
                for t in range(n):
                    self.assertEqual(dist[index[s]][index[t]], brute[t])
                    path = floyd_path(nodes, nxt, s, t)
                    if brute[t] == INF:
                        self.assertIsNone(path)
                    else:
                        self.assertEqual(path[0], s)
                        self.assertEqual(path[-1], t)

    def test_astar_grid_matches_dijkstra_and_explores_less(self):
        rng = random.Random(205)
        for trial in range(60):
            rows, cols = 20, 30
            obstacles = {
                (r, c)
                for r in range(rows)
                for c in range(cols)
                if rng.random() < 0.2
            }
            start, goal = (10, 0), (10, cols - 1)
            obstacles.discard(start)
            obstacles.discard(goal)
            g = grid_graph(rows, cols, obstacles=obstacles)
            dist, _parent, d_settled = dijkstra(g, start, target=goal)
            path, cost, a_settled = astar(g, start, goal, manhattan)
            self.assertEqual(cost, dist[goal])
            if cost < INF:
                self.assertIsNotNone(path)
                self.assertEqual(len(path) - 1, cost)  # unit weights
                self.assertLessEqual(len(a_settled), len(d_settled) + 1)
            else:
                self.assertIsNone(path)
            # h = 0 degenerates to Dijkstra: same cost.
            _p, cost0, _s = astar(g, start, goal, zero_heuristic)
            self.assertEqual(cost0, dist[goal])

    def test_astar_weighted_grid(self):
        g = grid_graph(15, 15, weighted=True, seed=3)
        dist, _p, _s = dijkstra(g, (0, 0), target=(14, 14))
        # Entry costs >= 1, so Manhattan distance is still admissible.
        path, cost, _settled = astar(g, (0, 0), (14, 14), manhattan)
        self.assertEqual(cost, dist[(14, 14)])
        self.assertIsNotNone(path)


class TestMST(unittest.TestCase):
    def test_prim_kruskal_vs_brute(self):
        rng = random.Random(301)
        for _ in range(120):
            n = rng.randint(1, 7)
            g = random_graph(rng, n, rng.choice([0.3, 0.5, 0.8]))
            expected = brute_mst_weight(g)
            for algo in (prim, prim_naive, kruskal):
                total, forest = algo(g)
                self.assertEqual(total, expected, algo.__name__)
                self.assertEqual(len(forest), n - brute_components(g))
                uf = UnionFind(range(n))
                for u, v, _w in forest:
                    self.assertTrue(uf.union(u, v), "forest has a cycle")

    def test_mst_agreement_larger(self):
        rng = random.Random(302)
        for _ in range(50):
            g = random_graph(rng, 60, 0.08, wlo=1, whi=100)
            totals = {algo(g)[0] for algo in (prim, prim_naive, kruskal)}
            self.assertEqual(len(totals), 1)


class TestFlow(unittest.TestCase):
    def test_max_flow_equals_brute_min_cut(self):
        rng = random.Random(401)
        for _ in range(150):
            n = rng.randint(2, 8)
            edges = random_flow(rng, n, rng.choice([0.3, 0.5]))
            expected = brute_min_cut(n, edges, 0, n - 1)
            for algo in (ford_fulkerson_naive, edmonds_karp, dinic):
                net = build_flow(n, edges)
                value = algo(net, 0, n - 1)
                self.assertEqual(value, expected, algo.__name__)
                # Min-cut identity on the solved network.
                _side, cut = net.min_cut(0)
                self.assertEqual(sum(c for _u, _v, c in cut), value)
                # Capacity + conservation of the produced flow.
                balance = Counter()
                for u, v, flow, cap in net.flow_on_edges():
                    self.assertGreaterEqual(flow, -1e-9)
                    self.assertLessEqual(flow, cap + 1e-9)
                    balance[u] -= flow
                    balance[v] += flow
                for node in range(1, n - 1):
                    self.assertAlmostEqual(balance[node], 0.0)
                self.assertAlmostEqual(balance[n - 1], value)

    def test_flow_agreement_larger(self):
        rng = random.Random(402)
        for _ in range(30):
            n = 40
            edges = random_flow(rng, n, 0.08, cap_hi=50)
            values = {
                algo(build_flow(n, edges), 0, n - 1)
                for algo in (edmonds_karp, dinic, ford_fulkerson_naive)
            }
            self.assertEqual(len(values), 1)

    def test_matching_vs_brute(self):
        rng = random.Random(403)
        for _ in range(250):
            nl = rng.randint(0, 7)
            nr = rng.randint(0, 7)
            adjacency = {
                u: [v for v in range(nr) if rng.random() < 0.4]
                for u in range(nl)
            }
            expected = brute_matching_size(adjacency)
            for algo in (hopcroft_karp, kuhn_matching):
                match_left, match_right = algo(adjacency)
                self.assertEqual(len(match_left), expected, algo.__name__)
                self.assertEqual(len(match_left), len(match_right))
                for u, v in match_left.items():
                    self.assertIn(v, adjacency[u])
                    self.assertEqual(match_right[v], u)

    def test_matching_agreement_larger(self):
        rng = random.Random(404)
        for _ in range(30):
            adjacency = {
                u: [v for v in range(80) if rng.random() < 0.05]
                for u in range(80)
            }
            hk, _ = hopcroft_karp(adjacency)
            kuhn, _ = kuhn_matching(adjacency)
            self.assertEqual(len(hk), len(kuhn))


class TestConnectivity(unittest.TestCase):
    def test_scc_vs_brute_reachability(self):
        rng = random.Random(501)
        for _ in range(200):
            n = rng.randint(1, 10)
            g = random_graph(rng, n, rng.choice([0.15, 0.35, 0.6]),
                             directed=True)
            reach = {u: brute_reachable(g, u) for u in range(n)}
            expected = {
                frozenset(v for v in range(n)
                          if v in reach[u] and u in reach[v])
                for u in range(n)
            }
            for algo in (kosaraju, tarjan_scc):
                comps = algo(g)
                self.assertEqual({frozenset(c) for c in comps}, expected,
                                 algo.__name__)
                flat = [x for c in comps for x in c]
                self.assertEqual(sorted(flat), list(range(n)))

    def test_articulation_and_bridges_vs_brute_removal(self):
        rng = random.Random(502)
        for _ in range(250):
            n = rng.randint(1, 10)
            g = random_graph(rng, n, rng.choice([0.2, 0.4, 0.7]))
            # Occasionally add a parallel edge / self-loop: neither may
            # ever be reported as a bridge.
            if n >= 2 and rng.random() < 0.4:
                u, v = rng.sample(range(n), 2)
                g.add_edge(u, v)
                g.add_edge(u, v)
            if rng.random() < 0.2:
                x = rng.randrange(n)
                g.add_edge(x, x)
            base = brute_components(g)
            expected_points = {
                x for x in range(n)
                if brute_components(g, banned_vertex=x) > base
            }
            self.assertEqual(articulation_points(g), expected_points)
            expected_bridges = set()
            for i, (u, v, _w) in enumerate(g.edges):
                if u != v and brute_components(g, banned_edge=i) > base:
                    expected_bridges.add(frozenset((u, v)))
            got = {frozenset(e) for e in bridges(g)}
            self.assertEqual(got, expected_bridges)


class TestEulerian(unittest.TestCase):
    def test_random_closed_trails_are_eulerian(self):
        rng = random.Random(601)
        for directed in (False, True):
            for _ in range(100):
                n = rng.randint(2, 9)
                g = Graph(directed=directed)
                g.add_nodes(range(n))
                # Union of random closed walks => all degrees even /
                # balanced, and each walk is connected; join walks by
                # sharing vertex 0 so the whole graph is connected.
                for _walk in range(rng.randint(1, 4)):
                    length = rng.randint(1, 8)
                    walk = [0] + [rng.randrange(n) for _ in range(length - 1)] + [0]
                    for a, b in zip(walk, walk[1:]):
                        g.add_edge(a, b)
                self.assertEqual(eulerian_status(g), "circuit")
                trail = eulerian_trail(g)
                self.assertIsNotNone(trail)
                self.assertTrue(is_eulerian_trail(g, trail))
                self.assertEqual(trail[0], trail[-1])

    def test_open_trail_and_non_eulerian(self):
        # Path graph: exactly two odd vertices.
        g = Graph()
        for i in range(5):
            g.add_edge(i, i + 1)
        self.assertEqual(eulerian_status(g), "path")
        trail = eulerian_trail(g)
        self.assertTrue(is_eulerian_trail(g, trail))
        self.assertEqual({trail[0], trail[-1]}, {0, 5})
        # Star K1,4: four odd vertices => no trail.
        star = Graph()
        for i in range(1, 5):
            star.add_edge(0, i)
        self.assertEqual(eulerian_status(star), "none")
        self.assertIsNone(eulerian_trail(star))
        # Two disjoint triangles: even degrees but disconnected.
        two = Graph()
        for base in (0, 3):
            two.add_edge(base, base + 1)
            two.add_edge(base + 1, base + 2)
            two.add_edge(base + 2, base)
        self.assertEqual(eulerian_status(two), "none")
        self.assertIsNone(eulerian_trail(two))
        # Königsberg: 4 odd-degree land masses.
        k = Graph()
        for u, v in [(0, 1), (0, 1), (0, 2), (0, 2), (0, 3), (1, 3), (2, 3)]:
            k.add_edge(u, v)
        self.assertEqual(eulerian_status(k), "none")

    def test_directed_open_trail(self):
        g = Graph(directed=True)
        for u, v in [(0, 1), (1, 2), (2, 0), (0, 3)]:
            g.add_edge(u, v)
        self.assertEqual(eulerian_status(g), "path")
        trail = eulerian_trail(g)
        self.assertTrue(is_eulerian_trail(g, trail))
        self.assertEqual((trail[0], trail[-1]), (0, 3))


class TestUnionFind(unittest.TestCase):
    def test_vs_naive_set_model(self):
        rng = random.Random(701)
        n = 30
        uf = UnionFind(range(n))
        model = [{i} for i in range(n)]  # list of disjoint sets

        def model_find(x):
            return next(s for s in model if x in s)

        for _ in range(500):
            a, b = rng.randrange(n), rng.randrange(n)
            if rng.random() < 0.5:
                merged = uf.union(a, b)
                sa, sb = model_find(a), model_find(b)
                self.assertEqual(merged, sa is not sb)
                if sa is not sb:
                    sa |= sb
                    model.remove(sb)
            else:
                self.assertEqual(uf.connected(a, b),
                                 model_find(a) is model_find(b))
            self.assertEqual(uf.component_count, len(model))
        self.assertEqual(
            {frozenset(s) for s in uf.groups().values()},
            {frozenset(s) for s in model},
        )


class TestVisualizer(unittest.TestCase):
    def test_svg_and_html_render(self):
        from graphs.visualizer import render_html, render_svg

        svg, stats = render_svg(rows=12, cols=18, seed=1)
        self.assertIn("<svg", svg)
        self.assertIn("Dijkstra", svg)
        self.assertIn("A*", svg)
        self.assertEqual(stats["dijkstra_cost"], stats["astar_cost"])
        html, _stats = render_html(rows=12, cols=18, seed=1)
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("<svg", html)


if __name__ == "__main__":
    unittest.main()
