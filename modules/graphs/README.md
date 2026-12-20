# Graphs — Algorithms Encyclopedia, Module 2/8

Pure Python 3 standard library, implemented from scratch. Every algorithm
carries a docstring with its complexity and a proof sketch (invariant,
exchange/cut argument, or DP recurrence).

## Contents

| File | Algorithms | Time |
|---|---|---|
| `graph.py` | adjacency-list `Graph`, grid builder | — |
| `traversal.py` | BFS, DFS (iterative, timestamped forest), topological sort (Kahn + DFS finish times), connected components, bipartiteness | Θ(V+E) |
| `shortest.py` | Dijkstra (binary heap + naive O(V²) baseline), Bellman-Ford (negative-cycle witness), Floyd-Warshall (+ path reconstruction), A\* (Manhattan/Euclidean/zero) | O((V+E) log V), Θ(VE), Θ(V³) |
| `mst.py` | Prim (heap + naive), Kruskal — spanning *forest* on disconnected input | O(E log V), O(E log E) |
| `flow.py` | Edmonds-Karp, Dinic, naive Ford-Fulkerson, min-cut extraction, Hopcroft-Karp + Kuhn bipartite matching | O(VE²), O(V²E), O(E√V) |
| `connectivity.py` | SCC by Kosaraju and Tarjan, articulation points, bridges, bridge-less components (parallel-edge safe via edge ids) | Θ(V+E) |
| `eulerian.py` | Hierholzer trails, directed + undirected, status check + independent trail verifier | Θ(V+E) |
| `union_find.py` | disjoint-set union, path compression + union by size | O(α(n)) amortised |
| `visualizer.py` | Dijkstra vs A\* exploration on a grid → standalone SVG/HTML | — |
| `bench.py` | large-graph benchmarks vs naive baselines → `results.json` | — |
| `tests/test_graphs.py` | property tests vs brute-force oracles on seeded random graphs | — |

## Design notes

- Nodes are any hashable; weights are numbers. `Graph(directed=True)` for arcs.
- Each logical edge is stored once in `graph.edges`; undirected adjacency
  holds both directions. Parallel edges and self-loops are preserved —
  bridges/articulation/Eulerian code distinguishes edges by id, so a doubled
  edge is correctly never a bridge.
- Dijkstra/A\* raise `ValueError` on negative weights instead of silently
  returning wrong distances. Bellman-Ford returns one concrete negative
  cycle (first == last) when one is reachable.
- Max-flow functions mutate the `FlowNetwork` (residual capacities encode
  the final flow); `flow_on_edges()` and `min_cut(source)` read it back.
  Build a fresh network per algorithm run.
- A\* requires an admissible heuristic for optimality and a consistent one
  for the no-reopening guarantee; both are documented at the function.

## Run

From the parent directory (`modules/`):

```bash
python -m unittest discover -s graphs/tests -v   # property tests
python -m graphs.bench                           # writes graphs/results.json
python -m graphs.visualizer                      # writes visualizer.html/.svg
```

Or inside this directory: `python bench.py`, `python visualizer.py`.

## Tests

25 unittest cases. Oracles share no code with the implementations:
all-simple-paths enumeration (shortest paths), edge-subset enumeration
(MST), source-side subset enumeration (min cut), DP over subsets
(matching), reachability equivalence (SCC), remove-and-recount
(articulation points/bridges), permutation enumeration (topological
sort / bipartiteness), and a naive set model (union-find). Instances are
seeded random graphs, so failures reproduce exactly.

## Benchmarks

Headline: Dijkstra/A\* on 10,000 nodes / 50,000 edges (A\* on a geometric
instance where Euclidean distance is a consistent heuristic); traversal,
SCC, articulation/bridges, Prim/Kruskal at the same size; flow on a
smaller layered network; naive baselines (O(V²) Dijkstra/Prim, DFS
Ford-Fulkerson, Kuhn) on reduced instances with the optimised algorithm
timed on the same instance for an apples-to-apples ratio. Every timed
result is cross-checked for equality before being recorded. See
`results.json` for the numbers from the last run.
