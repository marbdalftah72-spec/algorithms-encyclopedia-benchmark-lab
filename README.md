# Algorithms Encyclopedia + Benchmark Lab

![Python](https://img.shields.io/badge/Python-3.x-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen)
![Tests](https://img.shields.io/badge/tests-323%20passing-brightgreen)
![Modules](https://img.shields.io/badge/modules-8-orange)
![Status](https://img.shields.io/badge/status-active-brightgreen)

A from-scratch encyclopedia of classic algorithms and data structures in
**pure Python (standard library only)** — **21,613 lines**, **8 modules**,
**323 tests** (245 module property tests + 78 cross-module integration tests,
plus 71 string-module doctests).

Every algorithm ships with:

- **Complexity proof notes** in its docstring (recurrence, invariant, or
  exchange/cut argument — not just a Big-O label).
- **Property tests** against independent brute-force / naive oracles on
  seeded random inputs, with witness validation where applicable.
- **A benchmark harness** (`bench.py`) vs naive baselines, with measured
  timings recorded in each module's `results.json`.
- **SVG/HTML visualizers** (`visualizer.py` → `visualizer.html` + SVGs).

Built by **Ammar Studio** — AI engineering student, Egypt.
[LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/) ·
[GitHub](https://github.com/marbdalftah72-spec)

---

## Features

| Module | Highlights |
|---|---|
| **1. Sorting & Searching** | Bubble, insertion, selection, merge (top-down + bottom-up), quick (recursive + iterative, median-of-three, Hoare), heap, counting, radix (LSD base-256), bucket, shell (Ciura gaps), timsort-like run merge; linear, binary, bounds, exponential, interpolation, ternary, jump, Fibonacci search |
| **2. Graphs** | BFS/DFS, topological sort, Dijkstra, Bellman–Ford (negative-cycle witness), Floyd–Warshall, A\*, Prim/Kruskal, Edmonds–Karp / Dinic max-flow, Hopcroft–Karp matching, SCC (Kosaraju + Tarjan), articulation points, bridges, Eulerian trails (Hierholzer) |
| **3. Dynamic Programming** | 0/1, unbounded & bounded knapsack, LCS, LIS in O(n log n), edit distance with alignment, coin change, rod cutting, matrix chain, subset sum, partition, Held–Karp TSP — every function returns the optimal value **and a reconstructed witness** |
| **4. Strings** | KMP (+ automaton), Z-algorithm, Rabin–Karp (verified hits), Boyer–Moore–Horspool, Aho–Corasick, suffix array + Kasai LCP, suffix automaton, trie, Manacher, double polynomial hashing, Booth, Huffman coding |
| **5. Data Structures** | Lazy segment tree, Fenwick, sparse table, DSU, binary/indexed heap, treap, AVL, red-black, B-tree, trie, hash tables (chaining + open addressing), ring deque, skip list, LRU cache, Bloom filter, interval tree |
| **6. Computational Geometry** | Orientation predicates, segment intersection (incl. collinear overlap), convex hull (Andrew / Graham / Jarvis), closest pair (divide & conquer), point-in-polygon, polygon measures, rotating calipers, Delaunay/Voronoi visualizer |
| **7. Number Theory** | Sieves (Eratosthenes, linear, segmented), deterministic Miller–Rabin < 2⁶⁴, extended Euclid, CRT, modular arithmetic, FFT, and educational RSA / Diffie–Hellman / Shamir (see warning in module README — **not production cryptography**) |
| **8. Optimization** | Gradient descent (momentum / Nesterov / RMSProp / Adam), Newton's method, Nelder–Mead, hill climbing, particle swarm, simulated annealing, genetic algorithms, minimax with alpha–beta — all seedable, global RNG never touched |

## Architecture

Each of the 8 modules is **self-contained** and follows the same contract:

```
modules/<name>/
├── <library>.py      # implementations + complexity proof notes in docstrings
├── test_*.py         # property tests vs brute-force oracles (seeded)
│                     # (or tests/test_*.py in 4 modules)
├── bench.py          # benchmarks vs naive baselines → results.json
├── results.json      # latest measured timings (same-input speedups)
├── visualizer.py     # generates visualizer.html + standalone SVGs
├── visualizer.html   # generated trace page (open in any browser)
└── README.md         # contents, complexity tables, methodology, caveats
```

Design principles:

- **Stdlib only, from scratch** — no numpy/scipy, no third-party packages.
- **Oracles, not snapshots** — tests compare against independent naive
  implementations (`sorted()`, `bisect`, brute force), so a bug in the fast
  path cannot hide behind a recorded expected value.
- **Honest benchmarks** — naive baselines run on the *same input*; module
  READMEs document methodology and caveats (e.g. shared-CPU timing inflation
  during recorded runs; ratios are same-input and meaningful).
- **Fail loudly** — e.g. Dijkstra/A\* raise `ValueError` on negative weights
  instead of silently returning wrong distances; Bellman–Ford returns one
  concrete negative cycle as a witness.

## Quickstart

No installation needed — clone and run. Python 3.x, zero dependencies.

```bash
git clone https://github.com/marbdalftah72-spec/algorithms-encyclopedia-benchmark-lab.git
cd algorithms-encyclopedia-benchmark-lab
python3 -m unittest test_integration   # 78 cross-module tests
```

Real examples (verified against this codebase):

```python
import sys
sys.path.insert(0, "modules/sorting_searching")
sys.path.insert(0, "modules/dp")
sys.path.insert(0, "modules/strings")

import sorting, dp, kmp

sorting.merge_sort([5, 2, 9, 1, 7])
# [1, 2, 5, 7, 9]

dp.knapsack_01([1, 2, 3], [6, 10, 12], 5)
# (22, [1, 2])   -> optimal value 22, witness = item indices [1, 2]

dp.edit_distance("kitten", "sitting")[0]
# 3

kmp.kmp_search("aaaa", "aa")
# [0, 1, 2]      -> overlapping occurrences are always reported
```

Explore a module end-to-end (example: graphs):

```bash
cd modules/graphs
python3 -m unittest discover -s tests -v   # property tests vs oracles
python3 bench.py                            # benchmarks -> results.json
python3 visualizer.py                       # Dijkstra vs A* -> visualizer.html
```

## Project structure

```
algorithms-encyclopedia-benchmark-lab/
├── README.md
├── LICENSE                  # MIT
├── test_integration.py      # 78 cross-module integration tests
└── modules/
    ├── sorting_searching/   # Module 1/8
    ├── graphs/              # Module 2/8
    ├── dp/                  # Module 3/8
    ├── strings/             # Module 4/8
    ├── data_structures/     # Module 5/8
    ├── geometry/            # Module 6/8
    ├── number_theory/       # Module 7/8
    └── optimization/        # Module 8/8
```

See each module's `README.md` for its full contents, complexity tables,
benchmark methodology, and honest caveats.

## Tests

```bash
# Cross-module integration suite (78 tests)
python3 -m unittest test_integration

# Per-module property tests
cd modules/sorting_searching && python3 -m unittest discover -s tests -v
cd modules/graphs            && python3 -m unittest discover -s tests -v
cd modules/strings           && python3 -m unittest discover -s tests -v
cd modules/data_structures   && python3 -m unittest discover -s tests -v
cd modules/dp                && python3 test_dp.py   # 18 property-test groups
cd modules/geometry          && python3 -m unittest discover -p "test_*.py" -v
cd modules/number_theory     && python3 -m unittest discover -p "test_*.py" -v
cd modules/optimization      && python3 -m unittest discover -p "test_*.py" -v
```

Total: **323 tests** (245 module property tests + 78 integration), plus 71
string-module doctests. All tests use fixed seeds — same run, same result.

## Benchmarks

Every module's `bench.py` times the optimized implementation against a naive
baseline on identical inputs and writes `results.json`. Regenerate any time:

```bash
cd modules/sorting_searching
python3 bench.py           # full benchmark (n=200,000) -> results.json
python3 bench.py --quick   # n=20,000 smoke run
```

Timings are machine-dependent; same-input speedup ratios are the meaningful
figure. Methodology and caveats are documented per module.

## License

[MIT](LICENSE) © 2026 Ammar Studio


---

## 🖼️ Project Snapshot

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1e3c72,100:2a5298&height=160&section=header&text=Algorithms%20Encyclopedia&fontSize=36&fontColor=ffffff&animation=fadeIn" alt="Algorithms Encyclopedia cover" width="100%" />

<a href="https://github.com/marbdalftah72-spec/algorithms-encyclopedia-benchmark-lab"><img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=algorithms-encyclopedia-benchmark-lab&theme=tokyonight&hide_border=true" alt="Algorithms Encyclopedia card" /></a>

**[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/)**

</div>
