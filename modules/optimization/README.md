# Module 8/8 — Optimization

Pure Python standard library, from scratch (no numpy/scipy). Every
stochastic routine accepts `seed=` / `rng=` — same seed, same result,
and the global RNG is never touched.

## Files

| File | What |
|---|---|
| `optimization.py` | All solvers + test functions + result dataclasses |
| `test_optimization.py` | 45 property tests (known optima, brute-force oracles, exhaustive tic-tac-toe) |
| `bench.py` | Measured benchmarks vs naive/random baselines → `results.json` |
| `visualizer.py` | Generates `convergence.svg`, `tsp_evolution.svg`, `visualizer.html` |
| `results.json` | Measured output of the last `bench.py` run |

Run:

```bash
python3 -m unittest test_optimization -v
python3 bench.py
python3 visualizer.py   # then open visualizer.html
```

## Contents & complexity

`n` = dimension/cities/items, `T` = iterations, `P` = population/particles,
`b` = branching factor, `d` = search depth.

### Continuous
| Method | Complexity | Notes |
|---|---|---|
| Gradient descent (vanilla/momentum/Nesterov/RMSProp/Adam) | O(T·n) | Adam: bias-corrected 1st/2nd moments, per-coordinate lr |
| Newton's method | O(T·(n³ + Hessian)) | Damped (Levenberg) + Armijo line search; quadratic convergence, 1 step on a quadratic |
| Nelder–Mead | O(T·n) typical | Derivative-free simplex; local — Ackley ripples trap it from far starts |
| Hill climbing | O(T·n) | Adaptive step; baseline metaheuristics improve on |
| Particle swarm | O(T·P·n) | Global search; solves 2-D Rastrigin to f≈0 |

Test functions with known optima (all f\* = 0): sphere, Rosenbrock
(at (1,…,1)), Rastrigin, Ackley, plus an ill-conditioned quadratic factory.

### Combinatorial metaheuristics (TSP unless noted)
| Method | Complexity | Notes |
|---|---|---|
| Simulated annealing | O(T), O(1) 2-opt delta | Geometric cooling, Metropolis acceptance |
| Genetic algorithm | O(G·P·n) | OX crossover + tournament + elitism; binary variant for knapsack with repair |
| Ant colony | O(T·ants·n²) | τ^α·η^β construction, evaporation, elitist deposit |
| Tabu search | O(T·n²) | Best 2-opt neighbour even if worse; tenure + aspiration |
| Hill climbing (2-opt) | O(passes·n²) | Steepest/first-improvement local optimum |

GA/ACO/SA champions get a final documented 2-opt polish.

### Exact methods
| Method | Complexity | Notes |
|---|---|---|
| Simplex (LP) | exponential worst, fast in practice | Two-phase, `<=`/`>=`/`=` senses, x ≥ 0, Bland anti-cycling; detects infeasible/unbounded |
| Branch & bound knapsack | O(2ⁿ) worst | Fractional-knapsack (LP) upper bound |
| Branch & bound TSP | O(n!) worst | Min-outgoing-edge lower bound; incumbent from NN + 2-opt |
| Meet-in-the-middle subset sum | O(2^(n/2)·n) | Horowitz–Sahni; n=34 exact in the bench |
| N-queens backtracking | ~O(n!) pruned | Bitmask columns/diagonals; counts 8→92, 10→724, 12→14200 |
| Sudoku backtracking | exponential worst, ms in practice | MRV (fewest-candidates-first) cell choice |

### Game search
| Method | Complexity | Notes |
|---|---|---|
| Minimax + alpha-beta, tic-tac-toe | O(b^(d/2)) pruned | Perfect play, memoised transposition table; **never loses** (exhaustively tested as X and O) |
| Connect-Four-lite | depth-limited alpha-beta | Full 6×7 board, centre-first ordering, window heuristic; takes wins, blocks threats |

## Verification strategy

Property tests use oracles independent of the implementations:
known global optima (Rosenbrock/sphere/Rastrigin f\* = 0), brute-force
enumeration for small TSP/knapsack/subset-sum, published N-queens
counts, a known Sudoku, textbook LP optima, primal-feasibility checks
on random LPs, and exhaustive opponent lines in tic-tac-toe.
Metaheuristics are asserted to hit the brute-force TSP optimum on the
seeded 10-city instance and to beat random/nearest-neighbour baselines
on a 30-city instance. `bench.py` measures everything against
random-search / greedy / plain-minimax baselines and writes the raw
numbers to `results.json` — nothing there is hard-coded.
