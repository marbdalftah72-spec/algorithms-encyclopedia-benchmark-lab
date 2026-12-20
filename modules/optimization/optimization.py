"""
Module 8/8 -- ALGORITHMS ENCYCLOPEDIA: Optimization
=====================================================
Pure Python standard library, implemented from scratch (no numpy/scipy).

Contents
--------
Continuous optimisation
    * Test functions: sphere, Rosenbrock, Rastrigin, Ackley (+ analytic grads)
    * Gradient descent: vanilla, momentum, Nesterov, RMSProp, Adam
    * Newton's method (analytic or finite-difference Hessian, damped)
    * Nelder-Mead simplex search (derivative free)
    * Hill climbing (continuous, adaptive step)
    * Particle swarm optimisation (PSO)

Combinatorial / metaheuristics
    * Simulated annealing (TSP + generic)
    * Genetic algorithm (TSP order crossover, binary knapsack)
    * Ant colony optimisation (TSP)
    * Tabu search (TSP, 2-opt neighbourhood)
    * Hill climbing for TSP (steepest 2-opt)

Exact methods
    * Linear programming: two-phase simplex (<=, >=, = constraints, x >= 0)
    * Branch and bound: 0/1 knapsack (fractional bound), TSP (min-edge bound)
    * Meet-in-the-middle subset sum (Horowitz-Sahni)
    * Backtracking: N-queens (bitmask), Sudoku (MRV heuristic)

Game search
    * Minimax with alpha-beta pruning: tic-tac-toe (perfect play),
      Connect-Four-lite (6x7 board, depth-limited heuristic search)

Reproducibility
---------------
Every stochastic routine accepts ``seed=`` (int) or ``rng=``
(``random.Random``).  Same seed + same inputs => identical result, always.
No global RNG state is touched.

Complexity summary (n = dimension / cities / items, T = iterations)
--------------------------------------------------------------------
Gradient descent variants   O(T*n) time, O(n) memory
Newton                      O(T*(n^3 + cost(H)))  (Gaussian elimination)
Nelder-Mead                 O(T*n) typical, O(n^2) memory for the simplex
PSO                         O(T*P*n), P particles
Simulated annealing (TSP)   O(T) with O(1) 2-opt delta evaluation
Genetic algorithm (TSP)     O(G*P*n), G generations, P population
Ant colony (TSP)            O(T*A*n^2), A ants
Tabu search (TSP)           O(T*n^2) full 2-opt neighbourhood scan
Hill climbing (TSP)         O(passes*n^2)
Simplex                     exponential worst case, polynomial in practice
Branch & bound knapsack     O(2^n) worst, usually far less with good bound
Branch & bound TSP          O(n!) worst, min-edge bound prunes heavily
Meet-in-the-middle          O(2^(n/2) * n) time and memory
N-queens backtracking       O(n!) worst, bitmask prunes to ~n=15 feasible
Sudoku backtracking + MRV   exponential worst, milliseconds in practice
Minimax alpha-beta          O(b^(d/2)) with perfect ordering vs O(b^d) plain

All results are returned as plain dataclasses / tuples so callers (tests,
bench, visualizer) can inspect histories for convergence curves.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from itertools import permutations
from typing import Callable, List, Optional, Sequence, Tuple

Vector = List[float]
Point = Tuple[float, float]

# --------------------------------------------------------------------------
# Small vector helpers (stdlib only)
# --------------------------------------------------------------------------

def _add(a: Sequence[float], b: Sequence[float]) -> Vector:
    return [x + y for x, y in zip(a, b)]


def _sub(a: Sequence[float], b: Sequence[float]) -> Vector:
    return [x - y for x, y in zip(a, b)]


def _scale(a: Sequence[float], s: float) -> Vector:
    return [x * s for x in a]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(_dot(a, a))


def _rng(seed: Optional[int] = None, rng: Optional[random.Random] = None) -> random.Random:
    """Return a private RNG; never touch the global random state."""
    if rng is not None:
        return rng
    return random.Random(seed)


@dataclass
class OptResult:
    """Result of a continuous optimisation run."""

    x: Vector
    fun: float
    iterations: int
    history: List[float] = field(default_factory=list)   # f(x) per iteration
    points: List[Vector] = field(default_factory=list)   # x per iteration
    converged: bool = False
    method: str = ""


@dataclass
class TourResult:
    """Result of a TSP run."""

    tour: List[int]
    length: float
    iterations: int = 0
    history: List[float] = field(default_factory=list)        # best length / step
    snapshots: List[List[int]] = field(default_factory=list)  # tours over time
    method: str = ""


# --------------------------------------------------------------------------
# Test functions (known global optima -> property-test oracles)
# --------------------------------------------------------------------------

def sphere(x: Sequence[float]) -> float:
    """f(x)=sum x_i^2.  Global min 0 at origin.  Convex, smooth."""
    return sum(v * v for v in x)


def sphere_grad(x: Sequence[float]) -> Vector:
    return [2.0 * v for v in x]


def rosenbrock(x: Sequence[float]) -> float:
    """Rosenbrock banana.  Global min 0 at (1,1,...,1).

    Narrow curved valley: plain GD crawls, Newton / Nelder-Mead / Adam cope.
    """
    return sum(100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1.0 - x[i]) ** 2
               for i in range(len(x) - 1))


def rosenbrock_grad(x: Sequence[float]) -> Vector:
    n = len(x)
    g = [0.0] * n
    for i in range(n - 1):
        g[i] += -400.0 * x[i] * (x[i + 1] - x[i] ** 2) - 2.0 * (1.0 - x[i])
        g[i + 1] += 200.0 * (x[i + 1] - x[i] ** 2)
    return g


def rastrigin(x: Sequence[float]) -> float:
    """Highly multimodal.  Global min 0 at origin, ~10^n local minima."""
    n = len(x)
    return 10.0 * n + sum(v * v - 10.0 * math.cos(2.0 * math.pi * v) for v in x)


def rastrigin_grad(x: Sequence[float]) -> Vector:
    return [2.0 * v + 20.0 * math.pi * math.sin(2.0 * math.pi * v) for v in x]


def ackley(x: Sequence[float]) -> float:
    """Ackley function.  Global min 0 at origin; almost flat outer region."""
    n = len(x)
    s1 = sum(v * v for v in x) / n
    s2 = sum(math.cos(2.0 * math.pi * v) for v in x) / n
    return -20.0 * math.exp(-0.2 * math.sqrt(s1)) - math.exp(s2) + 20.0 + math.e


def quadratic_factory(center: Sequence[float], weights: Optional[Sequence[float]] = None):
    """Ill-conditioned quadratic bowl with known optimum at ``center``."""
    w = list(weights) if weights is not None else [1.0] * len(center)

    def f(x: Sequence[float]) -> float:
        return sum(wi * (xi - ci) ** 2 for xi, ci, wi in zip(x, center, w))

    def g(x: Sequence[float]) -> Vector:
        return [2.0 * wi * (xi - ci) for xi, ci, wi in zip(x, center, w)]

    return f, g


TEST_FUNCTIONS = {
    "sphere": (sphere, sphere_grad, [0.0, 0.0], 0.0),
    "rosenbrock": (rosenbrock, rosenbrock_grad, [1.0, 1.0], 0.0),
    "rastrigin": (rastrigin, rastrigin_grad, [0.0, 0.0], 0.0),
    "ackley": (ackley, None, [0.0, 0.0], 0.0),
}


def numeric_grad(f: Callable[[Sequence[float]], float],
                 x: Sequence[float], eps: float = 1e-6) -> Vector:
    """Central-difference gradient.  O(n) function evals, error O(eps^2)."""
    g = []
    for i in range(len(x)):
        xp, xm = list(x), list(x)
        xp[i] += eps
        xm[i] -= eps
        g.append((f(xp) - f(xm)) / (2.0 * eps))
    return g


def numeric_hessian(f: Callable[[Sequence[float]], float],
                    x: Sequence[float], eps: float = 1e-5) -> List[Vector]:
    """Central-difference Hessian via gradient differences.  O(n^2) evals."""
    n = len(x)
    cols = []
    for j in range(n):
        xp, xm = list(x), list(x)
        xp[j] += eps
        xm[j] -= eps
        gp, gm = numeric_grad(f, xp, eps), numeric_grad(f, xm, eps)
        cols.append([(gp[i] - gm[i]) / (2.0 * eps) for i in range(n)])
    # symmetrise to kill finite-difference noise
    return [[0.5 * (cols[j][i] + cols[i][j]) for j in range(n)] for i in range(n)]


def solve_linear(A: List[Vector], b: Vector) -> Vector:
    """Solve Ax=b by Gaussian elimination with partial pivoting.  O(n^3)."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            raise ValueError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, n):
            factor = M[r][col] / M[col][col]
            for c in range(col, n + 1):
                M[r][c] -= factor * M[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


# --------------------------------------------------------------------------
# Gradient descent family
# --------------------------------------------------------------------------

def gradient_descent(f, grad, x0, lr=0.1, max_iter=1000, tol=1e-10,
                     method="vanilla", momentum=0.9, beta1=0.9, beta2=0.999,
                     eps=1e-8, record_points=False) -> OptResult:
    """Gradient descent variants.  O(T*n) time, O(n) state (+ history).

    method: 'vanilla' | 'momentum' (heavy ball) | 'nesterov' |
            'rmsprop' | 'adam'
    Adam (Kingma & Ba 2014): per-coordinate adaptive lr from bias-corrected
    first/second moment estimates; robust default for ill-scaled problems.
    Momentum damps oscillation across narrow valleys (Rosenbrock).
    """
    if method not in ("vanilla", "momentum", "nesterov", "rmsprop", "adam"):
        raise ValueError(f"unknown method {method!r}")
    x = [float(v) for v in x0]
    n = len(x)
    velocity = [0.0] * n          # momentum / nesterov
    m = [0.0] * n                 # Adam first moment
    v = [0.0] * n                 # Adam/RMSProp second moment
    history: List[float] = []
    points: List[Vector] = []
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        if method == "nesterov":
            lookahead = _add(x, _scale(velocity, momentum))
            g = grad(lookahead)
            velocity = _sub(_scale(velocity, momentum), _scale(g, lr))
            x = _add(x, velocity)
        else:
            g = grad(x)
            if _norm(g) < tol:
                converged = True
                history.append(f(x))
                break
            if method == "vanilla":
                x = _sub(x, _scale(g, lr))
            elif method == "momentum":
                velocity = _sub(_scale(velocity, momentum), _scale(g, lr))
                x = _add(x, velocity)
            elif method == "rmsprop":
                v = [beta2 * vi + (1 - beta2) * gi * gi for vi, gi in zip(v, g)]
                x = [xi - lr * gi / (math.sqrt(vi) + eps)
                     for xi, gi, vi in zip(x, g, v)]
            elif method == "adam":
                m = [beta1 * mi + (1 - beta1) * gi for mi, gi in zip(m, g)]
                v = [beta2 * vi + (1 - beta2) * gi * gi for vi, gi in zip(v, g)]
                m_hat = [mi / (1 - beta1 ** it) for mi in m]
                v_hat = [vi / (1 - beta2 ** it) for vi in v]
                x = [xi - lr * mh / (math.sqrt(vh) + eps)
                     for xi, mh, vh in zip(x, m_hat, v_hat)]
        history.append(f(x))
        if record_points:
            points.append(list(x))
        if len(history) > 1 and abs(history[-2] - history[-1]) < tol * 1e-2 \
                and _norm(grad(x)) < 1e-6:
            converged = True
            break
    return OptResult(x=x, fun=f(x), iterations=it, history=history,
                     points=points, converged=converged, method=method)


def adam(f, grad, x0, lr=0.1, max_iter=2000, **kw) -> OptResult:
    return gradient_descent(f, grad, x0, lr=lr, max_iter=max_iter,
                            method="adam", **kw)


def momentum_gd(f, grad, x0, lr=0.01, momentum=0.9, max_iter=2000, **kw) -> OptResult:
    return gradient_descent(f, grad, x0, lr=lr, max_iter=max_iter,
                            method="momentum", momentum=momentum, **kw)


# --------------------------------------------------------------------------
# Newton's method
# --------------------------------------------------------------------------

def newton(f, grad, x0, hess=None, max_iter=100, tol=1e-12,
           record_points=False) -> OptResult:
    """Damped Newton: solve H d = -g, backtracking line search (Armijo).

    Quadratic convergence near a smooth optimum; one step on a pure
    quadratic.  O(T*(n^3 + Hessian cost)).  Levenberg damping (H + lam*I)
    is added automatically when H is not positive definite enough for the
    step to be a descent direction.
    """
    x = [float(v) for v in x0]
    history, points = [], []
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        g = grad(x)
        fx = f(x)
        history.append(fx)
        if record_points:
            points.append(list(x))
        if _norm(g) < tol:
            converged = True
            break
        H = hess(x) if hess is not None else numeric_hessian(f, x)
        step = None
        lam = 0.0
        for _ in range(30):
            Hd = [[H[i][j] + (lam if i == j else 0.0) for j in range(len(x))]
                  for i in range(len(x))]
            try:
                cand = solve_linear(Hd, _scale(g, -1.0))
            except ValueError:
                lam = max(lam * 10, 1e-8)
                continue
            if _dot(cand, g) < 0:          # descent direction
                step = cand
                break
            lam = max(lam * 10, 1e-8)
        if step is None:
            step = _scale(g, -0.01)        # fall back to steepest descent
        # Armijo backtracking
        alpha, slope = 1.0, _dot(g, step)
        while alpha > 1e-12 and f(_add(x, _scale(step, alpha))) > fx + 1e-4 * alpha * slope:
            alpha *= 0.5
        x = _add(x, _scale(step, alpha))
    else:
        history.append(f(x))
    return OptResult(x=x, fun=f(x), iterations=it, history=history,
                     points=points, converged=converged, method="newton")


# --------------------------------------------------------------------------
# Nelder-Mead
# --------------------------------------------------------------------------

def nelder_mead(f, x0, step=0.5, max_iter=5000, tol=1e-12,
                record_points=False) -> OptResult:
    """Nelder-Mead simplex search (1965).  Derivative-free.

    Maintains n+1 vertices; reflect / expand / contract / shrink moves.
    No convergence guarantee in general, excellent in low dimensions.
    O(T*n) typical.
    """
    n = len(x0)
    simplex = [[float(v) for v in x0]]
    for i in range(n):
        p = list(simplex[0])
        p[i] += step if p[i] == 0 else 0.25 * abs(p[i]) + step * 0.1
        simplex.append(p)
    vals = [f(p) for p in simplex]
    history, points = [], []
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    it = 0
    for it in range(1, max_iter + 1):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        history.append(vals[0])
        if record_points:
            points.append(list(simplex[0]))
        spread = max(_norm(_sub(simplex[i], simplex[0])) for i in range(1, n + 1))
        if spread < tol and abs(vals[-1] - vals[0]) < tol:
            break
        centroid = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        xr = _add(centroid, _scale(_sub(centroid, simplex[-1]), alpha))
        fr = f(xr)
        if fr < vals[0]:                                   # expansion
            xe = _add(centroid, _scale(_sub(xr, centroid), gamma))
            fe = f(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:                                # accept reflection
            simplex[-1], vals[-1] = xr, fr
        else:                                              # contraction
            if fr < vals[-1]:
                xc = _add(centroid, _scale(_sub(xr, centroid), rho))
            else:
                xc = _add(centroid, _scale(_sub(simplex[-1], centroid), rho))
            fc = f(xc)
            if fc < min(fr, vals[-1]):
                simplex[-1], vals[-1] = xc, fc
            else:                                          # shrink
                for i in range(1, n + 1):
                    simplex[i] = _add(simplex[0],
                                      _scale(_sub(simplex[i], simplex[0]), sigma))
                    vals[i] = f(simplex[i])
    best = min(range(n + 1), key=lambda i: vals[i])
    return OptResult(x=simplex[best], fun=vals[best], iterations=it,
                     history=history, points=points,
                     converged=it < max_iter, method="nelder-mead")


# --------------------------------------------------------------------------
# Hill climbing (continuous)
# --------------------------------------------------------------------------

def hill_climbing(f, x0, step=1.0, max_iter=10000, tol=1e-10,
                  seed=None, rng=None, record_points=False) -> OptResult:
    """Stochastic hill climbing with adaptive step (1/5th-rule flavour).

    Propose x + N(0, step); accept iff better.  Step grows on success,
    shrinks on failure.  Simple, derivative-free, easily trapped by
    local minima -- the baseline metaheuristics improve on.  O(T*n).
    """
    r = _rng(seed, rng)
    x = [float(v) for v in x0]
    fx = f(x)
    history, points = [fx], [list(x)] if record_points else []
    it = 0
    for it in range(1, max_iter + 1):
        cand = [xi + r.gauss(0.0, step) for xi in x]
        fc = f(cand)
        if fc < fx:
            x, fx = cand, fc
            step *= 1.05
        else:
            step *= 0.995
        history.append(fx)
        if record_points:
            points.append(list(x))
        if step < tol:
            break
    return OptResult(x=x, fun=fx, iterations=it, history=history,
                     points=points, converged=step < tol, method="hill-climbing")


# --------------------------------------------------------------------------
# Particle swarm optimisation
# --------------------------------------------------------------------------

def particle_swarm(f, bounds, n_particles=40, max_iter=500, seed=None,
                   rng=None, w=0.7, c1=1.5, c2=1.5,
                   record_points=False) -> OptResult:
    """PSO (Kennedy & Eberhart 1995).  O(T*P*n).

    Each particle is pulled toward its personal best and the swarm best:
        v <- w v + c1 r1 (pbest - x) + c2 r2 (gbest - x)
    Good global search on multimodal functions (Rastrigin, Ackley).
    """
    r = _rng(seed, rng)
    n = len(bounds)
    lo = [b[0] for b in bounds]
    hi = [b[1] for b in bounds]
    span = [hi[i] - lo[i] for i in range(n)]
    pos = [[r.uniform(lo[i], hi[i]) for i in range(n)] for _ in range(n_particles)]
    vel = [[r.uniform(-0.1, 0.1) * span[i] for i in range(n)]
           for _ in range(n_particles)]
    pbest = [list(p) for p in pos]
    pbest_val = [f(p) for p in pos]
    g = min(range(n_particles), key=lambda i: pbest_val[i])
    gbest, gbest_val = list(pbest[g]), pbest_val[g]
    history, points = [], []
    for _ in range(max_iter):
        history.append(gbest_val)
        if record_points:
            points.append(list(gbest))
        for p in range(n_particles):
            for i in range(n):
                vel[p][i] = (w * vel[p][i]
                             + c1 * r.random() * (pbest[p][i] - pos[p][i])
                             + c2 * r.random() * (gbest[i] - pos[p][i]))
                vmax = 0.2 * span[i]
                vel[p][i] = max(-vmax, min(vmax, vel[p][i]))
                pos[p][i] = max(lo[i], min(hi[i], pos[p][i] + vel[p][i]))
            val = f(pos[p])
            if val < pbest_val[p]:
                pbest[p], pbest_val[p] = list(pos[p]), val
                if val < gbest_val:
                    gbest, gbest_val = list(pos[p]), val
    history.append(gbest_val)
    return OptResult(x=gbest, fun=gbest_val, iterations=max_iter,
                     history=history, points=points, method="pso")


# --------------------------------------------------------------------------
# TSP utilities
# --------------------------------------------------------------------------

def distance_matrix(points: Sequence[Point]) -> List[List[float]]:
    """Euclidean distance matrix.  O(n^2)."""
    return [[math.hypot(a[0] - b[0], a[1] - b[1]) for b in points]
            for a in points]


def random_points(n: int, seed=None, rng=None, size: float = 100.0) -> List[Point]:
    r = _rng(seed, rng)
    return [(r.uniform(0, size), r.uniform(0, size)) for _ in range(n)]


def tour_length(tour: Sequence[int], dist: List[List[float]]) -> float:
    """Closed-tour length.  O(n)."""
    return sum(dist[tour[i]][tour[(i + 1) % len(tour)]] for i in range(len(tour)))


def brute_force_tsp(dist: List[List[float]]) -> TourResult:
    """Exact TSP by permutation DFS with incremental cost.  O(n!) --
    oracle for small n in tests.  Symmetry break: fix tour direction
    (second city < last city), halving the search."""
    n = len(dist)
    best, best_len = None, math.inf
    path = [0]
    used = [False] * n
    used[0] = True

    def dfs(cost):
        nonlocal best, best_len
        if len(path) == n:
            if path[1] < path[-1]:
                total = cost + dist[path[-1]][0]
                if total < best_len:
                    best, best_len = list(path), total
            return
        if cost >= best_len:            # costs only grow: safe prune
            return
        last = path[-1]
        for nxt in range(1, n):
            if not used[nxt]:
                used[nxt] = True
                path.append(nxt)
                dfs(cost + dist[last][nxt])
                path.pop()
                used[nxt] = False

    dfs(0.0)
    return TourResult(tour=best, length=best_len, method="brute-force")


def nearest_neighbour_tsp(dist, start=0) -> TourResult:
    """Greedy nearest-neighbour tour.  O(n^2).  Classic naive baseline."""
    n = len(dist)
    tour, seen = [start], {start}
    while len(tour) < n:
        nxt = min((j for j in range(n) if j not in seen),
                  key=lambda j: dist[tour[-1]][j])
        tour.append(nxt)
        seen.add(nxt)
    return TourResult(tour=tour, length=tour_length(tour, dist),
                      method="nearest-neighbour")


def random_tour(dist, seed=None, rng=None) -> TourResult:
    """Uniform random tour -- the weakest baseline in bench.py."""
    r = _rng(seed, rng)
    tour = list(range(len(dist)))
    r.shuffle(tour)
    return TourResult(tour=tour, length=tour_length(tour, dist), method="random")


def _two_opt_delta(tour, dist, i, j) -> float:
    """Length change from reversing tour[i..j] (2-opt move).  O(1)."""
    n = len(tour)
    a, b = tour[i - 1], tour[i]
    c, d = tour[j], tour[(j + 1) % n]
    return dist[a][c] + dist[b][d] - dist[a][b] - dist[c][d]


def two_opt_improve(tour, dist, max_passes=100) -> List[int]:
    """First-improvement 2-opt local search until 2-optimal.  O(passes*n^2)."""
    tour = list(tour)
    n = len(tour)
    improved = True
    passes = 0
    while improved and passes < max_passes:
        improved = False
        passes += 1
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                if _two_opt_delta(tour, dist, i, j) < -1e-12:
                    tour[i:j + 1] = reversed(tour[i:j + 1])
                    improved = True
    return tour


def hill_climbing_tsp(dist, seed=None, rng=None, restarts=1) -> TourResult:
    """Steepest-descent 2-opt hill climbing from (seeded) random starts.

    Deterministic given the start; restarts sample different basins.
    Gets stuck in local optima -- compare SA / tabu / GA in bench.py.
    """
    r = _rng(seed, rng)
    best: Optional[TourResult] = None
    history = []
    for _ in range(restarts):
        start = list(range(len(dist)))
        r.shuffle(start)
        tour = two_opt_improve(start, dist)
        length = tour_length(tour, dist)
        history.append(length)
        if best is None or length < best.length:
            best = TourResult(tour=tour, length=length, history=list(history),
                              snapshots=[list(tour)], method="hill-climbing-2opt")
    best.iterations = restarts
    return best


# --------------------------------------------------------------------------
# Simulated annealing
# --------------------------------------------------------------------------

def simulated_annealing_tsp(dist, max_iter=60000, seed=None, rng=None,
                            t_start=None, t_end=1e-3,
                            snapshot_every=None) -> TourResult:
    """Simulated annealing on TSP with 2-opt / swap neighbours.  O(T).

    Accept worse moves with probability exp(-delta/T); geometric cooling
    T: t_start -> t_end.  Escapes local optima early, freezes late.
    Delta evaluation is O(1), so 10^5 iterations run in well under a second.
    """
    r = _rng(seed, rng)
    n = len(dist)
    tour = list(range(n))
    r.shuffle(tour)
    cur = tour_length(tour, dist)
    if t_start is None:
        t_start = max(1.0, cur / n)          # scale-free default temperature
    best, best_len = list(tour), cur
    history: List[float] = []
    snapshots: List[List[int]] = [list(tour)]
    if snapshot_every is None:
        snapshot_every = max(1, max_iter // 12)
    log_ratio = math.log(t_end / t_start)
    for it in range(max_iter):
        temp = t_start * math.exp(log_ratio * it / max(1, max_iter - 1))
        if r.random() < 0.8:                                  # 2-opt move
            i = r.randrange(1, n - 1)
            j = r.randrange(i + 1, n)
            delta = _two_opt_delta(tour, dist, i, j)
            if delta <= 0 or r.random() < math.exp(-delta / temp):
                tour[i:j + 1] = reversed(tour[i:j + 1])
                cur += delta
        else:                                                 # swap move
            i, j = r.sample(range(n), 2)
            tour[i], tour[j] = tour[j], tour[i]
            new = tour_length(tour, dist)
            if new <= cur or r.random() < math.exp(-(new - cur) / temp):
                cur = new
            else:
                tour[i], tour[j] = tour[j], tour[i]
        if cur < best_len:
            best, best_len = list(tour), cur
        if it % max(1, max_iter // 200) == 0:
            history.append(best_len)
        if it % snapshot_every == 0:
            snapshots.append(list(best))
    # final polish: 2-opt to a local optimum never hurts
    polished = two_opt_improve(best, dist)
    if tour_length(polished, dist) < best_len:
        best, best_len = polished, tour_length(polished, dist)
    snapshots.append(list(best))
    history.append(best_len)
    return TourResult(tour=best, length=best_len, iterations=max_iter,
                      history=history, snapshots=snapshots,
                      method="simulated-annealing")


def simulated_annealing(f, x0, step=1.0, max_iter=20000, seed=None, rng=None,
                        t_start=1.0, t_end=1e-4) -> OptResult:
    """Generic SA for continuous f.  Gaussian proposals, Metropolis rule."""
    r = _rng(seed, rng)
    x = [float(v) for v in x0]
    fx = f(x)
    best, best_f = list(x), fx
    history = []
    log_ratio = math.log(t_end / t_start)
    for it in range(max_iter):
        temp = t_start * math.exp(log_ratio * it / max(1, max_iter - 1))
        cand = [xi + r.gauss(0.0, step * (0.1 + temp)) for xi in x]
        fc = f(cand)
        if fc <= fx or r.random() < math.exp(-(fc - fx) / max(temp, 1e-12)):
            x, fx = cand, fc
            if fc < best_f:
                best, best_f = list(cand), fc
        if it % max(1, max_iter // 200) == 0:
            history.append(best_f)
    history.append(best_f)
    return OptResult(x=best, fun=best_f, iterations=max_iter,
                     history=history, method="simulated-annealing")


# --------------------------------------------------------------------------
# Genetic algorithm
# --------------------------------------------------------------------------

def _order_crossover(p1: List[int], p2: List[int], r: random.Random) -> List[int]:
    """OX1 crossover: copy a slice of p1, fill the rest in p2's order."""
    n = len(p1)
    a, b = sorted(r.sample(range(n), 2))
    child: List[Optional[int]] = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    taken = set(p1[a:b + 1])
    fill = [c for c in p2 if c not in taken]
    idx = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[idx]
            idx += 1
    return child  # type: ignore[return-value]


def genetic_algorithm_tsp(dist, pop_size=80, generations=300, seed=None,
                          rng=None, mutation_rate=0.2, elite=2,
                          snapshot_every=None) -> TourResult:
    """GA for TSP: tournament selection, OX crossover, swap/inversion
    mutation, elitism.  O(generations * pop * n).  Memetic touch: the
    final champion is 2-opt polished (documented, not hidden)."""
    r = _rng(seed, rng)
    n = len(dist)
    pop = []
    for _ in range(pop_size):
        t = list(range(n))
        r.shuffle(t)
        pop.append(t)
    # seed one greedy individual -- standard practice, still seeded overall
    pop[0] = nearest_neighbour_tsp(dist).tour

    def fitness(tour):
        return tour_length(tour, dist)

    lengths = [fitness(t) for t in pop]   # cached; never recompute in loops

    history: List[float] = []
    snapshots: List[List[int]] = []
    if snapshot_every is None:
        snapshot_every = max(1, generations // 12)
    best_tour, best_len = None, math.inf
    for gen in range(generations):
        order = sorted(range(pop_size), key=lambda i: lengths[i])
        scored = [pop[i] for i in order]
        scored_len = [lengths[i] for i in order]
        if scored_len[0] < best_len:
            best_tour, best_len = list(scored[0]), scored_len[0]
        history.append(best_len)
        if gen % snapshot_every == 0:
            snapshots.append(list(best_tour))
        new_pop = [list(t) for t in scored[:elite]]

        def tournament() -> List[int]:
            cand = [r.randrange(pop_size) for _ in range(3)]
            return scored[min(cand, key=lambda i: scored_len[i])]

        while len(new_pop) < pop_size:
            child = _order_crossover(tournament(), tournament(), r)
            if r.random() < mutation_rate:
                if r.random() < 0.5:
                    i, j = r.sample(range(n), 2)
                    child[i], child[j] = child[j], child[i]
                else:
                    i, j = sorted(r.sample(range(n), 2))
                    child[i:j + 1] = reversed(child[i:j + 1])
            new_pop.append(child)
        pop = new_pop
        lengths = [fitness(t) for t in pop]
    polished = two_opt_improve(best_tour, dist)
    if tour_length(polished, dist) < best_len:
        best_tour, best_len = polished, tour_length(polished, dist)
    snapshots.append(list(best_tour))
    history.append(best_len)
    return TourResult(tour=best_tour, length=best_len, iterations=generations,
                      history=history, snapshots=snapshots,
                      method="genetic-algorithm")


@dataclass
class KnapsackResult:
    items: List[int]          # indices taken
    value: float
    weight: float
    iterations: int = 0
    history: List[float] = field(default_factory=list)
    method: str = ""


def _repair_knapsack(bits, weights, values, capacity):
    """Drop worst value/weight items until feasible, then greedy-fill."""
    bits = list(bits)
    total_w = sum(w for w, b in zip(weights, bits) if b)
    order = sorted(range(len(bits)), key=lambda i: values[i] / max(weights[i], 1e-12))
    for i in order:
        if total_w <= capacity:
            break
        if bits[i]:
            bits[i] = 0
            total_w -= weights[i]
    for i in reversed(order):
        if not bits[i] and total_w + weights[i] <= capacity:
            bits[i] = 1
            total_w += weights[i]
    return bits


def genetic_algorithm_knapsack(weights, values, capacity, pop_size=60,
                               generations=200, seed=None, rng=None,
                               mutation_rate=0.02) -> KnapsackResult:
    """Binary GA for 0/1 knapsack with repair.  O(G*P*n)."""
    r = _rng(seed, rng)
    n = len(weights)

    def evaluate(bits):
        bits = _repair_knapsack(bits, weights, values, capacity)
        return bits, sum(v for v, b in zip(values, bits) if b)

    pop = [[r.randint(0, 1) for _ in range(n)] for _ in range(pop_size)]
    history = []
    best_bits, best_val = None, -1.0
    for _ in range(generations):
        scored = sorted((evaluate(b) for b in pop), key=lambda t: -t[1])
        if scored[0][1] > best_val:
            best_bits, best_val = list(scored[0][0]), scored[0][1]
        history.append(best_val)
        parents = [b for b, _ in scored[:max(2, pop_size // 2)]]
        new_pop = [list(best_bits)]
        while len(new_pop) < pop_size:
            p1, p2 = r.choice(parents), r.choice(parents)
            cut = r.randrange(1, n) if n > 1 else 1
            child = p1[:cut] + p2[cut:]
            child = [1 - b if r.random() < mutation_rate else b for b in child]
            new_pop.append(child)
        pop = new_pop
    items = [i for i, b in enumerate(best_bits) if b]
    return KnapsackResult(items=items, value=best_val,
                          weight=sum(weights[i] for i in items),
                          iterations=generations, history=history,
                          method="genetic-algorithm")


# --------------------------------------------------------------------------
# Ant colony optimisation
# --------------------------------------------------------------------------

def ant_colony_tsp(dist, n_ants=20, iterations=100, seed=None, rng=None,
                   alpha=1.0, beta=3.0, rho=0.1, q=100.0) -> TourResult:
    """ACO (Dorigo 1992).  O(iterations * ants * n^2).

    Ants build tours probabilistically ~ tau^alpha * eta^beta
    (eta = 1/distance); pheromone evaporates by (1-rho) and is reinforced
    on good tours.  Final champion is 2-opt polished (documented).
    """
    r = _rng(seed, rng)
    n = len(dist)
    tau = [[1.0] * n for _ in range(n)]
    eta = [[0.0 if i == j else (1.0 / max(dist[i][j], 1e-12)) ** beta
            for j in range(n)] for i in range(n)]  # eta^beta, precomputed
    best_tour, best_len = None, math.inf
    history, snapshots = [], []
    snap_every = max(1, iterations // 12)
    for it in range(iterations):
        tours = []
        for _ in range(n_ants):
            start = r.randrange(n)
            tour, seen = [start], {start}
            while len(tour) < n:
                cur = tour[-1]
                weights = []
                cands = []
                for j in range(n):
                    if j not in seen:
                        cands.append(j)
                        weights.append((tau[cur][j] if alpha == 1.0
                                        else tau[cur][j] ** alpha)
                                       * eta[cur][j])
                total = sum(weights)
                pick, acc = r.random() * total, 0.0
                nxt = cands[-1]
                for c, wgt in zip(cands, weights):
                    acc += wgt
                    if acc >= pick:
                        nxt = c
                        break
                tour.append(nxt)
                seen.add(nxt)
            tours.append(tour)
        for i in range(n):
            for j in range(n):
                tau[i][j] *= (1.0 - rho)
        for tour in tours:
            length = tour_length(tour, dist)
            if length < best_len:
                best_tour, best_len = list(tour), length
            deposit = q / length
            for k in range(n):
                a, b = tour[k], tour[(k + 1) % n]
                tau[a][b] += deposit
                tau[b][a] += deposit
        # elitist reinforcement of the incumbent
        deposit = q / best_len
        for k in range(n):
            a, b = best_tour[k], best_tour[(k + 1) % n]
            tau[a][b] += deposit
            tau[b][a] += deposit
        history.append(best_len)
        if it % snap_every == 0:
            snapshots.append(list(best_tour))
    polished = two_opt_improve(best_tour, dist)
    if tour_length(polished, dist) < best_len:
        best_tour, best_len = polished, tour_length(polished, dist)
    snapshots.append(list(best_tour))
    history.append(best_len)
    return TourResult(tour=best_tour, length=best_len, iterations=iterations,
                      history=history, snapshots=snapshots, method="ant-colony")


# --------------------------------------------------------------------------
# Tabu search
# --------------------------------------------------------------------------

def tabu_search_tsp(dist, iterations=300, seed=None, rng=None,
                    tenure=None) -> TourResult:
    """Tabu search over the 2-opt neighbourhood.  O(iterations * n^2).

    Each step takes the best neighbour even if worse (climbs out of local
    optima), forbidding recently reversed segment endpoints for ``tenure``
    steps unless the move beats the global best (aspiration criterion).
    Deterministic given the seeded start.
    """
    r = _rng(seed, rng)
    n = len(dist)
    if tenure is None:
        tenure = max(5, n // 2)
    tour = list(range(n))
    r.shuffle(tour)
    tour = two_opt_improve(tour, dist)
    cur_len = tour_length(tour, dist)
    best_tour, best_len = list(tour), cur_len
    tabu_until = {}          # (city_a, city_b) -> iteration when it expires
    history, snapshots = [], [list(best_tour)]
    snap_every = max(1, iterations // 12)
    for it in range(iterations):
        best_move, best_delta = None, math.inf
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                delta = _two_opt_delta(tour, dist, i, j)
                key = (tour[i - 1], tour[j])
                is_tabu = tabu_until.get(key, -1) > it
                if is_tabu and cur_len + delta >= best_len - 1e-12:
                    continue                      # aspiration overrides tabu
                if delta < best_delta:
                    best_delta, best_move = delta, (i, j)
        if best_move is None:
            break
        i, j = best_move
        tabu_until[(tour[i - 1], tour[i])] = it + tenure
        tabu_until[(tour[j], tour[(j + 1) % n])] = it + tenure
        tour[i:j + 1] = reversed(tour[i:j + 1])
        cur_len += best_delta
        if cur_len < best_len:
            best_tour, best_len = list(tour), cur_len
        history.append(best_len)
        if it % snap_every == 0:
            snapshots.append(list(best_tour))
    snapshots.append(list(best_tour))
    return TourResult(tour=best_tour, length=best_len, iterations=iterations,
                      history=history, snapshots=snapshots, method="tabu-search")


# --------------------------------------------------------------------------
# Linear programming: two-phase simplex
# --------------------------------------------------------------------------

@dataclass
class LPResult:
    x: List[float]
    objective: float
    status: str            # 'optimal' | 'infeasible' | 'unbounded'
    iterations: int = 0


def _pivot(tableau, basis, row, col):
    """Gauss-Jordan pivot on tableau[row][col]; basis[row] becomes col."""
    piv = tableau[row][col]
    tableau[row] = [v / piv for v in tableau[row]]
    for i, r in enumerate(tableau):
        if i != row and abs(r[col]) > 1e-12:
            factor = r[col]
            tableau[i] = [a - factor * b for a, b in zip(r, tableau[row])]
    basis[row] = col


def _simplex_phase(tableau, basis, n_vars, max_iter=10000):
    """Maximise with tableau[-1] = [-c | 0].  Bland's rule (smallest index
    entering/leaving) prevents cycling on degenerate problems.
    Returns (status, iterations)."""
    m = len(basis)
    obj = tableau[-1]
    for it in range(1, max_iter + 1):
        entering = next((j for j in range(n_vars) if obj[j] < -1e-9), None)
        if entering is None:
            return "optimal", it
        leaving, best_ratio = None, math.inf
        for i in range(m):
            a = tableau[i][entering]
            if a > 1e-9:
                ratio = tableau[i][-1] / a
                if ratio < best_ratio - 1e-12 or (
                        abs(ratio - best_ratio) <= 1e-12
                        and (leaving is None or basis[i] < basis[leaving])):
                    leaving, best_ratio = i, ratio
        if leaving is None:
            return "unbounded", it
        _pivot(tableau, basis, leaving, entering)
        obj = tableau[-1]
    return "iteration-limit", max_iter


def simplex(c, A, b, senses=None) -> LPResult:
    """Maximise c.x subject to A_i . x  sense_i  b_i, x >= 0.

    senses: list of '<=', '>=', '=' (default all '<=').
    Two-phase simplex with slack/surplus/artificial variables and
    Bland's anti-cycling rule.  Exponential worst case (Klee-Minty),
    polynomial in practice; an optimum is always at a vertex.
    """
    n = len(c)
    m = len(A)
    senses = list(senses) if senses is not None else ["<="] * m
    rows, rhs, sns = [], [], []
    for i in range(m):
        row, bi, s = list(map(float, A[i])), float(b[i]), senses[i]
        if bi < 0:                       # normalise RHS >= 0
            row, bi = [-v for v in row], -bi
            s = {"<=": ">=", ">=": "<=", "=": "="}[s]
        rows.append(row)
        rhs.append(bi)
        sns.append(s)
    # variable layout: [x (n)] [slack/surplus] [artificial]
    extra_cols, basis, artificial = [], [], []
    col = n
    slack_col, art_col = {}, {}
    for i, s in enumerate(sns):
        if s == "<=":
            slack_col[i] = col
            basis.append(col)
            col += 1
        elif s == ">=":
            slack_col[i] = col
            col += 1
            art_col[i] = col
            artificial.append(col)
            basis.append(col)
            col += 1
        else:                            # '='
            art_col[i] = col
            artificial.append(col)
            basis.append(col)
            col += 1
    n_vars = col
    tableau = []
    for i in range(m):
        row = [0.0] * (n_vars + 1)
        row[:n] = rows[i]
        if sns[i] == "<=":
            row[slack_col[i]] = 1.0
        elif sns[i] == ">=":
            row[slack_col[i]] = -1.0
            row[art_col[i]] = 1.0
        else:
            row[art_col[i]] = 1.0
        row[-1] = rhs[i]
        tableau.append(row)
    total_iters = 0
    if artificial:
        # Phase I: maximise -(sum of artificials)
        obj = [0.0] * (n_vars + 1)
        for a in artificial:
            obj[a] = 1.0                 # z - (-sum a) => +1 coefficients
        tableau.append(obj)
        for i in range(m):               # make basic artificials cost-free
            if basis[i] in artificial:
                tableau[-1] = [u - v for u, v in zip(tableau[-1], tableau[i])]
        status, iters = _simplex_phase(tableau, basis, n_vars)
        total_iters += iters
        if tableau[-1][-1] < -1e-7:
            return LPResult(x=[0.0] * n, objective=math.nan,
                            status="infeasible", iterations=total_iters)
        # drive any remaining basic artificials (value 0) out of the basis
        for i in range(m):
            if basis[i] in artificial:
                for j in range(n_vars):
                    if j not in artificial and abs(tableau[i][j]) > 1e-9:
                        _pivot(tableau, basis, i, j)
                        break
        tableau.pop()                    # drop phase-I objective
        # drop artificial columns, remap basis
        keep = [j for j in range(n_vars) if j not in artificial]
        remap = {old: new for new, old in enumerate(keep)}
        tableau = [[row[j] for j in keep] + [row[-1]] for row in tableau]
        basis = [remap[bb] for bb in basis]
        n_vars = len(keep)
        # keep only non-redundant rows (basis still valid by construction)
    # Phase II: real objective
    obj = [0.0] * (n_vars + 1)
    for j in range(n):
        obj[j] = -float(c[j])
    tableau.append(obj)
    for i in range(m):
        if basis[i] < n and abs(c[basis[i]]) > 0:
            factor = tableau[-1][basis[i]]
            if abs(factor) > 1e-12:
                tableau[-1] = [u - factor * v
                               for u, v in zip(tableau[-1], tableau[i])]
    status, iters = _simplex_phase(tableau, basis, n_vars)
    total_iters += iters
    if status != "optimal":
        return LPResult(x=[0.0] * n,
                        objective=math.inf if status == "unbounded" else math.nan,
                        status=status, iterations=total_iters)
    x = [0.0] * n
    for i in range(m):
        if basis[i] < n:
            x[basis[i]] = tableau[i][-1]
    x = [0.0 if abs(v) < 1e-10 else v for v in x]
    return LPResult(x=x, objective=sum(ci * xi for ci, xi in zip(c, x)),
                    status="optimal", iterations=total_iters)


# --------------------------------------------------------------------------
# Branch and bound: knapsack
# --------------------------------------------------------------------------

def branch_and_bound_knapsack(weights, values, capacity) -> KnapsackResult:
    """Exact 0/1 knapsack by branch & bound.  O(2^n) worst case.

    Items sorted by value/weight ratio; the fractional-knapsack (LP)
    relaxation gives an upper bound at every node, pruning subtrees that
    cannot beat the incumbent.  In practice solves n=100+ easily.
    """
    n = len(weights)
    order = sorted(range(n), key=lambda i: -values[i] / max(weights[i], 1e-12))
    w = [weights[i] for i in order]
    v = [values[i] for i in order]

    def fractional_bound(idx, cur_w, cur_v):
        bound, room = cur_v, capacity - cur_w
        for k in range(idx, n):
            if w[k] <= room:
                room -= w[k]
                bound += v[k]
            else:
                bound += v[k] * room / w[k]
                break
        return bound

    best_val, best_taken = 0.0, []
    nodes = 0
    # stack entries: (idx, cur_w, cur_v, taken_tuple)
    stack = [(0, 0.0, 0.0, ())]
    while stack:
        idx, cur_w, cur_v, taken = stack.pop()
        nodes += 1
        if cur_v > best_val:
            best_val, best_taken = cur_v, list(taken)
        if idx >= n:
            continue
        if fractional_bound(idx, cur_w, cur_v) <= best_val + 1e-12:
            continue                                   # prune
        stack.append((idx + 1, cur_w, cur_v, taken))   # exclude
        if cur_w + w[idx] <= capacity:                 # include
            stack.append((idx + 1, cur_w + w[idx], cur_v + v[idx],
                          taken + (order[idx],)))
    items = sorted(best_taken)
    return KnapsackResult(items=items, value=best_val,
                          weight=sum(weights[i] for i in items),
                          iterations=nodes, method="branch-and-bound")


def brute_force_knapsack(weights, values, capacity) -> KnapsackResult:
    """Exact knapsack by enumeration.  O(n*2^n) -- test oracle."""
    n = len(weights)
    best_val, best_items = 0.0, []
    for mask in range(1 << n):
        items = [i for i in range(n) if mask >> i & 1]
        if sum(weights[i] for i in items) <= capacity:
            val = sum(values[i] for i in items)
            if val > best_val:
                best_val, best_items = val, items
    return KnapsackResult(items=best_items, value=best_val,
                          weight=sum(weights[i] for i in best_items),
                          method="brute-force")


def greedy_knapsack(weights, values, capacity) -> KnapsackResult:
    """Ratio-greedy knapsack.  O(n log n).  Naive baseline for bench."""
    order = sorted(range(len(weights)),
                   key=lambda i: -values[i] / max(weights[i], 1e-12))
    items, total_w, total_v = [], 0.0, 0.0
    for i in order:
        if total_w + weights[i] <= capacity:
            items.append(i)
            total_w += weights[i]
            total_v += values[i]
    return KnapsackResult(items=sorted(items), value=total_v, weight=total_w,
                          method="greedy")


# --------------------------------------------------------------------------
# Branch and bound: TSP
# --------------------------------------------------------------------------

def branch_and_bound_tsp(dist) -> TourResult:
    """Exact TSP by branch & bound.  O(n!) worst case, prunes heavily.

    Lower bound for a partial path: cost so far + for every node that
    still needs an outgoing edge (current node + unvisited), its cheapest
    legal outgoing edge.  Each completion uses exactly one such edge per
    node, so the sum is a valid lower bound.  Incumbent seeded by
    nearest-neighbour + 2-opt.
    """
    n = len(dist)
    incumbent = hill_climbing_tsp(dist, seed=0, restarts=3)
    best_tour, best_len = list(incumbent.tour), incumbent.length
    # rotate incumbent so it starts at 0 for comparability
    k = best_tour.index(0)
    best_tour = best_tour[k:] + best_tour[:k]
    nodes = 0

    def lower_bound(path, cost):
        unvisited = [j for j in range(n) if j not in path]
        bound = cost
        cur = path[-1]
        targets = unvisited if unvisited else [0]
        bound += min(dist[cur][j] for j in targets)
        for v in unvisited:
            bound += min(dist[v][j] for j in unvisited + [0] if j != v)
        return bound

    # DFS, cheapest next city first (finds good incumbents early)
    stack = [([0], 0.0)]
    while stack:
        path, cost = stack.pop()
        nodes += 1
        if len(path) == n:
            total = cost + dist[path[-1]][0]
            if total < best_len:
                best_tour, best_len = list(path), total
            continue
        if lower_bound(path, cost) >= best_len - 1e-12:
            continue                                   # prune
        nxt = sorted((j for j in range(n) if j not in path),
                     key=lambda j: -dist[path[-1]][j])   # pop cheapest last
        for j in nxt:
            stack.append((path + [j], cost + dist[path[-1]][j]))
    return TourResult(tour=best_tour, length=best_len, iterations=nodes,
                      method="branch-and-bound")


# --------------------------------------------------------------------------
# Meet-in-the-middle subset sum
# --------------------------------------------------------------------------

@dataclass
class SubsetSumResult:
    subset: List[int]      # indices
    total: float
    exact: bool
    method: str = "meet-in-the-middle"


def meet_in_the_middle_subset_sum(numbers, target) -> SubsetSumResult:
    """Subset of ``numbers`` with sum closest to (and <=) ``target``;
    exact=True iff the target is hit precisely.

    Horowitz-Sahni: split in half, enumerate all 2^(n/2) sums per half,
    sort one half, binary-search the complement for each sum of the
    other.  O(2^(n/2) * n) time/memory vs O(2^n) brute force --
    n=40 becomes feasible (~2^20 per half).
    """
    import bisect
    n = len(numbers)
    half = n // 2
    left, right = numbers[:half], numbers[half:]

    def enumerate_half(arr, offset):
        # incremental sums via lowest set bit: O(2^(n/2)), not O(n*2^(n/2))
        size = 1 << len(arr)
        sums = [0.0] * size
        out = [(0.0, [])]
        for mask in range(1, size):
            lsb = mask & -mask
            bit = lsb.bit_length() - 1
            prev = mask ^ lsb
            sums[mask] = sums[prev] + arr[bit]
            out.append((sums[mask], out[prev][1] + [offset + bit]))
        return out

    right_sums = enumerate_half(right, half)
    right_sums.sort(key=lambda t: t[0])
    right_vals = [s for s, _ in right_sums]
    best_total, best_idx = 0.0, []
    for s_left, idx_left in enumerate_half(left, 0):
        if s_left > target:
            continue
        pos = bisect.bisect_right(right_vals, target - s_left) - 1
        if pos >= 0:
            total = s_left + right_vals[pos]
            if total > best_total:
                best_total = total
                best_idx = idx_left + right_sums[pos][1]
        elif s_left > best_total:
            best_total, best_idx = s_left, idx_left
    return SubsetSumResult(subset=sorted(best_idx), total=best_total,
                           exact=abs(best_total - target) < 1e-9)


def brute_force_subset_sum(numbers, target) -> SubsetSumResult:
    """O(n*2^n) enumeration -- test oracle for meet-in-the-middle."""
    best_total, best_idx = 0.0, []
    sums = [0.0] * (1 << len(numbers))       # lowbit-incremental, O(2^n)
    for mask in range(1, 1 << len(numbers)):
        lsb = mask & -mask
        sums[mask] = sums[mask ^ lsb] + numbers[lsb.bit_length() - 1]
    for mask, total in enumerate(sums):
        if total <= target and total > best_total:
            best_total = total
            best_idx = [i for i in range(len(numbers)) if mask >> i & 1]
    return SubsetSumResult(subset=best_idx, total=best_total,
                           exact=abs(best_total - target) < 1e-9,
                           method="brute-force")


# --------------------------------------------------------------------------
# Backtracking: N-queens
# --------------------------------------------------------------------------

def n_queens(n: int, find_all: bool = True, limit: Optional[int] = None):
    """All N-queens solutions via bitmask backtracking.

    Columns and both diagonals are bitmasks; each recursion places one
    queen per row.  Counts: n=8 -> 92, n=10 -> 724, n=12 -> 14200.
    Returns list of solutions (each a list: column per row), or the
    first solution / None when find_all=False.
    """
    solutions: List[List[int]] = []
    full = (1 << n) - 1

    def search(cols, diag_down, diag_up, placed):
        if limit is not None and len(solutions) >= limit:
            return True
        if cols == full:
            solutions.append(list(placed))
            return not find_all
        available = full & ~(cols | diag_down | diag_up)
        while available:
            bit = available & -available
            available -= bit
            placed.append(bit.bit_length() - 1)
            stop = search(cols | bit,
                          ((diag_down | bit) << 1) & full,
                          (diag_up | bit) >> 1,
                          placed)
            placed.pop()
            if stop:
                return True
        return False

    search(0, 0, 0, [])
    if find_all:
        return solutions
    return solutions[0] if solutions else None


def count_n_queens(n: int) -> int:
    """Count only (no solution storage) -- same bitmask recursion."""
    full = (1 << n) - 1
    count = 0

    def search(cols, d1, d2):
        nonlocal count
        if cols == full:
            count += 1
            return
        available = full & ~(cols | d1 | d2)
        while available:
            bit = available & -available
            available -= bit
            search(cols | bit, ((d1 | bit) << 1) & full, (d2 | bit) >> 1)

    search(0, 0, 0)
    return count


def valid_queens(solution: Sequence[int]) -> bool:
    n = len(solution)
    if sorted(solution) != list(range(n)):
        return False
    return all(abs(solution[i] - solution[j]) != j - i
               for i in range(n) for j in range(i + 1, n))


# --------------------------------------------------------------------------
# Backtracking: Sudoku
# --------------------------------------------------------------------------

def solve_sudoku(grid: Sequence[Sequence[int]]) -> Optional[List[List[int]]]:
    """Solve a 9x9 Sudoku (0 = blank) by backtracking + MRV heuristic.

    Always branch on the empty cell with fewest legal candidates
    (minimum-remaining-values): collapses the search tree so even
    'hardest' published puzzles solve in milliseconds.  Returns a new
    solved grid, or None if unsatisfiable.  Input is not mutated.
    """
    board = [list(row) for row in grid]
    rows = [set() for _ in range(9)]
    cols = [set() for _ in range(9)]
    boxes = [set() for _ in range(9)]
    empties = []
    for i in range(9):
        for j in range(9):
            v = board[i][j]
            if v:
                if v in rows[i] or v in cols[j] or v in boxes[(i // 3) * 3 + j // 3]:
                    return None                      # contradictory givens
                rows[i].add(v)
                cols[j].add(v)
                boxes[(i // 3) * 3 + j // 3].add(v)
            else:
                empties.append((i, j))

    def candidates(i, j):
        used = rows[i] | cols[j] | boxes[(i // 3) * 3 + j // 3]
        return [v for v in range(1, 10) if v not in used]

    def search(remaining):
        if not remaining:
            return True
        # MRV: pick the cell with fewest candidates
        best_k, best_cands = None, None
        for k, (i, j) in enumerate(remaining):
            cands = candidates(i, j)
            if best_cands is None or len(cands) < len(best_cands):
                best_k, best_cands = k, cands
                if len(cands) <= 1:
                    break
        if not best_cands:
            return False
        i, j = remaining[best_k]
        rest = remaining[:best_k] + remaining[best_k + 1:]
        box = (i // 3) * 3 + j // 3
        for v in best_cands:
            board[i][j] = v
            rows[i].add(v); cols[j].add(v); boxes[box].add(v)
            if search(rest):
                return True
            rows[i].discard(v); cols[j].discard(v); boxes[box].discard(v)
            board[i][j] = 0
        return False

    return board if search(empties) else None


def valid_sudoku(grid: Sequence[Sequence[int]]) -> bool:
    target = set(range(1, 10))
    if any(set(row) != target for row in grid):
        return False
    if any({grid[i][j] for i in range(9)} != target for j in range(9)):
        return False
    return all({grid[i][j] for i in range(bi, bi + 3) for j in range(bj, bj + 3)}
               == target for bi in (0, 3, 6) for bj in (0, 3, 6))


# --------------------------------------------------------------------------
# Minimax with alpha-beta pruning: tic-tac-toe (perfect) + Connect-4-lite
# --------------------------------------------------------------------------

TTT_LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
             (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def ttt_winner(board: Sequence[str]) -> Optional[str]:
    """'X', 'O', 'draw', or None if the game is still open."""
    for a, b, c in TTT_LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return "draw" if " " not in board else None


def minimax_tictactoe(board, player, alpha=-math.inf, beta=math.inf,
                      _stats=None):
    """Alpha-beta minimax.  Returns (score, best_move) for ``player`` to move
    as the maximiser's perspective is fixed: score is from X's viewpoint
    (+1 X wins, -1 O wins, 0 draw), depth-discounted to prefer fast wins.

    Plain minimax explores 9! leaf paths; alpha-beta with the same move
    order prunes most of them (O(b^(d/2)) with perfect ordering).
    ``_stats`` optionally collects node counts (used by bench.py to
    measure pruning vs the naive no-pruning baseline).
    """
    if _stats is not None:
        _stats["nodes"] = _stats.get("nodes", 0) + 1
    winner = ttt_winner(board)
    empties = board.count(" ")
    if winner == "X":
        return 1 + empties, None          # prefer quicker wins
    if winner == "O":
        return -1 - empties, None
    if winner == "draw":
        return 0, None
    opponent = "O" if player == "X" else "X"
    best_move = None
    if player == "X":                     # maximiser
        value = -math.inf
        for i in range(9):
            if board[i] == " ":
                board[i] = "X"
                score, _ = minimax_tictactoe(board, opponent, alpha, beta, _stats)
                board[i] = " "
                if score > value:
                    value, best_move = score, i
                alpha = max(alpha, value)
                if alpha >= beta:
                    break                 # beta cut-off
        return value, best_move
    value = math.inf                      # minimiser
    for i in range(9):
        if board[i] == " ":
            board[i] = "O"
            score, _ = minimax_tictactoe(board, opponent, alpha, beta, _stats)
            board[i] = " "
            if score < value:
                value, best_move = score, i
            beta = min(beta, value)
            if alpha >= beta:
                break                     # alpha cut-off
    return value, best_move


def minimax_tictactoe_naive(board, player, _stats=None):
    """Plain minimax, no pruning -- bench baseline for alpha-beta."""
    if _stats is not None:
        _stats["nodes"] = _stats.get("nodes", 0) + 1
    winner = ttt_winner(board)
    empties = board.count(" ")
    if winner == "X":
        return 1 + empties, None
    if winner == "O":
        return -1 - empties, None
    if winner == "draw":
        return 0, None
    opponent = "O" if player == "X" else "X"
    best_move = None
    if player == "X":
        value = -math.inf
        for i in range(9):
            if board[i] == " ":
                board[i] = "X"
                score, _ = minimax_tictactoe_naive(board, opponent, _stats)
                board[i] = " "
                if score > value:
                    value, best_move = score, i
        return value, best_move
    value = math.inf
    for i in range(9):
        if board[i] == " ":
            board[i] = "O"
            score, _ = minimax_tictactoe_naive(board, opponent, _stats)
            board[i] = " "
            if score < value:
                value, best_move = score, i
    return value, best_move


from functools import lru_cache as _lru_cache


@_lru_cache(maxsize=None)
def _ttt_solve(board_tuple, player):
    """Exact alpha-beta value+move, memoised over the <=3^9 board states
    (transposition table).  Full-window search => cached values are exact."""
    return minimax_tictactoe(list(board_tuple), player)


def tictactoe_best_move(board, player) -> int:
    """Perfect move for ``player`` ('X' or 'O'); board is a list of 9.
    Memoised: repeated positions are O(1) after the first solve."""
    _, move = _ttt_solve(tuple(board), player)
    if move is None:
        raise ValueError("no legal move (game over)")
    return move


# ---- Connect Four "lite": full 6x7 board, depth-limited heuristic search --

C4_ROWS, C4_COLS = 6, 7
C4_ORDER = [3, 2, 4, 1, 5, 0, 6]        # centre-first move ordering


def c4_empty_board() -> List[List[int]]:
    return [[0] * C4_COLS for _ in range(C4_ROWS)]   # 0 empty, 1 / 2 players


def c4_drop(board, col, player) -> Optional[int]:
    """Drop a disc; returns the row it lands in, or None if column full."""
    for row in range(C4_ROWS - 1, -1, -1):
        if board[row][col] == 0:
            board[row][col] = player
            return row
    return None


def c4_winner(board) -> int:
    """1, 2, or 0 (no winner yet / draw -- check c4_legal_moves for draw)."""
    for r in range(C4_ROWS):
        for c in range(C4_COLS):
            p = board[r][c]
            if p == 0:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + k * dr, c + k * dc) for k in range(4)]
                if all(0 <= rr < C4_ROWS and 0 <= cc < C4_COLS
                       and board[rr][cc] == p for rr, cc in cells):
                    return p
    return 0


def c4_legal_moves(board) -> List[int]:
    return [c for c in C4_ORDER if board[0][c] == 0]


def _c4_window_score(window, player, opponent) -> int:
    mine, theirs, empty = window.count(player), window.count(opponent), window.count(0)
    if mine == 4:
        return 100000
    if mine == 3 and empty == 1:
        return 100
    if mine == 2 and empty == 2:
        return 10
    if theirs == 3 and empty == 1:
        return -120                      # blocking matters slightly more
    if theirs == 2 and empty == 2:
        return -10
    return 0


def c4_evaluate(board, player) -> int:
    """Heuristic: sum over all length-4 windows + centre-column bonus."""
    opponent = 3 - player
    score = 3 * sum(1 for r in range(C4_ROWS) if board[r][C4_COLS // 2] == player)
    for r in range(C4_ROWS):
        for c in range(C4_COLS - 3):
            score += _c4_window_score([board[r][c + k] for k in range(4)],
                                      player, opponent)
    for c in range(C4_COLS):
        for r in range(C4_ROWS - 3):
            score += _c4_window_score([board[r + k][c] for k in range(4)],
                                      player, opponent)
    for r in range(C4_ROWS - 3):
        for c in range(C4_COLS - 3):
            score += _c4_window_score([board[r + k][c + k] for k in range(4)],
                                      player, opponent)
            score += _c4_window_score(
                [board[r + 3 - k][c + k] for k in range(4)], player, opponent)
    return score


def connect4_best_move(board, player, depth=5, _stats=None) -> int:
    """Depth-limited alpha-beta minimax for Connect Four.

    Full solve is 7^42 -- infeasible naively; depth 5-6 with centre-first
    ordering + window heuristic plays strong tactical chess-like Connect 4
    (takes immediate wins, blocks immediate threats).  O(b^(d/2)) pruned.
    Board is not mutated.
    """
    board = [list(row) for row in board]
    opponent = 3 - player

    def search(depth_left, alpha, beta, maximising):
        if _stats is not None:
            _stats["nodes"] = _stats.get("nodes", 0) + 1
        winner = c4_winner(board)
        if winner == player:
            return 1_000_000 + depth_left        # prefer faster wins
        if winner == opponent:
            return -1_000_000 - depth_left
        moves = c4_legal_moves(board)
        if depth_left == 0 or not moves:
            return c4_evaluate(board, player)
        if maximising:
            value = -math.inf
            for col in moves:
                row = c4_drop(board, col, player)
                value = max(value, search(depth_left - 1, alpha, beta, False))
                board[row][col] = 0
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        value = math.inf
        for col in moves:
            row = c4_drop(board, col, opponent)
            value = min(value, search(depth_left - 1, alpha, beta, True))
            board[row][col] = 0
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    best_col, best_value, alpha = None, -math.inf, -math.inf
    for col in c4_legal_moves(board):
        row = c4_drop(board, col, player)
        value = search(depth - 1, alpha, math.inf, False)
        board[row][col] = 0
        if value > best_value:
            best_col, best_value = col, value
        alpha = max(alpha, best_value)
    if best_col is None:
        raise ValueError("no legal move (board full)")
    return best_col


__all__ = [
    "sphere", "sphere_grad", "rosenbrock", "rosenbrock_grad", "rastrigin",
    "rastrigin_grad", "ackley", "quadratic_factory", "TEST_FUNCTIONS",
    "numeric_grad", "numeric_hessian", "solve_linear",
    "gradient_descent", "adam", "momentum_gd", "newton", "nelder_mead",
    "hill_climbing", "particle_swarm",
    "distance_matrix", "random_points", "tour_length", "brute_force_tsp",
    "nearest_neighbour_tsp", "random_tour", "two_opt_improve",
    "hill_climbing_tsp", "simulated_annealing_tsp", "simulated_annealing",
    "genetic_algorithm_tsp", "genetic_algorithm_knapsack", "ant_colony_tsp",
    "tabu_search_tsp", "simplex", "branch_and_bound_knapsack",
    "brute_force_knapsack", "greedy_knapsack", "branch_and_bound_tsp",
    "meet_in_the_middle_subset_sum", "brute_force_subset_sum",
    "n_queens", "count_n_queens", "valid_queens", "solve_sudoku",
    "valid_sudoku", "ttt_winner", "minimax_tictactoe",
    "minimax_tictactoe_naive", "tictactoe_best_move",
    "c4_empty_board", "c4_drop", "c4_winner", "c4_legal_moves",
    "c4_evaluate", "connect4_best_move",
    "OptResult", "TourResult", "KnapsackResult", "LPResult", "SubsetSumResult",
]
