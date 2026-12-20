"""Benchmarks for Module 8/8 Optimization vs naive / random baselines.

Every number in results.json is measured on this machine at run time
(time.perf_counter, seeded instances) -- nothing is hard-coded.

Baselines:
  * TSP        : uniform random tour (best of 200), nearest neighbour
  * Knapsack   : ratio-greedy, random feasible subsets (best of 2000)
  * Continuous : random search (best of N samples in the box)
  * Minimax    : plain minimax node count vs alpha-beta node count
  * Exact      : brute force timing vs branch-and-bound / meet-in-the-middle

Run:  python3 bench.py            (writes results.json, prints table)
"""
import json
import math
import os
import random
import time

import optimization as o

HERE = os.path.dirname(os.path.abspath(__file__))


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def bench_continuous():
    rows = {}
    # Rosenbrock from (-1, 1): optimum f=0 at (1,1)
    methods = {
        "vanilla_gd": lambda: o.gradient_descent(
            o.rosenbrock, o.rosenbrock_grad, [-1, 1], lr=0.001, max_iter=5000),
        "momentum": lambda: o.momentum_gd(
            o.rosenbrock, o.rosenbrock_grad, [-1, 1], lr=0.001, max_iter=5000),
        "adam": lambda: o.adam(o.rosenbrock, o.rosenbrock_grad, [-1, 1],
                               lr=0.1, max_iter=3000),
        "newton": lambda: o.newton(o.rosenbrock, o.rosenbrock_grad, [-1, 1]),
        "nelder_mead": lambda: o.nelder_mead(o.rosenbrock, [-1, 1],
                                            max_iter=2000),
        "hill_climbing": lambda: o.hill_climbing(
            o.rosenbrock, [-1, 1], step=0.5, max_iter=20000, seed=7),
    }
    for name, fn in methods.items():
        r, secs = timed(fn)
        rows[f"rosenbrock/{name}"] = {"fun": r.fun, "x": r.x,
                                      "iterations": r.iterations,
                                      "seconds": round(secs, 4)}
    # random-search baseline, same evaluation budget order of magnitude
    def random_search():
        rng = random.Random(7)
        best = min(((o.rosenbrock([rng.uniform(-2, 2), rng.uniform(-2, 2)]))
                    for _ in range(20000)))
        return best
    best, secs = timed(random_search)
    rows["rosenbrock/random_search_baseline"] = {
        "fun": best, "iterations": 20000, "seconds": round(secs, 4)}
    # Rastrigin: multimodal, gradient methods trap, PSO escapes
    r, secs = timed(lambda: o.particle_swarm(
        o.rastrigin, [(-5.12, 5.12)] * 5, seed=1, max_iter=500))
    rows["rastrigin5d/pso"] = {"fun": r.fun, "seconds": round(secs, 4)}
    r, secs = timed(lambda: o.adam(o.rastrigin, o.rastrigin_grad,
                                   [2.5] * 5, lr=0.1, max_iter=2000))
    rows["rastrigin5d/adam_from_2.5"] = {"fun": r.fun,
                                         "seconds": round(secs, 4)}
    return rows


def bench_tsp(n=30, seed=11):
    dist = o.distance_matrix(o.random_points(n, seed=seed))
    rows = {"n_cities": n, "seed": seed}
    best_random, secs = timed(lambda: min(
        o.random_tour(dist, seed=s).length for s in range(200)))
    rows["random_best_of_200"] = {"length": best_random,
                                  "seconds": round(secs, 4)}
    r, secs = timed(lambda: o.nearest_neighbour_tsp(dist))
    rows["nearest_neighbour"] = {"length": r.length, "seconds": round(secs, 4)}
    solvers = {
        "hill_climbing_2opt_x10": lambda: o.hill_climbing_tsp(
            dist, seed=2, restarts=10),
        "simulated_annealing": lambda: o.simulated_annealing_tsp(
            dist, seed=2, max_iter=80000),
        "genetic_algorithm": lambda: o.genetic_algorithm_tsp(dist, seed=2),
        "ant_colony": lambda: o.ant_colony_tsp(dist, seed=2),
        "tabu_search": lambda: o.tabu_search_tsp(dist, seed=2, iterations=500),
    }
    for name, fn in solvers.items():
        r, secs = timed(fn)
        rows[name] = {"length": r.length, "seconds": round(secs, 4),
                      "improvement_vs_random_pct": round(
                          100.0 * (best_random - r.length) / best_random, 1)}
    # exact on a smaller instance: B&B vs brute force
    small = o.distance_matrix(o.random_points(11, seed=42))
    brute, secs_b = timed(lambda: o.brute_force_tsp(small))
    bb, secs_bb = timed(lambda: o.branch_and_bound_tsp(small))
    rows["exact_n11"] = {
        "brute_force_length": brute.length, "brute_force_seconds": round(secs_b, 4),
        "branch_and_bound_length": bb.length,
        "branch_and_bound_seconds": round(secs_bb, 4),
        "branch_and_bound_nodes": bb.iterations,
        "agree": abs(brute.length - bb.length) < 1e-9}
    return rows


def bench_knapsack(n=60, seed=5):
    rng = random.Random(seed)
    weights = [rng.randint(1, 30) for _ in range(n)]
    values = [rng.randint(1, 50) for _ in range(n)]
    capacity = 300
    rows = {"n_items": n, "capacity": capacity, "seed": seed}

    def random_baseline():
        r = random.Random(0)
        best = 0
        for _ in range(2000):
            order = list(range(n))
            r.shuffle(order)
            w = v = 0
            for i in order:
                if w + weights[i] <= capacity:
                    w += weights[i]
                    v += values[i]
            best = max(best, v)
        return best
    best, secs = timed(random_baseline)
    rows["random_best_of_2000"] = {"value": best, "seconds": round(secs, 4)}
    r, secs = timed(lambda: o.greedy_knapsack(weights, values, capacity))
    rows["greedy"] = {"value": r.value, "seconds": round(secs, 4)}
    r, secs = timed(lambda: o.genetic_algorithm_knapsack(
        weights, values, capacity, seed=1))
    rows["genetic_algorithm"] = {"value": r.value, "seconds": round(secs, 4)}
    r, secs = timed(lambda: o.branch_and_bound_knapsack(
        weights, values, capacity))
    rows["branch_and_bound_exact"] = {"value": r.value, "nodes": r.iterations,
                                      "seconds": round(secs, 4)}
    return rows


def bench_subset_sum():
    rng = random.Random(1)
    numbers = [rng.randint(1, 10 ** 6) for _ in range(34)]
    target = sum(numbers[i] for i in [0, 5, 11, 20, 33])
    r, secs = timed(lambda: o.meet_in_the_middle_subset_sum(numbers, target))
    small = numbers[:22]
    small_target = sum(small[i] for i in [0, 5, 11])
    _, secs_brute = timed(lambda: o.brute_force_subset_sum(small, small_target))
    _, secs_mitm_small = timed(
        lambda: o.meet_in_the_middle_subset_sum(small, small_target))
    return {"n34_meet_in_the_middle": {"exact": r.exact,
                                       "seconds": round(secs, 4)},
            "n22_brute_force_seconds": round(secs_brute, 4),
            "n22_meet_in_the_middle_seconds": round(secs_mitm_small, 4)}


def bench_games_and_backtracking():
    stats_ab, stats_naive = {}, {}
    _, secs_ab = timed(lambda: o.minimax_tictactoe([" "] * 9, "X",
                                                   _stats=stats_ab))
    _, secs_naive = timed(lambda: o.minimax_tictactoe_naive(
        [" "] * 9, "X", _stats=stats_naive))
    board = o.c4_empty_board()
    stats_c4 = {}
    move, secs_c4 = timed(lambda: o.connect4_best_move(
        board, 1, depth=6, _stats=stats_c4))
    count, secs_q = timed(lambda: o.count_n_queens(12))
    puzzle = [[0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 3, 0, 8, 5],
              [0, 0, 1, 0, 2, 0, 0, 0, 0], [0, 0, 0, 5, 0, 7, 0, 0, 0],
              [0, 0, 4, 0, 0, 0, 1, 0, 0], [0, 9, 0, 0, 0, 0, 0, 0, 0],
              [5, 0, 0, 0, 0, 0, 0, 7, 3], [0, 0, 2, 0, 1, 0, 0, 0, 0],
              [0, 0, 0, 0, 4, 0, 0, 0, 9]]   # famously hard (AI Escargot-ish)
    solved, secs_s = timed(lambda: o.solve_sudoku(puzzle))
    lp, secs_lp = timed(lambda: o.simplex(
        [3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18]))
    return {
        "tictactoe_alpha_beta": {"nodes": stats_ab["nodes"],
                                 "seconds": round(secs_ab, 4)},
        "tictactoe_plain_minimax": {"nodes": stats_naive["nodes"],
                                    "seconds": round(secs_naive, 4)},
        "alpha_beta_node_reduction_x": round(
            stats_naive["nodes"] / max(1, stats_ab["nodes"]), 1),
        "connect4_depth6_first_move": {"column": move,
                                       "nodes": stats_c4["nodes"],
                                       "seconds": round(secs_c4, 4)},
        "n_queens_12_count": {"count": count, "seconds": round(secs_q, 4)},
        "sudoku_hard": {"solved": solved is not None
                        and o.valid_sudoku(solved),
                        "seconds": round(secs_s, 4)},
        "simplex_textbook": {"objective": lp.objective, "x": lp.x,
                             "seconds": round(secs_lp, 4)},
    }


def main():
    results = {
        "module": "8/8 optimization",
        "note": "All values measured at run time; seeded instances.",
        "continuous": bench_continuous(),
        "tsp": bench_tsp(),
        "knapsack": bench_knapsack(),
        "subset_sum": bench_subset_sum(),
        "games_and_backtracking": bench_games_and_backtracking(),
    }
    path = os.path.join(HERE, "results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))
    print(f"\nWrote {path}")
    return results


if __name__ == "__main__":
    main()
