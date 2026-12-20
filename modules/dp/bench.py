"""
Benchmarks: DP implementations vs naive recursion / brute-force baselines.

Method
------
For each problem we time (best of repeats, ``time.perf_counter``):
  * the naive baseline on a *small* input (the largest it survives),
  * the DP on that same small input  -> honest same-input speedup,
  * the DP on a *large* input the baseline could never finish.
Results are printed as a table and written to ``results.json`` next to
this file.  Inputs are seeded-random, so runs are comparable.

Run:  python3 bench.py
"""

import heapq
import itertools
import json
import math
import random
import time
from pathlib import Path

import dp

RNG = random.Random(42)


def timeit(fn, repeats=1):
    """Best-of-repeats wall time in seconds; returns (seconds, result)."""
    best, result = math.inf, None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    return best, result


# ------------------------------------------------------------ naive baselines

def naive_knapsack(w, v, cap, i=0):
    if i == len(w) or cap == 0:
        return 0
    skip = naive_knapsack(w, v, cap, i + 1)
    if w[i] > cap:
        return skip
    return max(skip, v[i] + naive_knapsack(w, v, cap - w[i], i + 1))


def naive_lcs(a, b, i=0, j=0):
    if i == len(a) or j == len(b):
        return 0
    if a[i] == b[j]:
        return 1 + naive_lcs(a, b, i + 1, j + 1)
    return max(naive_lcs(a, b, i + 1, j), naive_lcs(a, b, i, j + 1))


def naive_edit(a, b, i=0, j=0):
    if i == len(a):
        return len(b) - j
    if j == len(b):
        return len(a) - i
    if a[i] == b[j]:
        return naive_edit(a, b, i + 1, j + 1)
    return 1 + min(naive_edit(a, b, i + 1, j),
                   naive_edit(a, b, i, j + 1),
                   naive_edit(a, b, i + 1, j + 1))


def naive_coin_min(coins, amount):
    if amount == 0:
        return 0
    return 1 + min((naive_coin_min(coins, amount - c)
                    for c in coins if c <= amount), default=math.inf)


def naive_matrix_chain(dims, i, j):
    if i == j:
        return 0
    return min(naive_matrix_chain(dims, i, k)
               + naive_matrix_chain(dims, k + 1, j)
               + dims[i] * dims[k + 1] * dims[j + 1]
               for k in range(i, j))


def naive_rod(prices, n):
    if n == 0:
        return 0
    return max(prices[l - 1] + naive_rod(prices, n - l)
               for l in range(1, n + 1))


def brute_tsp(dist):
    n = len(dist)
    return min(sum(dist[p[i]][p[i + 1]] for i in range(n - 1)) + dist[p[-1]][0]
               for p in itertools.permutations(range(1, n))
               for p in [(0,) + p])


def brute_assignment(cost):
    n = len(cost)
    return min(sum(cost[i][p[i]] for i in range(n))
               for p in itertools.permutations(range(n)))


def brute_kadane(nums):
    prefix = [0]
    for x in nums:
        prefix.append(prefix[-1] + x)
    return max(prefix[j] - prefix[i] for i in range(len(nums))
               for j in range(i + 1, len(nums) + 1))


def brute_digit_sum_count(n, target):
    return sum(1 for x in range(n + 1) if sum(map(int, str(x))) == target)


def repeated_dijkstra(dist):
    n, out = len(dist), []
    for s in range(n):
        d = [math.inf] * n
        d[s] = 0
        pq = [(0, s)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > d[u]:
                continue
            for v in range(n):
                if du + dist[u][v] < d[v]:
                    d[v] = du + dist[u][v]
                    heapq.heappush(pq, (d[v], v))
        out.append(d)
    return out


# ------------------------------------------------------------------- cases

def case(name, small_desc, baseline_fn, dp_small_fn, large_desc, dp_large_fn,
         baseline_repeats=1, dp_small_repeats=20):
    t_base, r_base = timeit(baseline_fn, baseline_repeats)
    t_small, r_small = timeit(dp_small_fn, dp_small_repeats)
    t_large, r_large = timeit(dp_large_fn, 1)
    # sanity: DP and baseline agree on the small input (first element if
    # the DP returns a (value, witness) pair)
    dp_value = r_small[0] if isinstance(r_small, tuple) else r_small
    agree = (dp_value == r_base) or (
        isinstance(dp_value, float) and isinstance(r_base, float)
        and abs(dp_value - r_base) < 1e-9)
    row = {
        "problem": name,
        "small_input": small_desc,
        "baseline_seconds": round(t_base, 6),
        "dp_small_seconds": round(t_small, 6),
        "speedup_same_input": round(t_base / t_small, 1) if t_small else None,
        "large_input": large_desc,
        "dp_large_seconds": round(t_large, 6),
        "agree_on_small": bool(agree),
    }
    print(f"{name:22s} small={small_desc:28s} base={t_base:8.4f}s "
          f"dp={t_small:8.5f}s speedup={row['speedup_same_input']:>10}x | "
          f"large={large_desc:28s} dp={t_large:7.4f}s agree={agree}")
    return row


def main():
    rows = []

    # knapsack 0/1: naive 2^n vs O(n*C)
    w = [RNG.randint(1, 20) for _ in range(20)]
    v = [RNG.randint(1, 50) for _ in range(20)]
    w_big = [RNG.randint(1, 100) for _ in range(150)]
    v_big = [RNG.randint(1, 100) for _ in range(150)]
    rows.append(case(
        "knapsack_01", "n=20, C=100",
        lambda: naive_knapsack(w, v, 100),
        lambda: dp.knapsack_01(w, v, 100),
        "n=150, C=8000",
        lambda: dp.knapsack_01(w_big, v_big, 8_000)))

    # LCS / edit distance: exponential recursion vs O(n*m) table
    a = "".join(RNG.choice("abcd") for _ in range(12))
    b = "".join(RNG.choice("abcd") for _ in range(12))
    a_big = "".join(RNG.choice("abcd") for _ in range(400))
    b_big = "".join(RNG.choice("abcd") for _ in range(400))
    rows.append(case(
        "lcs", "|a|=|b|=12",
        lambda: naive_lcs(a, b), lambda: dp.lcs(a, b),
        "|a|=|b|=600", lambda: dp.lcs(a_big, b_big)))
    a2, b2 = a[:10], b[:10]
    a2_big = "".join(RNG.choice("abcd") for _ in range(400))
    b2_big = "".join(RNG.choice("abcd") for _ in range(400))
    rows.append(case(
        "edit_distance", "|a|=|b|=10",
        lambda: naive_edit(a2, b2), lambda: dp.edit_distance(a2, b2),
        "|a|=|b|=400", lambda: dp.edit_distance(a2_big, b2_big)))

    # LIS: O(n^2) DP baseline vs O(n log n) patience
    seq = [RNG.randint(0, 8_000) for _ in range(2_500)]
    seq_big = [RNG.randint(0, 10**9) for _ in range(200_000)]
    rows.append(case(
        "lis", "n=2500 (O(n^2) DP)",
        lambda: dp.lis_quadratic(seq)[0], lambda: dp.lis(seq),
        "n=200000", lambda: dp.lis(seq_big),
        baseline_repeats=1, dp_small_repeats=5))

    # coin change: naive recursion vs O(amount*coins)
    rows.append(case(
        "coin_change_min", "amount=24, coins=[1,3,4]",
        lambda: naive_coin_min([1, 3, 4], 24),
        lambda: dp.coin_change_min([1, 3, 4], 24),
        "amount=100000",
        lambda: dp.coin_change_min([1, 3, 4, 7, 11], 100_000)))

    # matrix chain / rod cutting
    dims = [RNG.randint(5, 50) for _ in range(12)]
    dims_big = [RNG.randint(5, 100) for _ in range(121)]
    rows.append(case(
        "matrix_chain", "n=11 matrices",
        lambda: naive_matrix_chain(dims, 0, 10),
        lambda: dp.matrix_chain(dims),
        "n=120 matrices", lambda: dp.matrix_chain(dims_big)))
    prices = [RNG.randint(1, 30) for _ in range(18)]
    prices_big = [RNG.randint(1, 100) for _ in range(1_500)]
    rows.append(case(
        "rod_cutting", "n=18",
        lambda: naive_rod(prices, 18), lambda: dp.rod_cutting(prices),
        "n=1500", lambda: dp.rod_cutting(prices_big)))

    # TSP Held-Karp vs permutations; assignment bitmask vs permutations
    def rand_dist(n):
        return [[0 if i == j else RNG.randint(1, 100) for j in range(n)]
                for i in range(n)]
    d9, d14 = rand_dist(8), rand_dist(13)
    rows.append(case(
        "tsp_held_karp", "n=8 cities",
        lambda: brute_tsp(d9), lambda: dp.tsp_held_karp(d9),
        "n=13 cities", lambda: dp.tsp_held_karp(d14)))
    c8 = [[RNG.randint(1, 100) for _ in range(7)] for _ in range(7)]
    c16 = [[RNG.randint(1, 100) for _ in range(15)] for _ in range(15)]
    rows.append(case(
        "assignment_bitmask", "n=7",
        lambda: brute_assignment(c8), lambda: dp.assignment_bitmask(c8),
        "n=15", lambda: dp.assignment_bitmask(c16)))

    # Floyd-Warshall vs repeated Dijkstra (dense graph: Floyd's home turf)
    d120 = rand_dist(100)
    d200 = rand_dist(160)
    rows.append(case(
        "floyd_warshall", "n=100 dense",
        lambda: repeated_dijkstra(d120)[0][1],
        lambda: (dp.floyd_warshall(d120)[0][0][1],),
        "n=160 dense", lambda: dp.floyd_warshall(d200),
        baseline_repeats=1, dp_small_repeats=1))

    # digit DP vs counting by enumeration
    rows.append(case(
        "digit_dp", "n=100000, digit-sum=27",
        lambda: brute_digit_sum_count(100_000, 27),
        lambda: (dp.count_digit_sum(100_000, 27),),
        "n=10^18, digit-sum=81",
        lambda: dp.count_digit_sum(10**18, 81),
        dp_small_repeats=5))

    # Kadane vs O(n^2) subarray enumeration
    nums = [RNG.randint(-50, 50) for _ in range(1_000)]
    nums_big = [RNG.randint(-50, 50) for _ in range(1_000_000)]
    rows.append(case(
        "kadane_max", "n=1000",
        lambda: brute_kadane(nums), lambda: dp.kadane_max(nums),
        "n=1000000", lambda: dp.kadane_max(nums_big),
        dp_small_repeats=5))

    # palindromes: O(n^2) interval DP vs Manacher O(n)
    s = "".join(RNG.choice("ab") for _ in range(400))
    s_big = "".join(RNG.choice("ab") for _ in range(100_000))
    rows.append(case(
        "longest_palindrome", "n=400 (interval DP)",
        lambda: dp.longest_palindromic_substring_dp(s)[0],
        lambda: dp.manacher_longest_palindrome(s),
        "n=100000 (Manacher)",
        lambda: dp.manacher_longest_palindrome(s_big),
        baseline_repeats=1, dp_small_repeats=5))

    # tree diameter DP on a long path vs all-pairs BFS intuition (small)
    n_small = 300
    edges_small = [(i, i + 1) for i in range(n_small - 1)]
    n_big = 100_000
    edges_big = [(i, i + 1) for i in range(n_big - 1)]
    def bfs_all_pairs_diameter(n, edges):
        from collections import deque
        adj = [[] for _ in range(n)]
        for u, v in edges:
            adj[u].append(v); adj[v].append(u)
        best = 0
        for src in range(n):
            dist = [-1] * n; dist[src] = 0; q = deque([src])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1; q.append(v)
            best = max(best, max(dist))
        return best
    rows.append(case(
        "tree_diameter", "path n=300 (all-pairs BFS)",
        lambda: bfs_all_pairs_diameter(n_small, edges_small),
        lambda: dp.tree_diameter(n_small, edges_small),
        "path n=100000", lambda: dp.tree_diameter(n_big, edges_big),
        baseline_repeats=3, dp_small_repeats=3))

    out = {
        "benchmark": "dp module vs naive recursion / brute force",
        "seed": 42,
        "note": "baseline and dp_small timed on the SAME small input; "
                "dp_large is an input the baseline cannot finish",
        "cases": rows,
        "all_agree_on_small": all(r["agree_on_small"] for r in rows),
    }
    path = Path(__file__).with_name("results.json")
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}  (all_agree_on_small={out['all_agree_on_small']})")


if __name__ == "__main__":
    main()
