"""
Property tests: every DP checked against an independent brute force on
small seeded-random inputs, plus witness validation (the reconstructed
solution really achieves the claimed optimum) and known-value cases.

Run:  python3 -m pytest test_dp.py -q     (or plain: python3 test_dp.py)
No third-party dependency: plain asserts, pytest-compatible naming.
"""

import itertools
import math
import random
import string
from collections import deque

import dp

RNG = random.Random(20261218)
TRIALS = 80


# ---------------------------------------------------------------- brute force

def brute_knapsack_01(w, v, cap):
    best = 0
    for mask in range(1 << len(w)):
        tw = sum(w[i] for i in range(len(w)) if mask >> i & 1)
        tv = sum(v[i] for i in range(len(w)) if mask >> i & 1)
        if tw <= cap:
            best = max(best, tv)
    return best


def brute_knapsack_unbounded(w, v, cap):
    # enumerate copy-count vectors (bounded by cap // w_i each)
    best = 0
    ranges = [range(cap // wi + 1) if wi else range(1) for wi in w]
    for ks in itertools.product(*ranges):
        if sum(k * wi for k, wi in zip(ks, w)) <= cap:
            best = max(best, sum(k * vi for k, vi in zip(ks, v)))
    return best


def brute_knapsack_bounded(w, v, counts, cap):
    best = 0
    for ks in itertools.product(*[range(k + 1) for k in counts]):
        if sum(k * wi for k, wi in zip(ks, w)) <= cap:
            best = max(best, sum(k * vi for k, vi in zip(ks, v)))
    return best


def brute_lcs(a, b):
    best = 0
    for mask in range(1 << len(a)):
        sub = [a[i] for i in range(len(a)) if mask >> i & 1]
        it = iter(b)
        if all(any(x == y for y in it) for x in sub):
            best = max(best, len(sub))
    return best


def brute_lis(seq):
    best = 0
    for mask in range(1 << len(seq)):
        sub = [seq[i] for i in range(len(seq)) if mask >> i & 1]
        if all(sub[i] < sub[i + 1] for i in range(len(sub) - 1)):
            best = max(best, len(sub))
    return best


def brute_edit(a, b):
    # BFS over strings is exponential; use naive recursion (no memo)
    def rec(i, j):
        if i == len(a):
            return len(b) - j
        if j == len(b):
            return len(a) - i
        if a[i] == b[j]:
            return rec(i + 1, j + 1)
        return 1 + min(rec(i + 1, j), rec(i, j + 1), rec(i + 1, j + 1))
    return rec(0, 0)


def brute_coin_min(coins, amount):
    seen, frontier, steps = {0}, {0}, 0
    while frontier:
        if amount in frontier:
            return steps
        frontier = {x + c for x in frontier for c in coins
                    if x + c <= amount} - seen
        seen |= frontier
        steps += 1
    return math.inf


def brute_coin_count(coins, amount):
    count = 0
    def rec(i, rest):
        nonlocal count
        if rest == 0:
            count += 1
            return
        if i == len(coins):
            return
        k = 0
        while k * coins[i] <= rest:
            rec(i + 1, rest - k * coins[i])
            k += 1
    rec(0, amount)
    return count


def brute_matrix_chain(dims):
    def rec(i, j):
        if i == j:
            return 0
        return min(rec(i, k) + rec(k + 1, j)
                   + dims[i] * dims[k + 1] * dims[j + 1]
                   for k in range(i, j))
    return rec(0, len(dims) - 2)


def brute_rod(prices, n):
    if n == 0:
        return 0
    return max(prices[l - 1] + brute_rod(prices, n - l)
               for l in range(1, n + 1))


def brute_subset(nums, target):
    return any(sum(nums[i] for i in range(len(nums)) if mask >> i & 1) == target
               for mask in range(1 << len(nums)))


def brute_tsp(dist):
    n = len(dist)
    return min(sum(dist[p[i]][p[i + 1]] for i in range(n - 1)) + dist[p[-1]][0]
               for p in itertools.permutations(range(n)) if p[0] == 0)


def brute_floyd(dist):
    # repeated Dijkstra from every source (non-negative test graphs)
    import heapq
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
                if dist[u][v] < math.inf and du + dist[u][v] < d[v]:
                    d[v] = du + dist[u][v]
                    heapq.heappush(pq, (d[v], v))
        out.append(d)
    return out


def brute_tree_diameter(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    best = 0
    for s in range(n):
        dist = [-1] * n
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    q.append(v)
        best = max(best, max(dist))
    return best


def brute_independent(n, edges, w):
    best = 0
    for mask in range(1 << n):
        chosen = {i for i in range(n) if mask >> i & 1}
        if any(u in chosen and v in chosen for u, v in edges):
            continue
        best = max(best, sum(w[i] for i in chosen))
    return best


def brute_assignment(cost):
    n = len(cost)
    return min(sum(cost[i][p[i]] for i in range(n))
               for p in itertools.permutations(range(n)))


def random_tree(n, rng):
    # Prufer sequence -> uniform random labelled tree
    if n == 1:
        return []
    prufer = [rng.randrange(n) for _ in range(n - 2)] if n > 2 else []
    degree = [1] * n
    for x in prufer:
        degree[x] += 1
    import heapq
    leaves = [i for i in range(n) if degree[i] == 1]
    heapq.heapify(leaves)
    edges = []
    deg = degree[:]
    for x in prufer:
        leaf = heapq.heappop(leaves)
        edges.append((leaf, x))
        deg[leaf] -= 1
        deg[x] -= 1
        if deg[x] == 1:
            heapq.heappush(leaves, x)
    l1, l2 = heapq.heappop(leaves), heapq.heappop(leaves)
    edges.append((l1, l2))
    return edges


def is_subsequence(sub, seq):
    it = iter(seq)
    return all(any(x == y for y in it) for x in sub)


# --------------------------------------------------------------------- tests

def test_knapsack_01_vs_brute():
    for _ in range(TRIALS):
        n = RNG.randint(0, 11)
        w = [RNG.randint(0, 10) for _ in range(n)]
        v = [RNG.randint(0, 20) for _ in range(n)]
        cap = RNG.randint(0, 25)
        best, chosen = dp.knapsack_01(w, v, cap)
        assert best == brute_knapsack_01(w, v, cap), (w, v, cap)
        assert sum(w[i] for i in chosen) <= cap
        assert sum(v[i] for i in chosen) == best
        assert len(set(chosen)) == len(chosen)


def test_knapsack_unbounded_vs_brute():
    for _ in range(120):
        n = RNG.randint(1, 4)
        w = [RNG.randint(2, 8) for _ in range(n)]
        v = [RNG.randint(0, 15) for _ in range(n)]
        cap = RNG.randint(0, 16)
        best, counts = dp.knapsack_unbounded(w, v, cap)
        assert best == brute_knapsack_unbounded(w, v, cap), (w, v, cap)
        assert sum(c * wi for c, wi in zip(counts, w)) <= cap
        assert sum(c * vi for c, vi in zip(counts, v)) == best


def test_knapsack_bounded_vs_brute():
    for _ in range(100):
        n = RNG.randint(0, 5)
        w = [RNG.randint(1, 8) for _ in range(n)]
        v = [RNG.randint(0, 15) for _ in range(n)]
        counts = [RNG.randint(0, 3) for _ in range(n)]
        cap = RNG.randint(0, 25)
        best, taken = dp.knapsack_bounded(w, v, counts, cap)
        assert best == brute_knapsack_bounded(w, v, counts, cap)
        assert all(t <= c for t, c in zip(taken, counts))
        assert sum(t * wi for t, wi in zip(taken, w)) <= cap
        assert sum(t * vi for t, vi in zip(taken, v)) == best


def test_lcs_vs_brute():
    for _ in range(TRIALS):
        a = "".join(RNG.choice("abc") for _ in range(RNG.randint(0, 9)))
        b = "".join(RNG.choice("abc") for _ in range(RNG.randint(0, 9)))
        length, sub = dp.lcs(a, b)
        assert length == brute_lcs(a, b) == len(sub), (a, b, sub)
        assert is_subsequence(sub, a) and is_subsequence(sub, b)


def test_lis_vs_brute_and_quadratic():
    for _ in range(TRIALS):
        seq = [RNG.randint(0, 15) for _ in range(RNG.randint(0, 10))]
        length, sub = dp.lis(seq)
        assert length == brute_lis(seq) == dp.lis_quadratic(seq)[0]
        assert len(sub) == length
        assert all(sub[i] < sub[i + 1] for i in range(len(sub) - 1))
        assert is_subsequence(sub, seq)
    # larger: O(n log n) agrees with O(n^2) DP
    for _ in range(20):
        seq = [RNG.randint(0, 1000) for _ in range(150)]
        assert dp.lis(seq)[0] == dp.lis_quadratic(seq)[0]


def test_edit_distance_vs_brute():
    for _ in range(100):
        a = "".join(RNG.choice("abc") for _ in range(RNG.randint(0, 7)))
        b = "".join(RNG.choice("abc") for _ in range(RNG.randint(0, 7)))
        dist, ops = dp.edit_distance(a, b)
        assert dist == brute_edit(a, b), (a, b)
        # applying ops to a yields b, cost == dist
        out, cost = [], 0
        for op, x, y in ops:
            if op == "keep":
                assert x == y
                out.append(y)
            elif op == "sub":
                out.append(y); cost += 1
            elif op == "ins":
                out.append(y); cost += 1
            else:
                cost += 1
        assert "".join(out) == b and cost == dist
        assert dp.edit_distance(b, a)[0] == dist      # symmetry


def test_coin_change_vs_brute():
    for _ in range(100):
        coins = sorted(RNG.sample(range(1, 12), RNG.randint(1, 4)))
        amount = RNG.randint(0, 30)
        count, used = dp.coin_change_min(coins, amount)
        assert count == brute_coin_min(coins, amount), (coins, amount)
        if count != math.inf:
            assert sum(used) == amount and len(used) == count
        assert dp.coin_change_count(coins, amount) == \
            brute_coin_count(coins, amount)


def test_matrix_chain_and_rod_vs_brute():
    for _ in range(80):
        dims = [RNG.randint(1, 30) for _ in range(RNG.randint(2, 8))]
        cost, paren = dp.matrix_chain(dims)
        assert cost == brute_matrix_chain(dims), dims
        assert paren.count("A") == len(dims) - 1
    for _ in range(80):
        prices = [RNG.randint(0, 20) for _ in range(RNG.randint(1, 9))]
        n = RNG.randint(0, len(prices))
        rev, pieces = dp.rod_cutting(prices, n)
        assert rev == brute_rod(prices, n)
        assert sum(pieces) == n
        assert sum(prices[p - 1] for p in pieces) == rev


def test_subset_partition_vs_brute():
    for _ in range(TRIALS):
        nums = [RNG.randint(0, 15) for _ in range(RNG.randint(0, 10))]
        target = RNG.randint(0, 40)
        ok, idx = dp.subset_sum(nums, target)
        assert ok == brute_subset(nums, target), (nums, target)
        if ok:
            assert sum(nums[i] for i in idx) == target
        ok2, a, b = dp.partition(nums)
        if ok2:
            assert sum(nums[i] for i in a) == sum(nums[i] for i in b)
            assert sorted(a + b) == list(range(len(nums)))
        else:
            assert not (sum(nums) % 2 == 0
                        and brute_subset(nums, sum(nums) // 2))
        diff, a, b = dp.partition_min_difference(nums)
        brute = min(abs(sum(nums) - 2 * sum(nums[i] for i in range(len(nums))
                                            if mask >> i & 1))
                    for mask in range(1 << len(nums)))
        assert diff == brute
        assert abs(sum(nums[i] for i in a) - sum(nums[i] for i in b)) == diff


def test_tsp_vs_brute():
    for _ in range(40):
        n = RNG.randint(2, 7)
        dist = [[0 if i == j else RNG.randint(1, 50) for j in range(n)]
                for i in range(n)]
        cost, tour = dp.tsp_held_karp(dist)
        assert cost == brute_tsp(dist), dist
        assert tour[0] == tour[-1] == 0
        assert sorted(tour[:-1]) == list(range(n))
        assert sum(dist[tour[i]][tour[i + 1]] for i in range(n)) == cost


def test_floyd_vs_dijkstra():
    for _ in range(30):
        n = RNG.randint(1, 9)
        dist = [[0 if i == j else (RNG.randint(1, 20)
                                   if RNG.random() < 0.6 else math.inf)
                 for j in range(n)] for i in range(n)]
        d, nxt = dp.floyd_warshall(dist)
        assert d == brute_floyd(dist)
        for i in range(n):
            for j in range(n):
                path = dp.floyd_path(nxt, i, j)
                if d[i][j] == math.inf:
                    assert path == [] or i == j
                else:
                    assert path[0] == i and path[-1] == j
                    assert sum(dist[path[k]][path[k + 1]]
                               for k in range(len(path) - 1)) == d[i][j]


def test_digit_dp_vs_brute():
    digit_sums = [sum(map(int, str(x))) for x in range(2001)]
    for _ in range(60):
        n = RNG.randint(0, 2000)
        target = RNG.randint(0, 20)
        brute = sum(1 for x in range(n + 1) if digit_sums[x] == target)
        assert dp.count_digit_sum(n, target) == brute, (n, target)
        mod = RNG.randint(1, 17); res = RNG.randrange(mod)
        brute = sum(1 for x in range(n + 1) if x % mod == res)
        assert dp.count_digit_mod(n, mod, res) == brute
        brute = sum(1 for x in range(n + 1)
                    if x % mod == res and digit_sums[x] % 3 == 0)
        assert dp.count_digit_mod(n, mod, res, digit_sum_mod=3) == brute
    # huge n: DP is instant, brute force impossible; sanity identity --
    # counts over all targets partition [0, n]
    n = 10**18
    assert sum(dp.count_digit_sum(n, t) for t in range(0, 9 * 19)) == n + 1


def test_tree_dp_vs_brute():
    for _ in range(80):
        n = RNG.randint(1, 10)
        edges = random_tree(n, RNG)
        diam, path = dp.tree_diameter(n, edges)
        assert diam == brute_tree_diameter(n, edges), (n, edges)
        assert len(path) - 1 == diam
        edge_set = {frozenset(e) for e in edges}
        assert all(frozenset((path[i], path[i + 1])) in edge_set
                   for i in range(len(path) - 1))
        w = [RNG.randint(0, 10) for _ in range(n)]
        best, chosen = dp.tree_independent_set(n, edges, w)
        assert best == brute_independent(n, edges, w)
        assert sum(w[i] for i in chosen) == best
        assert not any(u in chosen and v in chosen for u, v in edges)


def test_assignment_vs_brute():
    for _ in range(30):
        n = RNG.randint(1, 7)
        cost = [[RNG.randint(0, 50) for _ in range(n)] for _ in range(n)]
        best, assignment = dp.assignment_bitmask(cost)
        assert best == brute_assignment(cost)
        assert sorted(assignment) == list(range(n))
        assert sum(cost[i][assignment[i]] for i in range(n)) == best


def test_probability_dp():
    # dice vs brute enumeration
    for n_dice in range(0, 5):
        dist = dp.dice_sum_distribution(n_dice)
        assert abs(sum(dist) - 1.0) < 1e-12
        counts = {}
        for roll in itertools.product(range(1, 7), repeat=n_dice):
            counts[sum(roll)] = counts.get(sum(roll), 0) + 1
        for s, c in counts.items():
            assert abs(dist[s] - c / 6**n_dice) < 1e-12
    # coin flips vs binomial closed form
    for n in range(0, 15):
        for p in (0.5, 0.3, 0.9):
            dist = dp.coin_heads_distribution(n, p)
            for k in range(n + 1):
                exact = math.comb(n, k) * p**k * (1 - p)**(n - k)
                assert abs(dist[k] - exact) < 1e-12
    # gambler's ruin vs closed form
    for start, target, p in [(5, 10, 0.5), (3, 10, 0.6), (8, 10, 0.4),
                              (1, 20, 0.55)]:
        got = dp.gamblers_ruin_probability(start, target, p)
        if p == 0.5:
            exact = start / target
        else:
            r = (1 - p) / p
            exact = (1 - r**start) / (1 - r**target)
        assert abs(got - exact) < 1e-9, (start, target, p, got, exact)


def test_kadane_variants_vs_brute():
    for _ in range(TRIALS):
        nums = [RNG.randint(-9, 9) for _ in range(RNG.randint(1, 11))]
        n = len(nums)
        subs = [(sum(nums[i:j]), i, j) for i in range(n)
                for j in range(i + 1, n + 1)]
        best, lo, hi = dp.kadane_max(nums)
        assert best == max(s for s, _, _ in subs) == sum(nums[lo:hi])
        worst, lo, hi = dp.kadane_min(nums)
        assert worst == min(s for s, _, _ in subs) == sum(nums[lo:hi])
        # circular brute
        circ = max(sum(nums[(i + k) % n] for k in range(length))
                   for i in range(n) for length in range(1, n + 1))
        got, lo, hi = dp.max_circular_subarray(nums)
        assert got == circ, (nums, got, circ)
        assert sum(nums[k % n] for k in range(lo, hi)) == got
        # product brute
        prods = []
        for i in range(n):
            p = 1
            for j in range(i, n):
                p *= nums[j]
                prods.append(p)
        got, lo, hi = dp.max_product_subarray(nums)
        assert got == max(prods)
        p = 1
        for x in nums[lo:hi]:
            p *= x
        assert p == got


def test_palindromes_vs_brute():
    for _ in range(TRIALS):
        s = "".join(RNG.choice("ab") for _ in range(RNG.randint(0, 10)))
        subs = [s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1)]
        pals = [t for t in subs if t == t[::-1]]
        length, sub, start = dp.longest_palindromic_substring_dp(s)
        assert length == max((len(t) for t in pals), default=0)
        assert sub == sub[::-1] and s[start:start + length] == sub
        assert dp.count_palindromic_substrings_dp(s) == len(pals)
        m_len, m_sub, m_start = dp.manacher_longest_palindrome(s)
        assert m_len == length and s[m_start:m_start + m_len] == m_sub
        # LPS vs subsequence brute
        best = 0
        for mask in range(1 << len(s)):
            t = "".join(s[i] for i in range(len(s)) if mask >> i & 1)
            if t == t[::-1]:
                best = max(best, len(t))
        lps_len, lps = dp.longest_palindromic_subsequence(s)
        assert lps_len == best == len(lps)
        assert lps == lps[::-1] and is_subsequence(lps, s)


def test_known_values_and_edges():
    assert dp.knapsack_01([], [], 10) == (0, [])
    assert dp.lcs("abc", "") == (0, "")
    assert dp.lis([]) == (0, [])
    assert dp.lis([5, 4, 3]) == (1, [5])
    assert dp.edit_distance("kitten", "sitting")[0] == 3
    assert dp.coin_change_min([2], 3)[0] == math.inf
    assert dp.coin_change_count([1, 2, 5], 5) == 4
    assert dp.matrix_chain([40, 20, 30, 10, 30])[0] == 26000
    assert dp.partition([1, 2, 3, 4])[0] is True
    assert dp.tsp_held_karp([[0]]) == (0, [0, 0])
    assert dp.count_digit_sum(0, 0) == 1
    assert dp.kadane_max([-5, -1, -3]) == (-1, 1, 2)
    assert dp.max_circular_subarray([-3, -2, -3])[0] == -2
    assert dp.longest_palindromic_substring_dp("") == (0, "", 0)
    # validation
    for bad in (lambda: dp.knapsack_01([-1], [1], 5),
                lambda: dp.knapsack_unbounded([0], [5], 5),
                lambda: dp.coin_change_min([0], 5),
                lambda: dp.tree_diameter(3, [(0, 1)]),
                lambda: dp.assignment_bitmask([[1, 2]]),
                lambda: dp.kadane_max([])):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\n{len(tests)} test groups passed "
          f"(seeded random property tests vs brute force).")
