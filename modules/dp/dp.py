"""
Dynamic Programming encyclopedia -- from scratch, Python standard library only.

Module 3/8 of the Algorithms Encyclopedia.

Design notes
------------
Every public function below:

* states its recurrence in its docstring (the *proof sketch*: optimal
  substructure + overlapping subproblems => the recurrence is correct by
  induction on the size of the subproblem),
* states time / space complexity and *why* (number of states x cost per
  state),
* returns not only the optimal value but a reconstructed witness
  (chosen items, subsequence, tour, cuts, ...) whenever one exists,
* validates its inputs and raises ``ValueError`` on nonsense instead of
  silently returning a wrong optimum.

Conventions: indices are 0-based; ``INF = float('inf')`` marks unreachable
states; capacities / weights / coin denominations are non-negative ints
(the pseudo-polynomial algorithms are polynomial in the *numeric value*
of the capacity, exponential in its bit-length -- that distinction is
called out where it matters).

Contents
--------
Knapsack family      : knapsack_01, knapsack_unbounded, knapsack_bounded
Sequences            : lcs, lis (O(n log n)), edit_distance
Coin / cutting       : coin_change_min, coin_change_count, rod_cutting
Subset family        : subset_sum, partition, partition_min_difference
Ordering             : matrix_chain
Graph DP             : tsp_held_karp, floyd_warshall (+ path rebuild)
Digit DP             : count_digit_sum, count_digit_mod
Tree DP              : tree_diameter, tree_independent_set
Bitmask DP           : assignment_bitmask
Probability DP       : dice_sum_distribution, prob_dice_sum,
                       coin_heads_distribution, gamblers_ruin_probability
Kadane variants      : kadane_max, kadane_min, max_circular_subarray,
                       max_product_subarray
Palindromes          : longest_palindromic_substring_dp,
                       count_palindromic_substrings_dp,
                       longest_palindromic_subsequence,
                       manacher_longest_palindrome (O(n) neighbour)
"""

from __future__ import annotations

import bisect
from functools import lru_cache
from math import inf, isinf
from typing import Hashable, List, Optional, Sequence, Tuple

__all__ = [
    "knapsack_01", "knapsack_01_table", "knapsack_unbounded",
    "knapsack_bounded", "lcs", "lcs_table", "lis", "lis_quadratic",
    "edit_distance", "edit_distance_table", "coin_change_min",
    "coin_change_count", "matrix_chain", "rod_cutting", "subset_sum",
    "partition", "partition_min_difference", "tsp_held_karp",
    "floyd_warshall", "floyd_path", "count_digit_sum", "count_digit_mod",
    "tree_diameter", "tree_independent_set", "assignment_bitmask",
    "dice_sum_distribution", "prob_dice_sum", "coin_heads_distribution",
    "gamblers_ruin_probability", "kadane_max", "kadane_min",
    "max_circular_subarray", "max_product_subarray",
    "longest_palindromic_substring_dp", "count_palindromic_substrings_dp",
    "longest_palindromic_subsequence", "manacher_longest_palindrome",
]


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------

def _check_nonneg_ints(name: str, xs: Sequence[int]) -> None:
    for x in xs:
        if not isinstance(x, int) or isinstance(x, bool) or x < 0:
            raise ValueError(f"{name} must contain non-negative ints, got {x!r}")


def _check_capacity(capacity: int) -> None:
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0:
        raise ValueError(f"capacity must be a non-negative int, got {capacity!r}")


def _check_same_len(*seqs: Sequence) -> int:
    n = len(seqs[0])
    if any(len(s) != n for s in seqs):
        raise ValueError("parallel sequences must have equal length")
    return n


# ---------------------------------------------------------------------------
# 1. Knapsack family
# ---------------------------------------------------------------------------

def knapsack_01_table(weights: Sequence[int], values: Sequence[int],
                      capacity: int) -> List[List[int]]:
    """Full DP table for 0/1 knapsack: ``table[i][c]`` = best value using
    some of the first ``i`` items within capacity ``c``.

    Recurrence (proof sketch): for item ``i-1`` an optimal solution either
    excludes it -- value ``table[i-1][c]`` -- or includes it, in which case
    the rest is optimal for capacity ``c - w`` among earlier items (else
    swapping in a better rest improves the whole: optimal substructure).
    Hence ``table[i][c] = max(table[i-1][c], table[i-1][c-w] + v)``.
    Induction on ``i`` gives correctness.

    Complexity: (n+1)(C+1) states, O(1) work each => O(n*C) time and
    space.  Pseudo-polynomial: C is a number, not an input length.
    """
    n = _check_same_len(weights, values)
    _check_nonneg_ints("weights", weights)
    _check_capacity(capacity)
    table = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v = weights[i - 1], values[i - 1]
        prev, row = table[i - 1], table[i]
        for c in range(capacity + 1):
            row[c] = prev[c]
            if w <= c and prev[c - w] + v > row[c]:
                row[c] = prev[c - w] + v
    return table


def knapsack_01(weights: Sequence[int], values: Sequence[int],
                capacity: int) -> Tuple[int, List[int]]:
    """0/1 knapsack: each item at most once.

    Returns ``(best_value, chosen_indices)`` (indices ascending).
    Same recurrence / complexity as :func:`knapsack_01_table`; the witness
    is recovered by walking the table backwards: item ``i-1`` was taken
    iff ``table[i][c] != table[i-1][c]``.  Keeping the full table costs
    O(n*C) space; a rolling row would give the value in O(C) space but
    could not reconstruct without extra bookkeeping.
    """
    table = knapsack_01_table(weights, values, capacity)
    chosen: List[int] = []
    c = capacity
    for i in range(len(weights), 0, -1):
        if table[i][c] != table[i - 1][c]:
            chosen.append(i - 1)
            c -= weights[i - 1]
    chosen.reverse()
    return table[len(weights)][capacity], chosen


def knapsack_unbounded(weights: Sequence[int], values: Sequence[int],
                       capacity: int) -> Tuple[int, List[int]]:
    """Unbounded knapsack: unlimited copies of each item.

    Recurrence: ``dp[c] = max over items with w<=c of dp[c-w] + v`` --
    an optimal fill of capacity ``c`` ends with some item, and what
    precedes it is optimal for the remaining capacity (cut-and-paste).
    Iterating ``c`` upwards means ``dp[c-w]`` may already use the same
    item again, which is exactly "unbounded".  (Iterating ``c`` downwards
    would give 0/1 with a rolling row.)

    Returns ``(best_value, counts)`` where ``counts[i]`` = copies taken.
    Complexity: O(n*C) time, O(C) space.  Zero-weight positive-value items
    would make the value infinite, so they are rejected.
    """
    n = _check_same_len(weights, values)
    _check_nonneg_ints("weights", weights)
    _check_capacity(capacity)
    for w, v in zip(weights, values):
        if w == 0 and v > 0:
            raise ValueError("zero-weight positive-value item => unbounded value")
    dp = [0] * (capacity + 1)
    last = [-1] * (capacity + 1)          # item used last to reach dp[c]
    for c in range(1, capacity + 1):
        for i in range(n):
            w, v = weights[i], values[i]
            if 0 < w <= c and dp[c - w] + v > dp[c]:
                dp[c] = dp[c - w] + v
                last[c] = i
    counts = [0] * n
    c = capacity
    # dp is non-decreasing; walk down from the best reachable capacity.
    while c > 0 and last[c] == -1:
        c -= 1
    while c > 0 and last[c] != -1:
        i = last[c]
        counts[i] += 1
        c -= weights[i]
    return dp[capacity], counts


def knapsack_bounded(weights: Sequence[int], values: Sequence[int],
                     counts: Sequence[int],
                     capacity: int) -> Tuple[int, List[int]]:
    """Bounded knapsack: at most ``counts[i]`` copies of item ``i``.

    Recurrence: ``table[i][c] = max over k=0..min(counts[i-1], c//w) of
    table[i-1][c - k*w] + k*v`` -- decide how many copies of item ``i-1``
    an optimal solution uses; the rest is optimal on earlier items.

    Returns ``(best_value, taken)``.  Complexity O(n*C*K) time where K is
    the largest count, O(n*C) space (choice table kept for reconstruction).
    Binary splitting (1,2,4,... bundles) reduces this to O(C * sum log
    counts) for the value; the direct form is kept here because it makes
    reconstruction trivial and the proof transparent.
    """
    n = _check_same_len(weights, values, counts)
    _check_nonneg_ints("weights", weights)
    _check_nonneg_ints("counts", counts)
    _check_capacity(capacity)
    for w, v, k in zip(weights, values, counts):
        if w == 0 and v > 0 and k > 0:
            # Free value: always take all copies; handled by caller logic
            # below via the k-loop (c - k*0 == c), which is well defined.
            pass
    table = [[0] * (capacity + 1) for _ in range(n + 1)]
    choice = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v, k_max = weights[i - 1], values[i - 1], counts[i - 1]
        for c in range(capacity + 1):
            best, best_k = table[i - 1][c], 0
            limit = k_max if w == 0 else min(k_max, c // w)
            for k in range(1, limit + 1):
                cand = table[i - 1][c - k * w] + k * v
                if cand > best:
                    best, best_k = cand, k
            table[i][c], choice[i][c] = best, best_k
    taken = [0] * n
    c = capacity
    for i in range(n, 0, -1):
        k = choice[i][c]
        taken[i - 1] = k
        c -= k * weights[i - 1]
    return table[n][capacity], taken


# ---------------------------------------------------------------------------
# 2. Sequences: LCS, LIS, edit distance
# ---------------------------------------------------------------------------

def lcs_table(a: Sequence[Hashable], b: Sequence[Hashable]) -> List[List[int]]:
    """``table[i][j]`` = LCS length of ``a[:i]`` and ``b[:j]``.

    Recurrence: if ``a[i-1] == b[j-1]`` some optimal common subsequence
    uses that match (exchange argument), so ``table[i][j] =
    table[i-1][j-1] + 1``; otherwise an optimal solution drops ``a[i-1]``
    or ``b[j-1]`` (or both), so ``table[i][j] = max(table[i-1][j],
    table[i][j-1])``.

    Complexity: O(|a|*|b|) states, O(1) each => O(|a|*|b|) time/space.
    """
    m, n = len(a), len(b)
    table = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ai, prev, row = a[i - 1], table[i - 1], table[i]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                row[j] = prev[j - 1] + 1
            else:
                row[j] = prev[j] if prev[j] >= row[j - 1] else row[j - 1]
    return table


def lcs(a, b):
    """Longest common subsequence.  Returns ``(length, subsequence)``;
    the subsequence has the same type as ``a`` for str/list/tuple inputs.
    Reconstruction walks the table from the bottom-right corner.
    Complexity O(|a|*|b|) time and space (see :func:`lcs_table`)."""
    table = lcs_table(a, b)
    i, j, out = len(a), len(b), []
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1]:
            out.append(a[i - 1])
            i -= 1
            j -= 1
        elif table[i - 1][j] >= table[i][j - 1]:
            i -= 1
        else:
            j -= 1
    out.reverse()
    if isinstance(a, str):
        return len(out), "".join(out)
    if isinstance(a, tuple):
        return len(out), tuple(out)
    return len(out), out


def lis(seq: Sequence[float]) -> Tuple[int, list]:
    """Longest *strictly* increasing subsequence in O(n log n).

    Patience / tails method: ``tails[k]`` = smallest possible last value
    of an increasing subsequence of length ``k+1`` seen so far.  ``tails``
    is strictly increasing (invariant: a longer subsequence ending in a
    value <= a shorter one's tail could be truncated/extended to
    contradict minimality), so the slot for ``x`` is found by binary
    search: ``pos = bisect_left(tails, x)``; replacing ``tails[pos]``
    with ``x`` keeps every length achievable with a tail no larger than
    before, hence never harms future extensions.  ``len(tails)`` at the
    end is the LIS length.

    Reconstruction needs care: ``tails`` itself is *not* a subsequence.
    We record for each element its predecessor (the element that was the
    tail of length ``pos`` when it was placed) and follow the chain back
    from the last element placed at the maximum length.  Predecessor
    values are < the element and occur earlier, so the chain is a genuine
    increasing subsequence of the claimed length.

    Complexity: n binary searches => O(n log n) time, O(n) space.
    """
    tails: List[float] = []        # tails[k] = min tail value, length k+1
    tail_idx: List[int] = []       # index in seq achieving tails[k]
    prev = [-1] * len(seq)         # predecessor index in the subsequence
    best_len, best_end = 0, -1
    for i, x in enumerate(seq):
        pos = bisect.bisect_left(tails, x)
        if pos == len(tails):
            tails.append(x)
            tail_idx.append(i)
        else:
            tails[pos] = x
            tail_idx[pos] = i
        prev[i] = tail_idx[pos - 1] if pos > 0 else -1
        if pos + 1 > best_len:
            best_len, best_end = pos + 1, i
    out = []
    i = best_end
    while i != -1:
        out.append(seq[i])
        i = prev[i]
    out.reverse()
    return best_len, out


def lis_quadratic(seq: Sequence[float]) -> Tuple[int, list]:
    """LIS by the textbook O(n^2) DP: ``dp[i] = 1 + max{dp[j] : j<i,
    seq[j] < seq[i]}`` (an optimal subsequence ending at ``i`` extends an
    optimal one ending at some earlier smaller element).  Kept as the
    transparent baseline that :func:`lis` is benchmarked / tested against.
    O(n^2) time, O(n) space."""
    n = len(seq)
    if n == 0:
        return 0, []
    dp = [1] * n
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if seq[j] < seq[i] and dp[j] + 1 > dp[i]:
                dp[i], prev[i] = dp[j] + 1, j
    end = max(range(n), key=lambda i: dp[i])
    out, i = [], end
    while i != -1:
        out.append(seq[i])
        i = prev[i]
    out.reverse()
    return dp[end], out


def edit_distance_table(a: Sequence, b: Sequence) -> List[List[int]]:
    """Levenshtein table: ``table[i][j]`` = min edits (insert / delete /
    substitute, unit cost) turning ``a[:i]`` into ``b[:j]``.

    Recurrence: consider the last operation.  Delete ``a[i-1]``:
    ``table[i-1][j]+1``; insert ``b[j-1]``: ``table[i][j-1]+1``; match or
    substitute: ``table[i-1][j-1] + (a[i-1] != b[j-1])``.  Every edit
    script ends with one of these, and the prefix before it must itself
    be optimal (else improve the whole script).  Base: ``table[i][0]=i``
    deletions, ``table[0][j]=j`` insertions.

    Complexity O(|a|*|b|) time and space.
    """
    m, n = len(a), len(b)
    table = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        table[i][0] = i
    for j in range(1, n + 1):
        table[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            table[i][j] = min(table[i - 1][j] + 1,        # delete
                              table[i][j - 1] + 1,        # insert
                              table[i - 1][j - 1] + cost)  # match/sub
    return table


def edit_distance(a, b) -> Tuple[int, List[Tuple[str, object, object]]]:
    """Levenshtein distance plus one optimal edit script.

    Returns ``(distance, ops)`` where ops are ``('keep', x, x)``,
    ``('sub', x, y)``, ``('del', x, None)``, ``('ins', None, y)`` in
    order; applying them to ``a`` yields ``b``.  Complexity O(|a|*|b|)."""
    table = edit_distance_table(a, b)
    i, j, ops = len(a), len(b), []
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if table[i][j] == table[i - 1][j - 1] + cost:
                ops.append(("keep" if cost == 0 else "sub",
                            a[i - 1], b[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and table[i][j] == table[i - 1][j] + 1:
            ops.append(("del", a[i - 1], None))
            i -= 1
        else:  # must be an insertion
            ops.append(("ins", None, b[j - 1]))
            j -= 1
    ops.reverse()
    return table[len(a)][len(b)], ops


# ---------------------------------------------------------------------------
# 3. Coin change, rod cutting, matrix chain
# ---------------------------------------------------------------------------

def coin_change_min(coins: Sequence[int], amount: int):
    """Fewest coins (unlimited supply) summing to ``amount``.

    Recurrence: ``dp[x] = 1 + min{dp[x-c] : c in coins, c <= x}`` -- an
    optimal solution for ``x`` uses some last coin ``c`` and is optimal
    for ``x-c``.  ``dp[0]=0``; unreachable amounts stay ``inf``.

    Returns ``(count, coins_used)`` or ``(inf, [])`` if impossible.
    Complexity O(amount * |coins|) time, O(amount) space
    (pseudo-polynomial in amount).  Note greedy is *not* optimal in
    general (coins {1,3,4}, amount 6: greedy 4+1+1, optimal 3+3).
    """
    _check_nonneg_ints("coins", coins)
    if any(c == 0 for c in coins):
        raise ValueError("coin denominations must be positive")
    _check_capacity(amount)
    dp = [inf] * (amount + 1)
    last = [-1] * (amount + 1)
    dp[0] = 0
    for x in range(1, amount + 1):
        for c in coins:
            if c <= x and dp[x - c] + 1 < dp[x]:
                dp[x] = dp[x - c] + 1
                last[x] = c
    if isinf(dp[amount]):
        return inf, []
    used, x = [], amount
    while x > 0:
        used.append(last[x])
        x -= last[x]
    used.sort(reverse=True)
    return int(dp[amount]), used


def coin_change_count(coins: Sequence[int], amount: int) -> int:
    """Number of *combinations* (order irrelevant) summing to ``amount``.

    Recurrence over coin types: process denominations in the outer loop,
    amounts ascending in the inner loop.  When coin ``c`` is being
    processed, ``dp[x]`` counts combinations using only processed coins;
    adding ``dp[x-c]`` (already updated for ``c``) counts those using at
    least one more ``c``.  Because denominations are added one type at a
    time, each multiset is counted exactly once -- swapping the loops
    would count permutations instead.

    Complexity O(amount * |coins|) time, O(amount) space.  Counts can be
    astronomically large; Python big ints keep them exact.
    """
    _check_nonneg_ints("coins", coins)
    if any(c == 0 for c in coins):
        raise ValueError("coin denominations must be positive")
    if len(set(coins)) != len(coins):
        raise ValueError("coin denominations must be distinct")
    _check_capacity(amount)
    dp = [0] * (amount + 1)
    dp[0] = 1
    for c in coins:
        for x in range(c, amount + 1):
            dp[x] += dp[x - c]
    return dp[amount]


def rod_cutting(prices: Sequence[int], n: Optional[int] = None):
    """Cut a rod of length ``n`` (default ``len(prices)``) to maximise
    revenue; ``prices[i]`` is the price of a piece of length ``i+1``.

    Recurrence: ``dp[x] = max over first cut length l<=x of
    prices[l-1] + dp[x-l]`` -- the first piece has some length and the
    remainder is cut optimally.  This is unbounded knapsack in disguise
    (weight = value-dimension = length).

    Returns ``(max_revenue, piece_lengths)``.  O(n^2) time, O(n) space
    (n states, O(n) candidate first cuts each).
    """
    if n is None:
        n = len(prices)
    _check_capacity(n)
    if n > len(prices):
        raise ValueError("need a price for every length up to n")
    dp = [0] * (n + 1)
    first = [0] * (n + 1)
    for x in range(1, n + 1):
        for length in range(1, x + 1):
            cand = prices[length - 1] + dp[x - length]
            if cand > dp[x]:
                dp[x], first[x] = cand, length
    pieces, x = [], n
    while x > 0:
        pieces.append(first[x])
        x -= first[x]
    return dp[n], pieces


def matrix_chain(dims: Sequence[int]) -> Tuple[int, str]:
    """Optimal parenthesization for multiplying matrices A0..A_{n-1}
    where Ai is ``dims[i] x dims[i+1]``; cost = scalar multiplications.

    Recurrence: ``dp[i][j] = min over split k of dp[i][k] + dp[k+1][j]
    + dims[i]*dims[k+1]*dims[j+1]``.  The last multiplication splits the
    chain somewhere; both sides must be optimal for their subchains
    (optimal substructure).  Fill by increasing chain length so both
    subproblems are already solved.

    Returns ``(min_cost, parenthesization)`` e.g. ``((A0A1)A2)``.
    Complexity: O(n^2) states x O(n) splits = O(n^3) time, O(n^2) space.
    (Hu-Shing solves it in O(n log n); the DP is the teachable form.)
    """
    if len(dims) < 2:
        raise ValueError("need at least two dimensions (one matrix)")
    _check_nonneg_ints("dims", dims)
    if any(d == 0 for d in dims):
        raise ValueError("matrix dimensions must be positive")
    n = len(dims) - 1
    dp = [[0] * n for _ in range(n)]
    split = [[-1] * n for _ in range(n)]
    for length in range(2, n + 1):            # chain length
        for i in range(0, n - length + 1):
            j = i + length - 1
            best, best_k = inf, -1
            for k in range(i, j):
                cand = (dp[i][k] + dp[k + 1][j]
                        + dims[i] * dims[k + 1] * dims[j + 1])
                if cand < best:
                    best, best_k = cand, k
            dp[i][j], split[i][j] = best, best_k

    def build(i: int, j: int) -> str:
        if i == j:
            return f"A{i}"
        k = split[i][j]
        return f"({build(i, k)}{build(k + 1, j)})"

    return int(dp[0][n - 1]), build(0, n - 1)


# ---------------------------------------------------------------------------
# 4. Subset sum / partition
# ---------------------------------------------------------------------------

def subset_sum(nums: Sequence[int], target: int) -> Tuple[bool, List[int]]:
    """Can some subset of ``nums`` sum to ``target``?  Returns
    ``(possible, indices)``.

    Recurrence: ``reach[i][s] = reach[i-1][s] or reach[i-1][s-nums[i-1]]``
    (skip or take).  Implemented with a dict ``parent[s] = (prev_s, i)``
    recording how each newly reachable sum was first formed, which gives
    reconstruction in O(target) space instead of O(n*target).

    Complexity O(n*target) time worst case, O(target) space
    (pseudo-polynomial).  ``nums`` must be non-negative; with negative
    numbers the state space is the whole reachable range instead.
    """
    _check_nonneg_ints("nums", nums)
    if target < 0:
        return False, []
    parent = {0: None}                        # sum -> (prev_sum, index)
    for i, x in enumerate(nums):
        for s in list(parent.keys()):
            ns = s + x
            if ns <= target and ns not in parent:
                parent[ns] = (s, i)
        if target in parent:
            break
    if target not in parent:
        return False, []
    idx, s = [], target
    while parent[s] is not None:
        prev_s, i = parent[s]
        idx.append(i)
        s = prev_s
    idx.reverse()
    return True, idx


def _reachable_sums(nums: Sequence[int]):
    """Dict sum -> (prev_sum, index) for every reachable subset sum."""
    parent = {0: None}
    for i, x in enumerate(nums):
        for s in list(parent.keys()):
            if s + x not in parent:
                parent[s + x] = (s, i)
    return parent


def _reconstruct(parent, s: int) -> List[int]:
    idx = []
    while parent[s] is not None:
        prev_s, i = parent[s]
        idx.append(i)
        s = prev_s
    idx.reverse()
    return idx


def partition(nums: Sequence[int]) -> Tuple[bool, List[int], List[int]]:
    """Split ``nums`` into two subsets of equal sum, if possible.
    Returns ``(possible, indices_a, indices_b)``.

    Reduction: equal split exists iff total is even and ``total/2`` is a
    subset sum.  Complexity O(n*total) time, O(total) space.
    """
    _check_nonneg_ints("nums", nums)
    total = sum(nums)
    if total % 2:
        return False, [], list(range(len(nums)))
    ok, idx = subset_sum(nums, total // 2)
    if not ok:
        return False, [], list(range(len(nums)))
    chosen = set(idx)
    rest = [i for i in range(len(nums)) if i not in chosen]
    return True, idx, rest


def partition_min_difference(nums: Sequence[int]):
    """Split into two subsets minimising |sumA - sumB| (always possible).
    Returns ``(min_difference, indices_a, indices_b)`` where A is the
    subset with sum <= total/2 closest to it.  Same reachable-set DP as
    subset sum: O(n*total) time, O(total) space."""
    _check_nonneg_ints("nums", nums)
    total = sum(nums)
    parent = _reachable_sums(nums)
    best = max(s for s in parent if s <= total // 2)
    idx = _reconstruct(parent, best)
    chosen = set(idx)
    rest = [i for i in range(len(nums)) if i not in chosen]
    return total - 2 * best, idx, rest


# ---------------------------------------------------------------------------
# 5. Graph DP: Held-Karp TSP, Floyd-Warshall
# ---------------------------------------------------------------------------

def tsp_held_karp(dist: Sequence[Sequence[float]]):
    """Exact travelling-salesman tour (start/end at city 0) by Held-Karp.

    State ``dp[mask][j]`` = cheapest path starting at 0, visiting exactly
    the cities in ``mask``, ending at ``j``.  Recurrence:
    ``dp[mask][j] = min over i in mask, i!=j of dp[mask\\{j}][i] +
    dist[i][j]`` -- the previous city was something, and the prefix is an
    optimal path for its smaller mask.  Answer closes the tour:
    ``min_j dp[full][j] + dist[j][0]``.  Masks are processed in increasing
    integer order, which respects ``mask\\{j} < mask``.

    Returns ``(cost, tour)`` with tour starting and ending at 0.
    Complexity: n*2^n states x n transitions = O(n^2 2^n) time,
    O(n 2^n) space -- exponentially better than n! brute force, still
    exponential (TSP is NP-hard; no poly algorithm is known).
    ``inf`` entries in ``dist`` mean "no direct edge".
    """
    n = len(dist)
    if n == 0:
        raise ValueError("need at least one city")
    if any(len(row) != n for row in dist):
        raise ValueError("dist must be square")
    if n == 1:
        return 0, [0, 0]
    full = (1 << n) - 1
    dp = [[inf] * n for _ in range(1 << n)]
    parent = [[-1] * n for _ in range(1 << n)]
    dp[1][0] = 0
    for mask in range(1 << n):
        if not mask & 1:
            continue                          # every path includes city 0
        for j in range(n):
            cur = dp[mask][j]
            if isinf(cur) or not (mask >> j) & 1:
                continue
            for nxt in range(n):
                if (mask >> nxt) & 1:
                    continue
                nmask = mask | (1 << nxt)
                cand = cur + dist[j][nxt]
                if cand < dp[nmask][nxt]:
                    dp[nmask][nxt] = cand
                    parent[nmask][nxt] = j
    best, end = inf, -1
    for j in range(1, n):
        cand = dp[full][j] + dist[j][0]
        if cand < best:
            best, end = cand, j
    if end == -1 or isinf(best):
        return inf, []
    tour, mask, j = [], full, end
    while j != -1:
        tour.append(j)
        pj = parent[mask][j]
        mask ^= (1 << j)
        j = pj
    tour.reverse()
    tour.append(0)
    return best, tour


def floyd_warshall(dist: Sequence[Sequence[float]]):
    """All-pairs shortest paths, viewed as DP over intermediate vertices.

    State after phase ``k``: ``d[i][j]`` = shortest i->j path whose
    intermediate vertices lie in ``{0..k-1}``.  Phase ``k`` either ignores
    vertex ``k`` or routes through it:
    ``d[i][j] = min(d[i][j], d[i][k] + d[k][j])``.  After phase ``n``
    every vertex is allowed, so ``d`` holds true shortest paths.
    Correctness is induction on ``k``; it needs no negative cycle
    (a negative ``d[i][i]`` afterwards signals one).

    The ``k`` loop *must* be outermost: ``d[i][k]`` and ``d[k][j]`` are
    already final for phase ``k`` because using ``k`` twice would imply
    a cycle, never beneficial without negative cycles.

    Returns ``(d, nxt)``; ``nxt[i][j]`` = first vertex after ``i`` on a
    shortest i->j path (see :func:`floyd_path`).
    Complexity O(n^3) time, O(n^2) space.
    """
    n = len(dist)
    if any(len(row) != n for row in dist):
        raise ValueError("dist must be square")
    d = [list(row) for row in dist]
    nxt = [[None] * n for _ in range(n)]
    for i in range(n):
        d[i][i] = min(d[i][i], 0)
        for j in range(n):
            if i != j and not isinf(d[i][j]):
                nxt[i][j] = j
    for k in range(n):
        dk = d[k]
        for i in range(n):
            dik = d[i][k]
            if isinf(dik):
                continue
            di = d[i]
            via = dik
            for j in range(n):
                cand = via + dk[j]
                if cand < di[j]:
                    di[j] = cand
                    nxt[i][j] = nxt[i][k]
    return d, nxt


def floyd_path(nxt, i: int, j: int) -> List[int]:
    """Rebuild one shortest i->j path from Floyd's ``nxt`` matrix.
    Returns [] if unreachable.  O(path length)."""
    if i == j:
        return [i]
    if nxt[i][j] is None:
        return []
    path = [i]
    while i != j:
        i = nxt[i][j]
        if i is None:                         # defensive; should not happen
            return []
        path.append(i)
    return path


# ---------------------------------------------------------------------------
# 6. Digit DP
# ---------------------------------------------------------------------------

def _digits(n: int) -> List[int]:
    return [int(ch) for ch in str(n)]


def count_digit_sum(n: int, target: int) -> int:
    """Count integers ``x`` in ``[0, n]`` whose decimal digit sum equals
    ``target``.

    Digit DP state: ``(pos, sum_so_far, tight)`` where ``tight`` says the
    prefix built so far equals ``n``'s prefix (so the next digit is capped
    by ``n``'s digit).  Non-tight states are memoised; there are
    O(digits * target) of them, each branching over <=10 digits.

    Complexity O(digits * target * 10) time -- polynomial in the *number
    of digits*, i.e. logarithmic in n, versus O(n) brute force.
    Leading zeros contribute 0 to the sum, so 0 is counted for target 0.
    """
    if n < 0 or target < 0:
        return 0
    digs = _digits(n)

    @lru_cache(maxsize=None)
    def go(pos: int, s: int, tight: bool) -> int:
        if s > target:
            return 0
        if pos == len(digs):
            return 1 if s == target else 0
        limit = digs[pos] if tight else 9
        return sum(go(pos + 1, s + d, tight and d == limit)
                   for d in range(limit + 1))

    return go(0, 0, True)


def count_digit_mod(n: int, modulus: int, residue: int,
                    digit_sum_mod: Optional[int] = None) -> int:
    """Count ``x`` in ``[0, n]`` with ``x % modulus == residue`` and,
    optionally, ``digit_sum(x) % digit_sum_mod == 0``.

    Same digit-DP skeleton with state ``(pos, value_mod, sum_mod, tight)``:
    appending digit ``d`` maps ``value_mod -> (value_mod*10 + d) %
    modulus``.  Complexity O(digits * modulus * digit_sum_mod * 10).
    This template (tight + a small automaton state) is the general digit
    DP pattern: any property recognisable by a finite automaton while
    scanning digits can be counted this way.
    """
    if modulus <= 0:
        raise ValueError("modulus must be positive")
    if not 0 <= residue < modulus:
        raise ValueError("residue must satisfy 0 <= residue < modulus")
    if n < 0:
        return 0
    digs = _digits(n)
    smod = digit_sum_mod or 1

    @lru_cache(maxsize=None)
    def go(pos: int, vmod: int, sm: int, tight: bool) -> int:
        if pos == len(digs):
            return 1 if (vmod == residue and sm == 0) else 0
        limit = digs[pos] if tight else 9
        total = 0
        for d in range(limit + 1):
            total += go(pos + 1, (vmod * 10 + d) % modulus,
                        (sm + d) % smod, tight and d == limit)
        return total

    return go(0, 0, 0, True)


# ---------------------------------------------------------------------------
# 7. Tree DP
# ---------------------------------------------------------------------------

def _adjacency(n: int, edges, weighted: bool = False):
    adj = [[] for _ in range(n)]
    for e in edges:
        if weighted:
            u, v, w = e
        else:
            u, v = e
            w = 1
        if not (0 <= u < n and 0 <= v < n) or u == v:
            raise ValueError(f"bad edge {e!r} for n={n}")
        adj[u].append((v, w))
        adj[v].append((u, w))
    return adj


def _rooted_order(n: int, adj, root: int = 0):
    """BFS/DFS parent order; raises if the graph is not a tree
    (disconnected or wrong edge count is checked by callers)."""
    parent = [-1] * n
    order = []
    stack = [root]
    parent[root] = root
    while stack:
        u = stack.pop()
        order.append(u)
        for v, _w in adj[u]:
            if parent[v] == -1:
                parent[v] = u
                stack.append(v)
    if len(order) != n:
        raise ValueError("graph is not connected (not a tree)")
    parent[root] = -1
    return parent, order


def tree_diameter(n: int, edges):
    """Diameter (longest shortest-path, in edges) of a tree, plus a
    witness path.  ``edges`` are ``(u, v)`` pairs, ``n-1`` of them.

    Tree DP: root the tree; ``height[u]`` = longest downward path from
    ``u`` = 1 + max height[child] (0 for a leaf).  Any path's highest
    node (closest to root) splits it into two downward arms, so the best
    path through ``u`` is the sum of its two largest child heights + 2.
    The diameter is the max over all ``u`` -- every path is counted at
    its highest node.  One post-order pass: O(n) time and space.
    (Equivalent to two BFS/DFS sweeps; the DP form generalises to
    weighted edges and to rerooting problems.)
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if len(edges) != n - 1:
        raise ValueError("a tree on n nodes has exactly n-1 edges")
    if n == 1:
        return 0, [0]
    adj = _adjacency(n, edges)
    parent, order = _rooted_order(n, adj)
    height = [0] * n
    down_child = [-1] * n                     # child on a tallest arm
    best, best_u, best_arms = 0, 0, (-1, -1)
    for u in reversed(order):                 # post-order
        arms = []                             # (height, child)
        for v, _w in adj[u]:
            if parent[v] == u:
                arms.append((height[v] + 1, v))
        arms.sort(reverse=True)
        if arms:
            height[u] = arms[0][0]
            down_child[u] = arms[0][1]
        through = sum(a for a, _ in arms[:2])
        if through > best:
            best, best_u = through, u
            best_arms = (arms[0][1] if arms else -1,
                         arms[1][1] if len(arms) > 1 else -1)

    def arm_path(child: int) -> List[int]:
        path, u = [], child
        while u != -1:
            path.append(u)
            u = down_child[u]
        return path

    left = arm_path(best_arms[0])[::-1] if best_arms[0] != -1 else []
    right = arm_path(best_arms[1]) if best_arms[1] != -1 else []
    return best, left + [best_u] + right


def tree_independent_set(n: int, edges, weights: Optional[Sequence[float]] = None):
    """Maximum-weight independent set on a tree (no two chosen nodes
    adjacent).  Returns ``(best_weight, chosen_nodes_sorted)``.

    Tree DP with two states per node:
      take[u] = w[u] + sum(skip[child])       -- u chosen => children not
      skip[u] = sum(max(take[child], skip[child]))
    Optimal substructure: given u's state, subtrees are independent.
    Post-order evaluation is O(n); reconstruction walks down choosing
    ``take`` only when it strictly beats ``skip`` and the parent is not
    taken.  (On a general graph this is NP-hard; trees are the easy case
    precisely because removing u disconnects the subproblems.)
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if len(edges) != n - 1:
        raise ValueError("a tree on n nodes has exactly n-1 edges")
    w = list(weights) if weights is not None else [1] * n
    if len(w) != n:
        raise ValueError("weights must have length n")
    adj = _adjacency(n, edges)
    parent, order = _rooted_order(n, adj)
    take = [0.0] * n
    skip = [0.0] * n
    for u in reversed(order):
        take[u] = w[u]
        skip[u] = 0
        for v, _ in adj[u]:
            if parent[v] == u:
                take[u] += skip[v]
                skip[u] += max(take[v], skip[v])
    chosen = []
    stack = [(0, False)]                      # (node, parent_taken)
    while stack:
        u, parent_taken = stack.pop()
        use = (not parent_taken) and take[u] > skip[u]
        if use:
            chosen.append(u)
        for v, _ in adj[u]:
            if parent[v] == u:
                stack.append((v, use))
    chosen.sort()
    return max(take[0], skip[0]), chosen


# ---------------------------------------------------------------------------
# 8. Bitmask DP: assignment
# ---------------------------------------------------------------------------

def assignment_bitmask(cost: Sequence[Sequence[float]]):
    """Assign each of n workers a distinct job minimising total cost;
    ``cost[i][j]`` = cost of worker i doing job j (square matrix).

    Bitmask DP: ``dp[mask]`` = min cost when the set of jobs ``mask`` is
    taken (so ``popcount(mask)`` workers are assigned, the next worker is
    ``popcount(mask)``).  Transition tries every free job ``j``:
    ``dp[mask | 1<<j] = min(dp[mask] + cost[popcount(mask)][j])``.
    Fixing workers in order means each partial assignment is one mask --
    no permutations are ever enumerated separately.

    Returns ``(min_cost, assignment)`` with ``assignment[i]`` = job of
    worker i.  Complexity O(n * 2^n) time, O(2^n) space.  (Hungarian
    algorithm is O(n^3); bitmask DP wins on simplicity and for n <= ~20,
    and adapts to extra constraints Hungarian cannot express.)
    """
    n = len(cost)
    if any(len(row) != n for row in cost):
        raise ValueError("cost must be square")
    if n == 0:
        return 0, []
    size = 1 << n
    dp = [inf] * size
    choice = [-1] * size                      # job added to reach mask
    dp[0] = 0
    for mask in range(size):
        worker = bin(mask).count("1")
        if worker >= n or isinf(dp[mask]):
            continue
        row = cost[worker]
        for j in range(n):
            if not (mask >> j) & 1:
                nmask = mask | (1 << j)
                cand = dp[mask] + row[j]
                if cand < dp[nmask]:
                    dp[nmask] = cand
                    choice[nmask] = j
    assignment = [-1] * n
    mask = size - 1
    while mask:
        j = choice[mask]
        worker = bin(mask).count("1") - 1
        assignment[worker] = j
        mask ^= (1 << j)
    return dp[size - 1], assignment


# ---------------------------------------------------------------------------
# 9. Probability DP
# ---------------------------------------------------------------------------

def dice_sum_distribution(n_dice: int, sides: int = 6) -> List[float]:
    """``dist[s]`` = P(sum of ``n_dice`` fair ``sides``-sided dice = s).

    DP convolution: adding one die maps ``dist`` to
    ``new[s] = mean(dist[s-1], ..., dist[s-sides])`` -- condition on the
    new die's face (law of total probability); independence makes the
    conditional distribution just the previous one shifted.

    Complexity O(n_dice * max_sum * sides) naive, O(n_dice * max_sum)
    with a sliding window (used here).  Space O(max_sum).
    """
    if n_dice < 0 or sides < 1:
        raise ValueError("n_dice >= 0 and sides >= 1 required")
    dist = [1.0]                              # zero dice: sum 0 w.p. 1
    for _ in range(n_dice):
        new = [0.0] * (len(dist) + sides)
        window = 0.0
        for s in range(len(new)):
            if s - 1 < len(dist):
                window += dist[s - 1] if s >= 1 else 0.0
            if s - sides - 1 >= 0:
                window -= dist[s - sides - 1]
            new[s] = window / sides
        dist = new
    return dist


def prob_dice_sum(n_dice: int, target: int, sides: int = 6) -> float:
    """P(sum of ``n_dice`` dice == ``target``); see distribution above."""
    dist = dice_sum_distribution(n_dice, sides)
    return dist[target] if 0 <= target < len(dist) else 0.0


def coin_heads_distribution(n_flips: int, p: float = 0.5) -> List[float]:
    """``dist[k]`` = P(exactly k heads in ``n_flips`` biased flips).

    Recurrence ``dp[k] <- dp[k]*(1-p) + dp[k-1]*p`` per flip (condition
    on the last flip), done in place from high k down so one row
    suffices -- the same rolling-row trick as 0/1 knapsack.  This is the
    binomial distribution computed by DP instead of factorials (stable,
    no overflow).  O(n^2) time, O(n) space.
    """
    if n_flips < 0 or not 0.0 <= p <= 1.0:
        raise ValueError("n_flips >= 0 and 0 <= p <= 1 required")
    dp = [0.0] * (n_flips + 1)
    dp[0] = 1.0
    for flip in range(1, n_flips + 1):
        for k in range(flip, 0, -1):
            dp[k] = dp[k] * (1 - p) + dp[k - 1] * p
        dp[0] *= (1 - p)
    return dp


def gamblers_ruin_probability(start: int, target: int, p: float = 0.5,
                              max_steps: int = 100000,
                              tol: float = 1e-12) -> float:
    """P(a gambler starting with ``start``, betting 1 per round with win
    probability ``p``, reaches ``target`` before 0).

    Let f[x] be the success probability from capital x.  Conditioning on
    the first bet: ``f[0]=0``, ``f[target]=1``,
    ``f[x] = p*f[x+1] + (1-p)*f[x-1]``.  This is a linear system, not a
    DAG -- the state graph has cycles -- so plain memoised recursion
    never terminates.  Value iteration (repeatedly applying the
    recurrence) converges to the unique fixed point because the update
    is a contraction in sup norm (factor max(p,1-p) < 1 away from the
    boundaries, in effect); it is DP on an infinite-horizon Markov chain.

    Closed form for comparison: p=1/2 gives start/target; otherwise
    (1-r^start)/(1-r^target) with r=(1-p)/p.  Tests check against it.
    Complexity O(iterations * target); iterations grow like target^2 for
    p near 1/2 (diffusive mixing), hence ``max_steps``/``tol`` guards.
    """
    if not 0 <= start <= target or target <= 0:
        raise ValueError("need 0 <= start <= target and target > 0")
    if not 0.0 < p < 1.0:
        raise ValueError("need 0 < p < 1")
    if start == 0:
        return 0.0
    if start == target:
        return 1.0
    f = [x / target for x in range(target + 1)]
    f[0], f[target] = 0.0, 1.0
    q = 1.0 - p
    for _ in range(max_steps):
        delta = 0.0
        new = f[:]
        for x in range(1, target):
            new[x] = p * f[x + 1] + q * f[x - 1]
            delta = max(delta, abs(new[x] - f[x]))
        f = new
        if delta < tol:
            break
    return f[start]


# ---------------------------------------------------------------------------
# 10. Kadane variants (1-D DP: best subarray ending here)
# ---------------------------------------------------------------------------

def kadane_max(nums: Sequence[float]):
    """Maximum-sum non-empty subarray.  Returns ``(best_sum, lo, hi)``
    with ``hi`` exclusive, so ``sum(nums[lo:hi]) == best_sum``.

    DP state: ``cur`` = max sum of a subarray *ending at i*.  Either
    extend the previous best-ending subarray or restart at i:
    ``cur = max(nums[i], cur + nums[i])``.  The answer is the max of
    ``cur`` over i.  One pass, O(n) time, O(1) space -- the smallest
    possible DP, and the template for all variants below.
    """
    if not nums:
        raise ValueError("nums must be non-empty")
    best = cur = nums[0]
    best_lo = best_hi = 0
    cur_lo = 0
    for i in range(1, len(nums)):
        if cur < 0:                           # restarting beats extending
            cur, cur_lo = nums[i], i
        else:
            cur += nums[i]
        if cur > best:
            best, best_lo, best_hi = cur, cur_lo, i
    return best, best_lo, best_hi + 1


def kadane_min(nums: Sequence[float]):
    """Minimum-sum non-empty subarray ``(best_sum, lo, hi_exclusive)``.
    Mirror of :func:`kadane_max` with min/restart-when-positive. O(n)."""
    if not nums:
        raise ValueError("nums must be non-empty")
    best = cur = nums[0]
    best_lo = best_hi = 0
    cur_lo = 0
    for i in range(1, len(nums)):
        if cur > 0:
            cur, cur_lo = nums[i], i
        else:
            cur += nums[i]
        if cur < best:
            best, best_lo, best_hi = cur, cur_lo, i
    return best, best_lo, best_hi + 1


def max_circular_subarray(nums: Sequence[float]):
    """Maximum-sum non-empty subarray of the *circular* array (may wrap).
    Returns ``(best_sum, lo, hi_exclusive)``; ``hi`` may exceed len(nums)
    to indicate wrapping (indices modulo n).

    A wrapping optimum is the complement of a minimum-sum subarray, so
    candidate2 = total - kadane_min.  Edge case: if every element is
    negative, total - min would select the empty wrap, so the plain
    Kadane answer (least negative element) is returned instead.  O(n).
    """
    if not nums:
        raise ValueError("nums must be non-empty")
    total = sum(nums)
    best, lo, hi = kadane_max(nums)
    worst, wlo, whi = kadane_min(nums)
    wrap = total - worst
    if wrap > best and not (wlo == 0 and whi == len(nums)):
        # wrap segment = [whi, wlo + n)
        return wrap, whi % len(nums), wlo + len(nums)
    return best, lo, hi


def max_product_subarray(nums: Sequence[float]):
    """Maximum-product non-empty subarray ``(best, lo, hi_exclusive)``.

    Sign flips break the single-state Kadane recurrence, so keep *both*
    extremes ending at i: ``hi_end`` and ``lo_end`` (most negative).
    Multiplying by a negative swaps their roles:
    ``candidates = (x, hi_end*x, lo_end*x)``; new extremes are max/min.
    That pair is a sufficient state -- any extension multiplies both by
    the same future product, so only the extremes can become optimal.
    O(n) time, O(1) space (indices tracked for the max state).
    """
    if not nums:
        raise ValueError("nums must be non-empty")
    best = hi_end = lo_end = nums[0]
    best_lo = best_hi = 0
    hi_lo = lo_lo = 0
    for i in range(1, len(nums)):
        x = nums[i]
        cands = [(x, i), (hi_end * x, hi_lo), (lo_end * x, lo_lo)]
        hi_end, hi_lo = max(cands, key=lambda t: t[0])
        lo_end, lo_lo = min(cands, key=lambda t: t[0])
        if hi_end > best:
            best, best_lo, best_hi = hi_end, hi_lo, i
    return best, best_lo, best_hi + 1


# ---------------------------------------------------------------------------
# 11. Palindromic DP (+ Manacher, the O(n) neighbour)
# ---------------------------------------------------------------------------

def _palindrome_table(s: str) -> List[List[bool]]:
    """``pal[i][j]`` (i<=j) = s[i:j+1] is a palindrome.
    Recurrence: ends match and inside is a palindrome:
    ``pal[i][j] = s[i]==s[j] and (j-i<2 or pal[i+1][j-1])``.
    Fill by increasing length so the inner interval is known. O(n^2)."""
    n = len(s)
    pal = [[False] * n for _ in range(n)]
    for i in range(n):
        pal[i][i] = True
    for length in range(2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            pal[i][j] = s[i] == s[j] and (length == 2 or pal[i + 1][j - 1])
    return pal


def longest_palindromic_substring_dp(s: str):
    """Longest palindromic *substring* by interval DP.
    Returns ``(length, substring, start_index)``.  O(n^2) time/space.
    (Manacher below does it in O(n); the DP table also answers *count*
    and every interval query, which Manacher's radii also can.)"""
    if not s:
        return 0, "", 0
    pal = _palindrome_table(s)
    best_len, best_i = 1, 0
    for i in range(len(s)):
        for j in range(i, len(s)):
            if pal[i][j] and j - i + 1 > best_len:
                best_len, best_i = j - i + 1, i
    return best_len, s[best_i:best_i + best_len], best_i


def count_palindromic_substrings_dp(s: str) -> int:
    """Number of palindromic substrings (by occurrence) via the interval
    DP table: count of True cells on/above the diagonal.  O(n^2)."""
    if not s:
        return 0
    pal = _palindrome_table(s)
    return sum(1 for i in range(len(s)) for j in range(i, len(s)) if pal[i][j])


def longest_palindromic_subsequence(s: str):
    """Longest palindromic *subsequence* (not necessarily contiguous).
    Returns ``(length, subsequence)``.

    Recurrence on interval [i, j]: if s[i]==s[j], take both around the
    optimal inside: ``dp[i][j] = dp[i+1][j-1] + 2``; else drop one end:
    ``max(dp[i+1][j], dp[i][j-1])``.  (Equivalently LCS(s, reversed(s))
    length -- but that equivalence needs care for reconstruction, so the
    direct interval DP is implemented.)  O(n^2) time and space.
    """
    n = len(s)
    if n == 0:
        return 0, ""
    dp = [[0] * n for _ in range(n)]
    for i in range(n):
        dp[i][i] = 1
    for length in range(2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            if s[i] == s[j]:
                dp[i][j] = (dp[i + 1][j - 1] if length > 2 else 0) + 2
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j - 1])
    # reconstruct
    left, right, i, j = [], [], 0, n - 1
    while i < j:
        if s[i] == s[j] and dp[i][j] == (dp[i + 1][j - 1] if j - i > 1 else 0) + 2:
            left.append(s[i])
            right.append(s[j])
            i += 1
            j -= 1
        elif dp[i + 1][j] >= dp[i][j - 1]:
            i += 1
        else:
            j -= 1
    middle = s[i] if i == j else ""
    sub = "".join(left) + middle + "".join(reversed(right))
    return dp[0][n - 1], sub


def manacher_longest_palindrome(s: str):
    """Longest palindromic substring in O(n) -- Manacher's algorithm,
    included as the linear-time neighbour of the O(n^2) DP above.

    Transform to ``^#a#b#...#$`` so odd/even palindromes unify.  ``p[i]``
    = radius of the palindrome centred at i in the transformed string.
    Maintain the rightmost-reaching palindrome [center-r, center+r];
    for i inside it, the mirror position gives a free lower bound
    ``p[i] >= min(p[mirror], r - i)`` (palindromicity is symmetric), and
    expansion only ever moves the right boundary forward -- hence total
    expansion work is O(n) even though each centre may expand.

    Returns ``(length, substring, start_index)`` in the original string.
    """
    if not s:
        return 0, "", 0
    t = "^#" + "#".join(s) + "#$"
    p = [0] * len(t)
    center = right = 0
    for i in range(1, len(t) - 1):
        mirror = 2 * center - i
        if i < right:
            p[i] = min(right - i, p[mirror])
        while t[i + p[i] + 1] == t[i - p[i] - 1]:
            p[i] += 1
        if i + p[i] > right:
            center, right = i, i + p[i]
    radius = max(p)
    c = p.index(radius)
    start = (c - radius) // 2
    return radius, s[start:start + radius], start
