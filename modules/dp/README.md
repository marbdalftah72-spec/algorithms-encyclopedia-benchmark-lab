# Module 3/8 — Dynamic Programming

From-scratch Python (standard library only). Every function returns the
optimal value **and a reconstructed witness**, states its recurrence and
a proof sketch (optimal substructure ⇒ induction) in its docstring, and
validates inputs.

## Files

| File | Contents |
|---|---|
| `dp.py` | The library: all algorithms below |
| `test_dp.py` | Property tests vs independent brute force (seeded random, witness validation) |
| `bench.py` | Benchmarks vs naive recursion / brute force; writes `results.json` |
| `results.json` | Latest benchmark results (same-input speedup + large-input DP time) |
| `visualizer.py` | SVG heatmaps of DP tables with traceback highlighted |
| `visualizer.html` | Combined page: knapsack + edit-distance tables |
| `knapsack.svg`, `edit_distance.svg` | Standalone heatmaps |

## Run

```bash
python3 test_dp.py      # property tests (also pytest-compatible)
python3 bench.py        # benchmarks -> results.json
python3 visualizer.py   # regenerate SVG/HTML heatmaps
```

## Algorithms and complexity

| Problem | Function(s) | Time | Space | Idea |
|---|---|---|---|---|
| 0/1 knapsack | `knapsack_01` (+`_table`) | O(n·C) | O(n·C) | take / skip item i |
| Unbounded knapsack | `knapsack_unbounded` | O(n·C) | O(C) | last item added; capacity ascending |
| Bounded knapsack | `knapsack_bounded` | O(n·C·K) | O(n·C) | choose k copies of item i |
| LCS | `lcs` (+`_table`) | O(\|a\|·\|b\|) | O(\|a\|·\|b\|) | match or drop an end |
| LIS | `lis` | **O(n log n)** | O(n) | patience tails + predecessor links |
| LIS (baseline) | `lis_quadratic` | O(n²) | O(n) | best ending at i |
| Edit distance | `edit_distance` (+`_table`) | O(\|a\|·\|b\|) | O(\|a\|·\|b\|) | last operation: ins/del/sub |
| Coin change (min) | `coin_change_min` | O(amount·coins) | O(amount) | last coin used |
| Coin change (count) | `coin_change_count` | O(amount·coins) | O(amount) | coin types outer loop ⇒ combinations |
| Rod cutting | `rod_cutting` | O(n²) | O(n) | first cut length |
| Matrix chain | `matrix_chain` | O(n³) | O(n²) | last multiplication split |
| Subset sum | `subset_sum` | O(n·target) | O(target) | reachable sums + parent pointers |
| Partition | `partition`, `partition_min_difference` | O(n·total) | O(total) | reduce to subset sum total/2 |
| TSP (Held-Karp) | `tsp_held_karp` | O(n²·2ⁿ) | O(n·2ⁿ) | dp[mask][last] |
| Floyd–Warshall | `floyd_warshall`, `floyd_path` | O(n³) | O(n²) | DP over allowed intermediate vertices |
| Digit DP | `count_digit_sum`, `count_digit_mod` | O(digits·state·10) | O(digits·state) | tight flag + automaton state |
| Tree diameter | `tree_diameter` | O(n) | O(n) | two tallest downward arms |
| Tree independent set | `tree_independent_set` | O(n) | O(n) | take/skip states per node |
| Assignment | `assignment_bitmask` | O(n·2ⁿ) | O(2ⁿ) | dp[mask of taken jobs] |
| Dice / coin probability | `dice_sum_distribution`, `prob_dice_sum`, `coin_heads_distribution` | O(n·range) | O(range) | convolution / conditioning |
| Gambler's ruin | `gamblers_ruin_probability` | O(iters·target) | O(target) | value iteration (cyclic state graph) |
| Kadane variants | `kadane_max`, `kadane_min`, `max_circular_subarray`, `max_product_subarray` | O(n) | O(1) | best subarray ending here (+ sign pair for product) |
| Palindromic substring | `longest_palindromic_substring_dp`, `count_palindromic_substrings_dp` | O(n²) | O(n²) | interval DP: ends match + inside |
| Palindromic subsequence | `longest_palindromic_subsequence` | O(n²) | O(n²) | interval DP: take both ends or drop one |
| Manacher (neighbour) | `manacher_longest_palindrome` | O(n) | O(n) | mirror radii reuse |

Notes:

- Knapsack / subset-sum / coin-change bounds are **pseudo-polynomial**:
  polynomial in the numeric capacity/amount, exponential in its
  bit-length.
- `lis` reconstruction does **not** return the `tails` array (that is not
  a subsequence); it follows predecessor links recorded at placement time.
- Probability DP includes one cyclic case (gambler's ruin): the
  recurrence is a linear system, solved by value iteration and checked
  against the closed form in tests.
