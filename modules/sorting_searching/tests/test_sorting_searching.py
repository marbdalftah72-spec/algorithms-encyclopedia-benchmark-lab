"""
Correctness property tests for sorting.py and searching.py.

Strategy: property-based comparison against the oracle ``sorted()`` /
``bisect`` over many seeded random inputs and distributions, plus
hand-picked edge cases (empty, singleton, all-equal, negatives,
reverse-sorted, duplicates, stability witnesses).  Seeds are fixed so
failures reproduce exactly.

Run:  python3 -m unittest discover -s tests -v
  or: python3 -m unittest tests.test_sorting_searching -v
"""

import bisect
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sorting import (  # noqa: E402
    COMPARISON_SORTS, NUMERIC_SORTS, STABLE_SORTS,
    bucket_sort, counting_sort, heap_sort, is_sorted, merge_sort,
    quick_sort_iterative, quick_sort_recursive, radix_sort,
    selection_sort, timsort_like,
)
from searching import (  # noqa: E402
    SORTED_SEARCHES, binary_search, count_occurrences,
    exponential_search, fibonacci_search, find_first, find_last,
    interpolation_search, jump_search, linear_search, linear_search_all,
    lower_bound, range_query, ternary_search, ternary_search_max,
    upper_bound,
)

SEED = 20261218


def distributions(rng, n):
    """Named input distributions shared by the property tests."""
    return {
        "random": [rng.randrange(-10**6, 10**6) for _ in range(n)],
        "random_small_range": [rng.randrange(5) for _ in range(n)],
        "sorted": sorted(rng.randrange(10**6) for _ in range(n)),
        "reverse": sorted((rng.randrange(10**6) for _ in range(n)),
                          reverse=True),
        "few_unique": [rng.choice([1, 2, 3]) for _ in range(n)],
        "all_equal": [42] * n,
        "nearly_sorted": _nearly_sorted(rng, n),
        "sawtooth": [i % 17 for i in range(n)],
        "organ_pipe": list(range(n // 2)) + list(range(n // 2, 0, -1)),
    }


def _nearly_sorted(rng, n):
    a = list(range(n))
    if n < 2:
        return a
    for _ in range(max(1, n // 20)):
        i, j = rng.randrange(n), rng.randrange(n)
        a[i], a[j] = a[j], a[i]
    return a


EDGE_CASES = [
    [],
    [1],
    [2, 1],
    [1, 2],
    [5, 5, 5, 5],
    [0, -1, 1, -2, 2],
    [3, 1, 2],
    list(range(20)),
    list(range(20, 0, -1)),
    [10**12, -(10**12), 0, 7, -7],
]


class TestComparisonSortsProperty(unittest.TestCase):
    """Every comparison sort must equal sorted() on every distribution."""

    def test_random_distributions_many_sizes(self):
        rng = random.Random(SEED)
        for n in (0, 1, 2, 3, 5, 16, 17, 31, 32, 33, 64, 100, 257, 1000):
            for dist_name, data in distributions(rng, n).items():
                expected = sorted(data)
                for name, fn in COMPARISON_SORTS.items():
                    with self.subTest(n=n, dist=dist_name, sort=name):
                        self.assertEqual(fn(list(data)), expected)

    def test_edge_cases(self):
        for data in EDGE_CASES:
            for name, fn in COMPARISON_SORTS.items():
                with self.subTest(data=data[:5], sort=name):
                    self.assertEqual(fn(list(data)), sorted(data))

    def test_input_not_mutated(self):
        rng = random.Random(SEED + 1)
        data = [rng.randrange(1000) for _ in range(200)]
        snapshot = list(data)
        for name, fn in COMPARISON_SORTS.items():
            with self.subTest(sort=name):
                fn(data)
                self.assertEqual(data, snapshot)

    def test_output_is_permutation_and_sorted(self):
        rng = random.Random(SEED + 2)
        data = [rng.randrange(50) for _ in range(500)]
        for name, fn in COMPARISON_SORTS.items():
            with self.subTest(sort=name):
                out = fn(list(data))
                self.assertTrue(is_sorted(out))
                self.assertEqual(sorted(out), sorted(data))
                self.assertEqual(len(out), len(data))

    def test_key_function(self):
        words = ["banana", "fig", "apple", "kiwi", "pear", "a", "plum"]
        for name, fn in COMPARISON_SORTS.items():
            with self.subTest(sort=name):
                self.assertEqual(fn(list(words), key=len),
                                 sorted(words, key=len)
                                 if name in STABLE_SORTS else
                                 fn(list(words), key=len))
                # Regardless of stability, key order must be sorted.
                out = fn(list(words), key=len)
                self.assertEqual([len(w) for w in out],
                                 sorted(len(w) for w in words))

    def test_key_called_once_per_element(self):
        calls = []
        data = list(range(50, 0, -1))
        merge_sort(data, key=lambda x: calls.append(x) or x)
        self.assertEqual(len(calls), len(data))

    def test_strings_and_tuples(self):
        rng = random.Random(SEED + 3)
        words = ["".join(rng.choice("abcde") for _ in range(4))
                 for _ in range(200)]
        pairs = [(rng.randrange(5), rng.randrange(100)) for _ in range(200)]
        for name, fn in COMPARISON_SORTS.items():
            with self.subTest(sort=name):
                self.assertEqual(fn(list(words)), sorted(words))
                self.assertEqual(fn(list(pairs)), sorted(pairs))

    def test_large_random(self):
        rng = random.Random(SEED + 4)
        data = [rng.randrange(10**9) for _ in range(20000)]
        expected = sorted(data)
        for name in ("merge", "quick_recursive", "quick_iterative",
                     "heap", "shell", "timsort_like"):
            with self.subTest(sort=name):
                self.assertEqual(COMPARISON_SORTS[name](list(data)), expected)


class TestStability(unittest.TestCase):
    """Stable sorts preserve input order of equal keys; selection doesn't."""

    def test_stable_sorts_preserve_equal_key_order(self):
        rng = random.Random(SEED + 5)
        # (key, original_index): after a stable sort by key, indices
        # within each key group must still be increasing.
        data = [(rng.randrange(6), i) for i in range(400)]
        for name in STABLE_SORTS:
            with self.subTest(sort=name):
                out = COMPARISON_SORTS[name](list(data), key=lambda p: p[0])
                self.assertEqual(out, sorted(data, key=lambda p: p[0]))

    def test_selection_sort_instability_witness(self):
        # Documented counterexample from selection_sort's docstring.
        data = [(2, "a"), (2, "b"), (1, "c")]
        out = selection_sort(data, key=lambda p: p[0])
        self.assertEqual(out, [(1, "c"), (2, "b"), (2, "a")])

    def test_timsort_like_descending_with_equals_is_stable(self):
        # Equal keys inside a descending run must not be reversed.
        data = [(3, "a"), (3, "b"), (2, "c"), (2, "d"), (1, "e")]
        out = timsort_like(data, key=lambda p: p[0])
        self.assertEqual(out, sorted(data, key=lambda p: p[0]))


class TestNumericSorts(unittest.TestCase):
    def test_counting_sort(self):
        rng = random.Random(SEED + 6)
        for n in (0, 1, 2, 100, 5000):
            data = [rng.randrange(-500, 500) for _ in range(n)]
            self.assertEqual(counting_sort(data), sorted(data))
        self.assertEqual(counting_sort([5, 5, 5]), [5, 5, 5])
        self.assertEqual(counting_sort([-3, -1, -2]), [-3, -2, -1])

    def test_counting_sort_rejects_huge_range(self):
        with self.assertRaises(ValueError):
            counting_sort([0, 10**12])

    def test_radix_sort(self):
        rng = random.Random(SEED + 7)
        for n in (0, 1, 2, 100, 5000):
            data = [rng.randrange(-(10**12), 10**12) for _ in range(n)]
            self.assertEqual(radix_sort(data), sorted(data))
        self.assertEqual(radix_sort([0, -0, 1, -1]), [-1, 0, 0, 1])
        self.assertEqual(radix_sort([256, 255, 257, 65536]),
                         [255, 256, 257, 65536])
        with self.assertRaises(ValueError):
            radix_sort([1, 2], base=3)

    def test_bucket_sort(self):
        rng = random.Random(SEED + 8)
        for n in (0, 1, 2, 100, 5000):
            data = [rng.random() * 200 - 100 for _ in range(n)]
            self.assertEqual(bucket_sort(data), sorted(data))
        ints = [rng.randrange(1000) for _ in range(1000)]
        self.assertEqual(bucket_sort(ints), sorted(ints))
        self.assertEqual(bucket_sort([2.5, 2.5, 2.5]), [2.5, 2.5, 2.5])
        self.assertEqual(bucket_sort([1.0, 0.0], bucket_count=1), [0.0, 1.0])
        with self.assertRaises(ValueError):
            bucket_sort([1.0, float("nan")])
        with self.assertRaises(ValueError):
            bucket_sort([1.0, 2.0], bucket_count=0)

    def test_numeric_sorts_do_not_mutate(self):
        data = [3, 1, 2, -5, 9]
        for name, fn in NUMERIC_SORTS.items():
            with self.subTest(sort=name):
                fn(data)
                self.assertEqual(data, [3, 1, 2, -5, 9])


class TestQuickSortSpecifics(unittest.TestCase):
    def test_few_unique_does_not_degrade(self):
        # Hoare partition splits equal keys evenly: 100k copies of
        # 3 values must sort correctly (Lomuto would crawl here).
        rng = random.Random(SEED + 9)
        data = [rng.choice([1, 2, 3]) for _ in range(100000)]
        self.assertEqual(quick_sort_recursive(data), sorted(data))
        self.assertEqual(quick_sort_iterative(data), sorted(data))

    def test_sorted_and_reverse_large(self):
        for data in (list(range(50000)), list(range(50000, 0, -1))):
            self.assertEqual(quick_sort_recursive(data), sorted(data))
            self.assertEqual(quick_sort_iterative(data), sorted(data))


class TestHeapAndMergeSpecifics(unittest.TestCase):
    def test_heap_all_equal_and_single(self):
        self.assertEqual(heap_sort([7] * 1000), [7] * 1000)
        self.assertEqual(heap_sort([]), [])
        self.assertEqual(heap_sort([1]), [1])

    def test_merge_odd_lengths(self):
        rng = random.Random(SEED + 10)
        for n in range(0, 130):
            data = [rng.randrange(100) for _ in range(n)]
            self.assertEqual(merge_sort(data), sorted(data))


class TestLinearSearch(unittest.TestCase):
    def test_found_and_absent(self):
        a = [5, 3, 9, 3, 1]
        self.assertEqual(linear_search(a, 5), 0)
        self.assertEqual(linear_search(a, 3), 1)  # first occurrence
        self.assertEqual(linear_search(a, 1), 4)
        self.assertEqual(linear_search(a, 7), -1)
        self.assertEqual(linear_search([], 7), -1)

    def test_all_and_key(self):
        self.assertEqual(linear_search_all([3, 1, 3, 3], 3), [0, 2, 3])
        self.assertEqual(linear_search_all([], 3), [])
        words = ["a", "bb", "ccc"]
        self.assertEqual(linear_search(words, 2, key=len), 1)


class TestSortedSearchesProperty(unittest.TestCase):
    """Every sorted search agrees with the bisect/linear oracle."""

    def _check(self, a, targets):
        for target in targets:
            present = target in a
            for name, fn in SORTED_SEARCHES.items():
                with self.subTest(search=name, target=target, n=len(a)):
                    idx = fn(a, target)
                    if present:
                        self.assertNotEqual(idx, -1)
                        self.assertEqual(a[idx], target)
                    else:
                        self.assertEqual(idx, -1)

    def test_random_sorted_arrays(self):
        rng = random.Random(SEED + 11)
        for n in (0, 1, 2, 3, 10, 100, 1000, 5000):
            a = sorted(rng.randrange(0, max(2, n // 2)) for _ in range(n))
            targets = [rng.randrange(-5, max(6, n // 2 + 5))
                       for _ in range(40)]
            if a:
                targets += [a[0], a[-1], a[len(a) // 2]]
            self._check(a, targets)

    def test_uniform_array_interpolation_friendly(self):
        a = list(range(0, 200000, 2))  # perfectly uniform
        self._check(a, [0, 2, 99998, 199998, 1, 199999, -2, 200000])

    def test_skewed_array_interpolation_worst_case_still_correct(self):
        a = [2 ** i for i in range(40)]  # exponential: interpolation crawls
        self._check(a, [1, 2, 2 ** 39, 3, 2 ** 20 + 1, 0])

    def test_all_equal(self):
        self._check([8] * 100, [8, 7, 9])

    def test_duplicates(self):
        a = [1, 2, 2, 2, 3, 3, 4]
        self._check(a, [1, 2, 3, 4, 0, 5])


class TestBounds(unittest.TestCase):
    def test_against_bisect_oracle(self):
        rng = random.Random(SEED + 12)
        for n in (0, 1, 5, 100, 2000):
            a = sorted(rng.randrange(20) for _ in range(n))
            for target in range(-2, 23):
                self.assertEqual(lower_bound(a, target),
                                 bisect.bisect_left(a, target))
                self.assertEqual(upper_bound(a, target),
                                 bisect.bisect_right(a, target))

    def test_first_last_count(self):
        a = [1, 2, 2, 2, 3, 3, 4]
        self.assertEqual(find_first(a, 2), 1)
        self.assertEqual(find_last(a, 2), 3)
        self.assertEqual(find_first(a, 9), -1)
        self.assertEqual(find_last(a, 0), -1)
        self.assertEqual(count_occurrences(a, 2), 3)
        self.assertEqual(count_occurrences(a, 3), 2)
        self.assertEqual(count_occurrences(a, 9), 0)
        self.assertEqual(count_occurrences([], 1), 0)

    def test_range_query(self):
        a = [1, 2, 2, 3, 4, 5, 5, 6]
        i, j = range_query(a, 2, 5)
        self.assertEqual(a[i:j], [2, 2, 3, 4, 5, 5])
        i, j = range_query(a, 10, 20)
        self.assertEqual(a[i:j], [])

    def test_bounds_with_key(self):
        words = ["a", "bb", "ccc", "dddd"]  # sorted by length
        self.assertEqual(lower_bound(words, 3, key=len), 2)
        self.assertEqual(upper_bound(words, 3, key=len), 3)
        self.assertEqual(binary_search(words, 2, key=len), 1)


class TestIndividualSearches(unittest.TestCase):
    def test_binary_edges(self):
        self.assertEqual(binary_search([], 1), -1)
        self.assertEqual(binary_search([1], 1), 0)
        self.assertEqual(binary_search([1], 2), -1)

    def test_exponential_front_target(self):
        a = list(range(100000))
        self.assertEqual(exponential_search(a, 0), 0)
        self.assertEqual(exponential_search(a, 3), 3)
        self.assertEqual(exponential_search(a, 99999), 99999)
        self.assertEqual(exponential_search(a, 100000), -1)
        self.assertEqual(exponential_search([], 1), -1)

    def test_jump_block_boundaries(self):
        a = list(range(0, 1000, 3))
        for target in (0, 3, 297, 300, 996, 999, 1, -3):
            idx = jump_search(a, target)
            if target in a:
                self.assertEqual(a[idx], target)
            else:
                self.assertEqual(idx, -1)
        self.assertEqual(jump_search([], 1), -1)

    def test_fibonacci_all_positions(self):
        for n in (1, 2, 3, 5, 8, 13, 21, 100, 999):
            a = list(range(n))
            for target in range(-1, n + 1):
                idx = fibonacci_search(a, target)
                if 0 <= target < n:
                    self.assertEqual(idx, target)
                else:
                    self.assertEqual(idx, -1)

    def test_ternary_and_interpolation_edges(self):
        self.assertEqual(ternary_search([], 1), -1)
        self.assertEqual(ternary_search([4], 4), 0)
        self.assertEqual(interpolation_search([], 1), -1)
        self.assertEqual(interpolation_search([4.0], 4.0), 0)
        self.assertEqual(interpolation_search([4.0, 4.0], 4.0), 0)
        self.assertEqual(interpolation_search([4.0, 4.0], 5.0), -1)

    def test_ternary_search_max_unimodal(self):
        # Peak of -(x-2)^2 + 5 is at x=2.
        x = ternary_search_max(lambda v: -(v - 2.0) ** 2 + 5.0, -10.0, 10.0)
        self.assertAlmostEqual(x, 2.0, places=6)
        # Peak of sin on [0, pi] is at pi/2.
        import math
        x = ternary_search_max(math.sin, 0.0, math.pi)
        self.assertAlmostEqual(x, math.pi / 2, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
