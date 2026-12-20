"""
bench.py -- Benchmark lab for sorting_searching (stdlib only).

Measures wall-clock timings on large inputs and writes ``results.json``
next to this file.

Design decisions (honesty over theatre)
---------------------------------------
* Efficient sorts (merge / quick x2 / heap / shell / timsort_like /
  counting / radix / bucket) and CPython's built-in ``sorted`` are timed
  at n = 200,000 on four distributions: random, sorted, reverse,
  few-unique.  Counting sort gets a bounded range (its k must be O(n);
  feeding it 200k values spanning 10^9 would measure an allocation
  failure, not an algorithm -- see counting_sort's docstring).
* Naive quadratic baselines (bubble / insertion / selection) CANNOT be
  run at n = 200,000: Theta(n^2) means ~2*10^10 operations, i.e. hours
  in Python.  They are timed at n = 4,000 on the same distributions and
  the JSON records a clearly-labelled quadratic projection to 200k
  (time * (200000/4000)^2) instead of a fabricated measurement.
  Exception: bubble/insertion on already-sorted input are O(n) thanks
  to early exit / zero inversions, so those cells ARE measured at 200k.
* Searches are timed at n = 200,000 (sorted array), 2,000 lookups of
  present targets spread over the array, against the linear-search
  naive baseline.  Interpolation gets a uniform array (its home turf)
  and the others the same array, so the comparison is apples-to-apples.
* Every timed sort result is verified against ``sorted(data)`` once
  (outside the timed region); a wrong-but-fast result fails the bench.
* Timing uses time.perf_counter, best of ``repeats`` runs (best, not
  mean: noise only ever adds time, so the minimum is the least-biased
  estimator of the algorithm's own cost).

Usage:
    python3 bench.py              # full run, writes results.json
    python3 bench.py --quick      # n=20,000 smoke run
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sorting import (  # noqa: E402
    bucket_sort, bubble_sort, counting_sort, heap_sort, insertion_sort,
    merge_sort, quick_sort_iterative, quick_sort_recursive, radix_sort,
    selection_sort, shell_sort, timsort_like,
)
from searching import SORTED_SEARCHES, linear_search  # noqa: E402

SEED = 20261218
HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# Input generation
# --------------------------------------------------------------------------

def make_distribution(name: str, n: int, rng: random.Random) -> list:
    """One of the four canonical benchmark distributions."""
    if name == "random":
        return [rng.randrange(10**9) for _ in range(n)]
    if name == "sorted":
        return sorted(rng.randrange(10**9) for _ in range(n))
    if name == "reverse":
        return sorted((rng.randrange(10**9) for _ in range(n)), reverse=True)
    if name == "few_unique":
        return [rng.choice([10, 20, 30, 40, 50]) for _ in range(n)]
    raise ValueError(name)


def make_counting_distribution(name: str, n: int, rng: random.Random) -> list:
    """Same shapes, but value range bounded so k = O(n) for counting sort."""
    if name == "random":
        return [rng.randrange(n) for _ in range(n)]
    if name == "sorted":
        return sorted(rng.randrange(n) for _ in range(n))
    if name == "reverse":
        return sorted((rng.randrange(n) for _ in range(n)), reverse=True)
    if name == "few_unique":
        return [rng.choice([1, 2, 3, 4, 5]) for _ in range(n)]
    raise ValueError(name)


DISTRIBUTIONS = ["random", "sorted", "reverse", "few_unique"]

EFFICIENT_SORTS = {
    "merge": merge_sort,
    "quick_recursive": quick_sort_recursive,
    "quick_iterative": quick_sort_iterative,
    "heap": heap_sort,
    "shell": shell_sort,
    "timsort_like": timsort_like,
    "radix": radix_sort,
    "bucket": bucket_sort,
    "builtin_sorted (baseline)": sorted,
}

NAIVE_SORTS = {
    "bubble": bubble_sort,
    "insertion": insertion_sort,
    "selection": selection_sort,
}


# --------------------------------------------------------------------------
# Timing helpers
# --------------------------------------------------------------------------

def time_call(fn, data, repeats: int) -> float:
    """Best-of-``repeats`` seconds for fn(list(data)).

    The first timed run's result is verified against ``sorted(data)``
    after timing, so verification costs no extra algorithm run.
    """
    best = float("inf")
    first_result = None
    for run_idx in range(repeats):
        arg = list(data)  # fresh copy outside the timed region
        start = time.perf_counter()
        result = fn(arg)
        best = min(best, time.perf_counter() - start)
        if run_idx == 0:
            first_result = result
    if first_result != sorted(data):
        raise AssertionError(f"{fn} produced a wrong result; bench aborted")
    return best


def bench_sorts(n_large: int, n_naive: int, repeats: int) -> dict:
    rng = random.Random(SEED)
    results: dict = {}

    # --- efficient sorts + builtin at n_large ---------------------------
    for dist in DISTRIBUTIONS:
        data = make_distribution(dist, n_large, rng)
        counting_data = make_counting_distribution(dist, n_large, rng)
        for name, fn in EFFICIENT_SORTS.items():
            seconds = time_call(fn, data, repeats)
            results.setdefault(name, {})[dist] = {
                "n": n_large, "seconds": round(seconds, 6),
                "measured": True,
            }
            print(f"  sort {name:28s} {dist:12s} n={n_large:>7,} "
                  f"{seconds * 1000:9.2f} ms")
        seconds = time_call(counting_sort, counting_data, repeats)
        results.setdefault("counting (bounded range)", {})[dist] = {
            "n": n_large, "seconds": round(seconds, 6), "measured": True,
            "note": "values in [0, n); k=O(n) as counting sort requires",
        }
        print(f"  sort {'counting (bounded range)':28s} {dist:12s} "
              f"n={n_large:>7,} {seconds * 1000:9.2f} ms")

    # --- naive quadratic baselines at n_naive + projection --------------
    scale = (n_large / n_naive) ** 2
    for dist in DISTRIBUTIONS:
        data = make_distribution(dist, n_naive, rng)
        for name, fn in NAIVE_SORTS.items():
            seconds = time_call(fn, data, repeats)
            entry = {
                "n": n_naive, "seconds": round(seconds, 6),
                "measured": True,
                "projected_seconds_at_n_large": round(seconds * scale, 3),
                "projection": f"quadratic x{scale:.0f} "
                              f"({n_naive:,} -> {n_large:,}); "
                              "not measured: Theta(n^2) at 200k is hours",
            }
            results.setdefault(f"{name} (naive baseline)", {})[dist] = entry
            print(f"  sort {name + ' (naive)':28s} {dist:12s} "
                  f"n={n_naive:>7,} {seconds * 1000:9.2f} ms "
                  f"(projected {seconds * scale:,.1f} s at {n_large:,})")

    # --- adaptive exception: bubble/insertion on sorted input are O(n),
    #     so measure those two cells honestly at n_large. ----------------
    data_sorted = make_distribution("sorted", n_large, rng)
    for name in ("bubble", "insertion"):
        seconds = time_call(NAIVE_SORTS[name], data_sorted, repeats)
        results[f"{name} (naive baseline)"]["sorted_at_n_large"] = {
            "n": n_large, "seconds": round(seconds, 6), "measured": True,
            "note": "O(n) on sorted input (early exit / zero inversions)",
        }
        print(f"  sort {name + ' (naive, sorted)':28s} {'sorted':12s} "
              f"n={n_large:>7,} {seconds * 1000:9.2f} ms")
    return results


def bench_searches(n: int, lookups: int, repeats: int) -> dict:
    rng = random.Random(SEED + 1)
    # Uniform sorted array: interpolation search's home turf, fair to all.
    a = sorted(rng.randrange(10**9) for _ in range(n))
    # Present targets spread across the whole array.
    targets = [a[rng.randrange(n)] for _ in range(lookups)]
    results: dict = {}

    def run(fn, tgts=None) -> float:
        tgts = targets if tgts is None else tgts
        best = float("inf")
        for _ in range(repeats):
            start = time.perf_counter()
            hits = sum(1 for t in tgts if fn(a, t) != -1)
            best = min(best, time.perf_counter() - start)
            assert hits == len(tgts), "search missed a present target"
        return best

    # Naive baseline first: linear scan (expected n/2 probes per lookup).
    # Fewer lookups: 2,000 linear scans of 200k elements is 2*10^8 Python
    # iterations; per-lookup cost is what matters and 200 samples pin it.
    linear_targets = targets[:200]
    seconds = run(linear_search, linear_targets)
    results["linear (naive baseline)"] = {
        "n": n, "lookups": len(linear_targets),
        "seconds_total": round(seconds, 6),
        "microseconds_per_lookup": round(
            seconds / len(linear_targets) * 1e6, 3),
        "measured": True,
        "note": "200 lookups (vs 2,000 for logarithmic searches); "
                "per-lookup cost is the comparable figure",
    }
    print(f"  search {'linear (naive)':26s} n={n:,} "
          f"{seconds / len(linear_targets) * 1e6:10.2f} us/lookup")

    for name, fn in SORTED_SEARCHES.items():
        seconds = run(fn)
        results[name] = {
            "n": n, "lookups": lookups,
            "seconds_total": round(seconds, 6),
            "microseconds_per_lookup": round(seconds / lookups * 1e6, 3),
            "measured": True,
        }
        print(f"  search {name:26s} n={n:,} "
              f"{seconds / lookups * 1e6:10.2f} us/lookup")
    return results


def summarise(sort_results: dict, dist: str = "random") -> dict:
    """Fastest/slowest measured efficient sort on one distribution."""
    cells = {
        name: cells_[dist]["seconds"]
        for name, cells_ in sort_results.items()
        if dist in cells_ and cells_[dist].get("measured")
        and "naive" not in name
    }
    fastest = min(cells, key=cells.get)
    slowest = max(cells, key=cells.get)
    return {
        "distribution": dist,
        "fastest": {"algorithm": fastest, "seconds": cells[fastest]},
        "slowest": {"algorithm": slowest, "seconds": cells[slowest]},
        "median_seconds": round(statistics.median(cells.values()), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="smoke run at n=20,000 instead of 200,000")
    parser.add_argument("--repeats", type=int, default=3,
                        help="timing repeats per cell (best is kept)")
    parser.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = parser.parse_args()

    n_large = 20_000 if args.quick else 200_000
    n_naive = 1_000 if args.quick else 4_000
    repeats = 1 if args.quick else args.repeats
    lookups = 500 if args.quick else 2_000

    print(f"Benchmark: n_large={n_large:,} n_naive={n_naive:,} "
          f"repeats={repeats} lookups={lookups:,}")
    print("Sorting:")
    sort_results = bench_sorts(n_large, n_naive, repeats)
    print("Searching:")
    search_results = bench_searches(n_large, lookups, repeats)

    payload = {
        "module": "sorting_searching",
        "seed": SEED,
        "python": sys.version.split()[0],
        "n_large": n_large,
        "n_naive": n_naive,
        "repeats_best_of": repeats,
        "distributions": DISTRIBUTIONS,
        "sorting": sort_results,
        "searching": search_results,
        "summary_random_distribution": summarise(sort_results, "random"),
        "notes": [
            "Naive quadratic sorts measured at n_naive with a labelled "
            "quadratic projection to n_large; running them at 200k "
            "would take hours in Python.",
            "Counting sort fed bounded-range data (k=O(n)); other sorts "
            "fed values in [0, 10^9).",
            "Every timed result verified against sorted() before timing.",
        ],
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    print(f"Wrote {args.out}")
    s = payload["summary_random_distribution"]
    print(f"Random distribution: fastest={s['fastest']['algorithm']} "
          f"({s['fastest']['seconds'] * 1000:.1f} ms), "
          f"slowest={s['slowest']['algorithm']} "
          f"({s['slowest']['seconds'] * 1000:.1f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
