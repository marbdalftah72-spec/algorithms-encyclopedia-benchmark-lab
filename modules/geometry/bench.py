"""Benchmark: 50,000 points -- convex hull and closest pair vs naive.

Run:  python3 bench.py

Writes results.json next to this file and prints a summary table.

What is measured
----------------
* Convex hull on the full 50k set: Andrew monotone chain, Graham scan,
  Jarvis march (output-sensitive O(n h); for uniform points in a square
  h is tiny, so Jarvis is competitive here -- on points on a circle
  h = n and it would be quadratic).
* Closest pair on the full 50k set: divide and conquer.
* Naive baselines on a subset (they are quadratic/cubic and cannot run
  on 50k points in reasonable time in pure Python):
    - closest pair brute force O(m^2) on m = 2,000 points, with the
      50k time extrapolated by the quadratic scaling factor and clearly
      labelled as an extrapolation, not a measurement;
    - hull by the O(m^3) supporting-line oracle on m = 200 points,
      extrapolated cubically.
* Correctness cross-checks on the subsets: fast and naive results must
  agree exactly (hull vertex sets, closest-pair distance) before any
  timing is trusted.
"""

import json
import math
import os
import platform
import random
import sys
import time

import geometry as g

N_FULL = 50_000
N_NAIVE_CLOSEST = 2_000
N_NAIVE_HULL = 200
SEED = 20261218


def time_it(fn, repeats=1):
    """Best-of-`repeats` wall time in seconds, plus the last result."""
    best = math.inf
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    return best, result


def naive_hull(points):
    """O(n^3) oracle: keep endpoints of every supporting line.

    Inline tuple arithmetic (no function calls in the inner loop) so the
    cubic baseline finishes in seconds rather than a minute; the
    algorithm itself is the naive one.
    """
    pts = sorted(set((float(x), float(y)) for x, y in points))
    hull = set()
    for ax, ay in pts:
        for bx, by in pts:
            if (ax, ay) == (bx, by):
                continue
            ex, ey = bx - ax, by - ay
            all_left = all_right = True
            lo = hi = None
            for px, py in pts:
                c = ex * (py - ay) - ey * (px - ax)
                if c > 1e-9:
                    all_right = False
                elif c < -1e-9:
                    all_left = False
                else:
                    if lo is None or (px, py) < lo:
                        lo = (px, py)
                    if hi is None or (px, py) > hi:
                        hi = (px, py)
                if not all_left and not all_right:
                    break
            if all_left or all_right:
                hull.add(g.Point(*lo))
                hull.add(g.Point(*hi))
    return hull


def naive_closest(points):
    """O(n^2) all-pairs scan with inline arithmetic.  Returns distance."""
    pts = [(float(x), float(y)) for x, y in points]
    best = math.inf
    for i in range(len(pts)):
        xi, yi = pts[i]
        for j in range(i + 1, len(pts)):
            dx = xi - pts[j][0]
            dy = yi - pts[j][1]
            d2 = dx * dx + dy * dy
            if d2 < best:
                best = d2
    return math.sqrt(best)


def main():
    rng = random.Random(SEED)
    points = [(rng.random(), rng.random()) for _ in range(N_FULL)]
    subset_closest = points[:N_NAIVE_CLOSEST]
    subset_hull = points[:N_NAIVE_HULL]

    results = {
        "seed": SEED,
        "n_full": N_FULL,
        "distribution": "uniform in unit square",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hull": {},
        "closest_pair": {},
        "naive_baselines": {},
        "correctness": {},
    }

    # ---- convex hull on 50k -------------------------------------------
    for name, fn in (("andrew_monotone_chain", g.convex_hull_andrew),
                     ("graham_scan", g.convex_hull_graham),
                     ("jarvis_march", g.convex_hull_jarvis)):
        seconds, hull = time_it(lambda fn=fn: fn(points), repeats=3)
        results["hull"][name] = {
            "seconds_best_of_3": seconds,
            "hull_vertices": len(hull),
            "complexity": {"andrew_monotone_chain": "O(n log n)",
                           "graham_scan": "O(n log n)",
                           "jarvis_march": "O(n h)"}[name],
        }
        print(f"hull {name:22s} n={N_FULL}  {seconds:8.3f}s  "
              f"vertices={len(hull)}")

    hull_sets = {name: set(fn(points)) for name, fn in
                 (("andrew", g.convex_hull_andrew),
                  ("graham", g.convex_hull_graham),
                  ("jarvis", g.convex_hull_jarvis))}
    results["correctness"]["hull_algorithms_agree_on_50k"] = (
        hull_sets["andrew"] == hull_sets["graham"] == hull_sets["jarvis"])

    # ---- closest pair on 50k ------------------------------------------
    seconds, (distance, p, q) = time_it(lambda: g.closest_pair(points),
                                        repeats=3)
    results["closest_pair"]["divide_and_conquer"] = {
        "seconds_best_of_3": seconds,
        "distance": distance,
        "pair": [list(p), list(q)],
        "complexity": "O(n log n)",
    }
    print(f"closest divide_and_conquer n={N_FULL}  {seconds:8.3f}s  "
          f"distance={distance:.6g}")

    # ---- naive baselines on subsets ------------------------------------
    naive_seconds, naive_distance = time_it(
        lambda: naive_closest(subset_closest))
    fast_subset_seconds, fast_subset = time_it(
        lambda: g.closest_pair(subset_closest), repeats=3)
    scale = (N_FULL / N_NAIVE_CLOSEST) ** 2
    results["naive_baselines"]["closest_pair_bruteforce"] = {
        "subset_n": N_NAIVE_CLOSEST,
        "seconds_measured_on_subset": naive_seconds,
        "distance_on_subset": naive_distance,
        "fast_seconds_on_same_subset": fast_subset_seconds,
        "extrapolated_seconds_at_50k_quadratic": naive_seconds * scale,
        "complexity": "O(n^2)",
        "note": "50k figure is a quadratic extrapolation, not measured; "
                "the naive scan would need ~1.25e9 pair checks at 50k.",
    }
    print(f"closest naive              n={N_NAIVE_CLOSEST}  "
          f"{naive_seconds:8.3f}s  (extrapolated to 50k: "
          f"{naive_seconds * scale:.1f}s)")
    results["correctness"]["closest_pair_agrees_on_subset"] = (
        abs(naive_distance - fast_subset[0]) < 1e-12)

    naive_hull_seconds, naive_hull_set = time_it(
        lambda: naive_hull(subset_hull))
    fast_hull_seconds, fast_hull = time_it(
        lambda: g.convex_hull_andrew(subset_hull), repeats=3)
    hull_scale = (N_FULL / N_NAIVE_HULL) ** 3
    results["naive_baselines"]["hull_supporting_line_oracle"] = {
        "subset_n": N_NAIVE_HULL,
        "seconds_measured_on_subset": naive_hull_seconds,
        "fast_seconds_on_same_subset": fast_hull_seconds,
        "extrapolated_seconds_at_50k_cubic": naive_hull_seconds * hull_scale,
        "complexity": "O(n^3)",
        "note": "50k figure is a cubic extrapolation, not measured.",
    }
    print(f"hull naive oracle          n={N_NAIVE_HULL}  "
          f"{naive_hull_seconds:8.3f}s  (extrapolated to 50k: "
          f"{naive_hull_seconds * hull_scale:.3g}s)")
    results["correctness"]["hull_agrees_on_subset"] = (
        naive_hull_set == set(fast_hull))

    assert all(results["correctness"].values()), results["correctness"]

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"correctness checks: {results['correctness']}")
    print(f"wrote {out_path}")
    return results


if __name__ == "__main__":
    main()
