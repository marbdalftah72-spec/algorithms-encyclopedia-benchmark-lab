"""Benchmarks: large sieve / factorisation / FFT vs naive baselines.

Writes results.json next to this file and prints a table.  Every timed
result is also correctness-checked against a known value or a naive
oracle, so a fast-but-wrong run cannot look good.

Run:  python3 bench.py
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import sys
import time

from number_theory import (
    convolve_fft, convolve_ntt, factorize, is_prime_small, karatsuba_poly,
    multiply_polynomials_naive, prime_pi, sieve_eratosthenes, sieve_linear,
    sieve_segmented,
)

RESULTS: list[dict] = []


def bench(name: str, fn, check=None, repeat: int = 1):
    """Time fn (best of `repeat`), verify with check(result), record."""
    best, result = math.inf, None
    for _ in range(repeat):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    ok = True if check is None else bool(check(result))
    RESULTS.append({"name": name, "seconds": round(best, 6),
                    "correct": ok})
    print(f"{name:<58} {best*1000:10.2f} ms   correct={ok}")
    if not ok:
        raise AssertionError(f"benchmark {name} produced a wrong result")
    return result


def main() -> dict:
    rng = random.Random(99)
    print(f"Python {platform.python_version()} on {platform.machine()}\n")

    # --- sieves -------------------------------------------------------------
    bench("sieve_eratosthenes(10^7)  [pi=664579]",
          lambda: sieve_eratosthenes(10**7),
          check=lambda r: len(r) == 664579)
    bench("sieve_linear(10^6)  [primes+phi+mu+spf]",
          lambda: sieve_linear(10**6),
          check=lambda r: len(r["primes"]) == 78498 and r["phi"][36] == 12)
    bench("naive trial-division primes <= 10^5 (baseline)",
          lambda: [k for k in range(2, 100_001) if is_prime_small(k)],
          check=lambda r: len(r) == 9592)
    bench("sieve_segmented [10^12, 10^12+10^6]",
          lambda: sieve_segmented(10**12, 10**12 + 10**6),
          check=lambda r: r[0] == 1000000000039 and len(r) > 30_000)

    # --- prime counting -------------------------------------------------------
    bench("prime_pi(10^8) Lehmer  [5761455]",
          lambda: prime_pi(10**8), check=lambda r: r == 5761455)
    bench("prime_pi(10^10) Lehmer  [455052511]",
          lambda: prime_pi(10**10), check=lambda r: r == 455052511)

    # --- factorisation --------------------------------------------------------
    semiprime = 999999937 * 999999929            # ~10^18, two ~10^9 primes
    bench("factorize(10^18 semiprime) Pollard Rho",
          lambda: factorize(semiprime, seed=5),
          check=lambda r: r == [999999929, 999999937])
    bench("factorize(2^64-1)",
          lambda: factorize(2**64 - 1),
          check=lambda r: math.prod(r) == 2**64 - 1)
    hard = 1000000007 * 998244353                # ~10^18, harder split
    bench("factorize(1000000007 * 998244353)",
          lambda: factorize(hard, seed=6),
          check=lambda r: r == [998244353, 1000000007])

    # --- convolution: FFT / NTT / Karatsuba vs naive --------------------------
    for size in (256, 1024, 4096):
        a = [rng.randrange(-100, 100) for _ in range(size)]
        b = [rng.randrange(-100, 100) for _ in range(size)]
        expected = multiply_polynomials_naive(a, b)
        bench(f"convolve naive   n={size} (baseline)",
              lambda a=a, b=b: multiply_polynomials_naive(a, b),
              check=lambda r, e=expected: r == e)
        bench(f"convolve FFT     n={size}",
              lambda a=a, b=b: convolve_fft(a, b),
              check=lambda r, e=expected: r == e)
        bench(f"convolve NTT     n={size}",
              lambda a=a, b=b: convolve_ntt(a, b),
              check=lambda r, e=expected: r == [v % 998244353 for v in e])
        bench(f"karatsuba_poly   n={size}",
              lambda a=a, b=b: karatsuba_poly(a, b),
              check=lambda r, e=expected: r == e)

    # --- speedups summary -----------------------------------------------------
    def secs(fragment):
        return next(r["seconds"] for r in RESULTS if fragment in r["name"])

    summary = {
        "fft_vs_naive_n4096_speedup": round(
            secs("convolve naive   n=4096") / secs("convolve FFT     n=4096"), 2),
        "ntt_vs_naive_n4096_speedup": round(
            secs("convolve naive   n=4096") / secs("convolve NTT     n=4096"), 2),
        "karatsuba_vs_naive_n4096_speedup": round(
            secs("convolve naive   n=4096")
            / secs("karatsuba_poly   n=4096"), 2),
    }
    print("\n", json.dumps(summary, indent=2))

    report = {
        "module": "number_theory",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "benchmarks": RESULTS,
        "summary": summary,
        "all_correct": all(r["correct"] for r in RESULTS),
        "note": "Crypto in this module is educational, not production.",
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nwrote {out}")
    return report


if __name__ == "__main__":
    sys.exit(0 if main()["all_correct"] else 1)
