"""Benchmark: string search on a 1 MB text, algorithms vs. naive.

Two corpora, both exactly 1,000,000 characters, generated deterministically:

1. ``random_abcd`` -- uniform random over a 4-letter alphabet.  Short
   patterns match often; long patterns almost never (but are planted a
   known number of times so match counts are non-trivial).
2. ``english_like`` -- repeated pseudo-English words with spaces; the
   patterns are real substrings, so matches are plentiful and the
   alphabet is larger (Boyer-Moore-Horspool's home turf).

For each corpus x pattern, every single-pattern algorithm is timed
(median of repeats) and its match list is verified identical to the
naive oracle before the timing is accepted.  Aho-Corasick is timed
searching all patterns of a corpus in one pass.  Suffix-array index
construction is timed separately from its queries.

Note on the naive baseline: it is the textbook O(n*m) character loop
from ``naive.py`` (pure Python), not ``str.find`` (which is a highly
optimised C implementation of a two-way algorithm).  The comparison
therefore shows algorithmic behaviour within one language/runtime, not
"Python vs. C".

Usage:  python bench.py [--size 1000000] [--repeats 3] [--out results.json]
Writes results.json next to this file and prints a summary table.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # modules/

from strings import (  # noqa: E402
    AhoCorasick,
    DoubleHash,
    SuffixArrayIndex,
    bmh_search,
    kmp_search,
    naive_search,
    rabin_karp_search,
    z_search,
)

WORDS = (
    "the quick brown fox jumps over lazy dog string algorithm pattern "
    "matching suffix automaton trie hashing dynamic programming search "
    "text data structure complexity analysis python encyclopedia module"
).split()


def make_random_text(size: int, seed: int = 42) -> str:
    rng = random.Random(seed)
    return "".join(rng.choices("abcd", k=size))


def make_english_like_text(size: int, seed: int = 43) -> str:
    rng = random.Random(seed)
    parts: list[str] = []
    total = 0
    while total < size:
        word = rng.choice(WORDS)
        parts.append(word)
        total += len(word) + 1
    return " ".join(parts)[:size]


def plant(text: str, pattern: str, times: int, seed: int) -> str:
    """Overwrite ``times`` random positions with ``pattern``."""
    rng = random.Random(seed)
    chars = list(text)
    for _ in range(times):
        pos = rng.randrange(len(text) - len(pattern))
        chars[pos : pos + len(pattern)] = pattern
    return "".join(chars)


def time_median(fn, repeats: int) -> tuple[float, object]:
    """Median wall time of ``fn()`` over ``repeats`` runs, plus last result."""
    times: list[float] = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times), result


SINGLE = {
    "naive": naive_search,
    "kmp": kmp_search,
    "z_algorithm": z_search,
    "rabin_karp": rabin_karp_search,
    "boyer_moore_horspool": bmh_search,
}


def run_bench(size: int = 1_000_000, repeats: int = 3) -> dict:
    corpora: dict[str, tuple[str, list[str]]] = {}
    random_text = make_random_text(size)
    long_pattern = "abcdabcdabcdabcdabca"  # length 20, planted below
    random_text = plant(random_text, long_pattern, times=50, seed=7)
    corpora["random_abcd"] = (random_text, ["abcab", "abcdabcdab", long_pattern])
    corpora["english_like"] = (
        make_english_like_text(size),
        ["string", "algorithm", "suffix automaton"],
    )

    results: dict = {
        "text_size_chars": size,
        "repeats_median_of": repeats,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "corpora": {},
    }
    for corpus_name, (text, patterns) in corpora.items():
        assert len(text) == size
        corpus_result: dict = {"patterns": {}}
        hash_build_seconds, hashed = time_median(lambda: DoubleHash(text), repeats)
        for pattern in patterns:
            expected = naive_search(text, pattern)
            entry: dict = {
                "pattern_length": len(pattern),
                "matches": len(expected),
                "algorithms": {},
            }
            for name, search in SINGLE.items():
                seconds, got = time_median(lambda s=search: s(text, pattern), repeats)
                assert got == expected, f"{name} disagrees with naive on {corpus_name}"
                entry["algorithms"][name] = {"seconds": round(seconds, 6)}
            # Double-hash search (index built once per corpus, above).
            query_seconds, got = time_median(
                lambda: hashed.find_pattern(pattern), repeats
            )
            assert got == expected
            entry["algorithms"]["double_hash"] = {
                "seconds": round(query_seconds, 6),
                "index_build_seconds": round(hash_build_seconds, 6),
            }
            naive_seconds = entry["algorithms"]["naive"]["seconds"]
            for algo in entry["algorithms"].values():
                algo["speedup_vs_naive"] = (
                    round(naive_seconds / algo["seconds"], 3) if algo["seconds"] else None
                )
            corpus_result["patterns"][pattern] = entry

        # Aho-Corasick: all patterns in one pass vs. naive per pattern.
        ac = AhoCorasick(patterns)
        ac_seconds, ac_matches = time_median(lambda: ac.search(text), repeats)
        expected_total = sum(len(naive_search(text, p)) for p in patterns)
        assert len(ac_matches) == expected_total
        corpus_result["aho_corasick_all_patterns"] = {
            "seconds": round(ac_seconds, 6),
            "total_matches": len(ac_matches),
            "patterns": patterns,
        }

        # Suffix array: pure-Python O(n log n) construction on the full
        # 1 MB would dominate the benchmark, so the index is built on a
        # 50k prefix (stated in the results) and queries are verified
        # against naive on that same prefix.  All search algorithms
        # above run on the full 1 MB text.
        sa_text = text[:50_000]
        build_seconds, index = time_median(lambda: SuffixArrayIndex(sa_text), 1)
        queries = {}
        for pattern in patterns:
            q_seconds, got = time_median(lambda p=pattern: index.search(p), repeats)
            assert got == naive_search(sa_text, pattern)
            queries[pattern] = {"seconds": round(q_seconds, 6), "matches": len(got)}
        corpus_result["suffix_array"] = {
            "index_text_chars": len(sa_text),
            "index_build_seconds": round(build_seconds, 6),
            "queries": queries,
        }
        results["corpora"][corpus_name] = corpus_result
    return results


def print_summary(results: dict) -> None:
    print(
        f"text size {results['text_size_chars']:,} chars, "
        f"median of {results['repeats_median_of']}, "
        f"Python {results['python']}"
    )
    for corpus, data in results["corpora"].items():
        print(f"\n== {corpus} ==")
        for pattern, entry in data["patterns"].items():
            print(
                f"pattern {pattern!r} (len {entry['pattern_length']}, "
                f"{entry['matches']:,} matches)"
            )
            for name, algo in entry["algorithms"].items():
                print(
                    f"  {name:<22} {algo['seconds'] * 1000:9.2f} ms   "
                    f"speedup vs naive: {algo['speedup_vs_naive']}x"
                )
        ac = data["aho_corasick_all_patterns"]
        print(
            f"  {'aho_corasick (all)':<22} {ac['seconds'] * 1000:9.2f} ms   "
            f"({ac['total_matches']:,} matches, one pass)"
        )
        sa = data["suffix_array"]
        print(f"  suffix array build: {sa['index_build_seconds'] * 1000:.2f} ms")
        for pattern, query in sa["queries"].items():
            print(f"    query {pattern!r}: {query['seconds'] * 1000:.3f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / "results.json"
    )
    args = parser.parse_args()
    results = run_bench(size=args.size, repeats=args.repeats)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print_summary(results)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
