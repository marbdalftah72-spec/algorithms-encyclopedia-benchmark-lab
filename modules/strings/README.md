# Strings — Algorithms Encyclopedia, Module 4/8

Pure Python 3 stdlib, implemented from scratch. No third-party packages.

## Contents

| File | What | Time | Extra space |
|---|---|---|---|
| `naive.py` | Naive search (test oracle) | O(n·m) worst, O(n) expected random | O(1) |
| `kmp.py` | KMP, prefix function, borders, period, full automaton | O(n+m); automaton O(m·σ) build | O(m) |
| `z_algorithm.py` | Z-array, Z search | O(n+m) | O(n+m) |
| `rabin_karp.py` | Rabin-Karp rolling hash (verified hits) | O(n+m) expected, O(n·m) adversarial | O(1) |
| `boyer_moore_horspool.py` | BMH bad-character shifts | O(n·m) worst, sublinear in practice | O(min(m,σ)) |
| `aho_corasick.py` | Multi-pattern search, failure + output links | O(n + Σmᵢ + matches) | O(Σmᵢ) |
| `suffix_array.py` | SA doubling + radix sort, Kasai LCP, index queries | O(n log n) build, O(m log n) query | O(n) |
| `suffix_automaton.py` | SAM: membership, occurrence count, distinct substrings, LCS, shortest absent | O(n) build, O(m) query | O(n) states ≤ 2n−1 |
| `trie.py` | Trie: insert/delete, autocomplete, wildcard `.` search, prefix counts | O(m) per word op | O(total distinct prefixes) |
| `edit_distance.py` | Levenshtein + alignment traceback, Damerau (OSA), Hamming, LCS | O(n·m) | O(min(n,m)) distance, O(n·m) alignment |
| `manacher.py` | All palindromic radii, longest/count, O(1) palindrome queries | O(n) build | O(n) |
| `string_hashing.py` | Double polynomial hash, O(1) substring equality, O(log n) LCP | O(n) build, O(1) query | O(n) |
| `booth.py` | Booth minimal/maximal rotation, rotation equivalence | O(n) | O(n) |
| `coding.py` | Run-length encoding (str + bytes), Huffman coding (+ bit packing) | RLE O(n); Huffman O(σ log σ) build | O(n) / O(σ) |
| `visualizer.py` | SVG/HTML: KMP automaton + failure links, Aho-Corasick trie + failure links | — | — |
| `bench.py` | 1 MB text benchmark vs naive → `results.json` | — | — |
| `tests/test_strings.py` | Property tests vs naive/brute-force oracles | — | — |

n = text length, m = pattern length, σ = alphabet size.

## Conventions

- Overlapping occurrences are always reported (`"aa"` in `"aaaa"` → `[0,1,2]`).
- An empty pattern matches at every position `0..len(text)`, mirroring
  `str.count("")`. Exception: Aho-Corasick ignores empty patterns, and
  `minimal_rotation_index("")` is `-1`.
- Rabin-Karp and double-hash search verify hash hits character by
  character, so results are exact (Las Vegas), never probabilistic.
  `DoubleHash.equal` / `lcp` alone are Monte Carlo (~1e-18 collision
  probability with the two ~1e9 prime moduli).

## Complexity proof notes (summary; full notes in each module docstring)

- **KMP / Aho-Corasick** — amortised potential argument: matched length
  (trie depth) rises ≤1 per text character, every failure-link step
  strictly lowers it, so total fallbacks are O(n).
- **Z-algorithm / Manacher** — the rightmost box/palindrome `[l, r]`
  only moves right; mirror values give free lower bounds, so direct
  comparisons happen only beyond `r`: O(n) total.
- **Rabin-Karp** — distinct strings differ by a non-zero polynomial of
  degree < m, with < m roots mod a prime (Schwartz–Zippel), so a random
  base collides with probability < m/MOD per window.
- **Boyer-Moore-Horspool** — a shift never skips a possible match: the
  text character under the pattern's last slot would have to occur in
  `pattern[:-1]` at a position where it does not.
- **Suffix array** — doubling ranks + two counting-sort passes per
  round: O(n) per round, O(log n) rounds. **Kasai**: LCP with the
  previous suffix drops by ≤1 per step, so the scan pointer is O(n).
- **Suffix automaton** — ≤2 states added per character (new `last` +
  at most one clone) ⇒ ≤2n−1 states; suffix-link walks amortise to O(n).
- **Edit distance** — optimal substructure on the last operation;
  Θ(n·m) is essentially optimal under SETH (Backurs–Indyk 2015).
- **Booth** — on a mismatch, the losing candidate and every start up to
  the mismatch point are eliminated at once; no start is reconsidered.
- **Huffman** — exchange argument: the two rarest symbols are siblings
  at maximum depth in some optimal tree; merge and induct. Expected
  length L satisfies H ≤ L < H+1 for entropy H.

## Usage

The package is imported as `strings` with `modules/` on `sys.path`:

```python
import sys; sys.path.insert(0, "mega5/02_algorithms/modules")
from strings import kmp_search, AhoCorasick, SuffixAutomaton

kmp_search("ababab", "abab")                 # [0, 2]
AhoCorasick(["he", "she"]).search("ushers")  # [(1, 1, 'she'), (2, 0, 'he')]
SuffixAutomaton("banana").count_occurrences("ana")  # 2
```

## Tests, benchmark, visualizer

```bash
cd mega5/02_algorithms/modules/strings
python3 tests/test_strings.py        # property tests vs naive (seeded)
python3 -m doctest kmp.py z_algorithm.py  # doctests (any module file works)
python3 bench.py                     # 1 MB corpora vs naive -> results.json
python3 visualizer.py                # -> visualizer.html, kmp_automaton.svg, aho_corasick.svg
```

Property tests cover random alphabets of sizes 1, 2, 3, 4, 26 and a
mixed Unicode/control alphabet, exhaustive binary-alphabet texts up to
length 7 against patterns up to length 4, and brute-force oracles for
suffix array/LCP, SAM distinct substrings, Manacher radii, edit
distance/alignment, Booth rotations, trie vs `set`, and Huffman/RLE
round-trips with entropy bounds.

Benchmark notes: two deterministic 1,000,000-character corpora
(random over `abcd` with a planted length-20 pattern, and
English-like word salad), patterns of length 5–20, median of 3 runs,
every result verified identical to naive before timing is accepted.
The naive baseline is the pure-Python textbook loop, not `str.find`
(C two-way algorithm) — the comparison is algorithmic, within one
runtime. Suffix-array construction is timed on a 50k prefix (stated in
`results.json`) because pure-Python O(n log n) construction on 1 MB
would dominate the benchmark; all search algorithms run on the full
1 MB.
