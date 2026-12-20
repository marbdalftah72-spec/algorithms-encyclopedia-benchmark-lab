"""Property tests: every algorithm checked against a naive oracle.

Random tests use fixed seeds (deterministic, reproducible failures) and
several alphabet sizes -- size 1 and 2 alphabets are where overlapping
matches, borders and failure links actually get exercised; size 26
mostly tests the no-match path.  Run with either:

    python -m pytest tests/test_strings.py     (from the strings dir)
    python -m unittest discover -s tests       (from the strings dir)
    python tests/test_strings.py
"""

from __future__ import annotations

import itertools
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # modules/

from strings import (  # noqa: E402
    AhoCorasick,
    DoubleHash,
    HuffmanCode,
    PalindromeIndex,
    SuffixArrayIndex,
    SuffixAutomaton,
    Trie,
    alignment_cost,
    apply_alignment,
    are_rotations,
    automaton_search,
    bmh_search,
    borders,
    build_automaton,
    count_palindromic_substrings,
    damerau_levenshtein,
    edit_alignment,
    edit_distance,
    failure_links,
    hamming_distance,
    hash_string,
    is_repetition,
    kmp_search,
    lcp_array,
    lcs_length,
    longest_common_prefix,
    longest_common_substring,
    longest_palindromic_substring,
    manacher_even,
    manacher_odd,
    maximal_rotation,
    minimal_rotation,
    minimal_rotation_index,
    naive_count,
    naive_search,
    polynomial_hash,
    prefix_function,
    rabin_karp_search,
    rabin_karp_search_stats,
    rle_decode,
    rle_decode_bytes,
    rle_encode,
    rle_encode_bytes,
    shortest_period,
    suffix_array,
    z_function,
    z_search,
)
from strings.rabin_karp import RollingHash  # noqa: E402
from strings.visualizer import (  # noqa: E402
    aho_corasick_svg,
    kmp_automaton_svg,
    render_html,
)

ALPHABETS = ["a", "ab", "abc", "abcd", "abcdefghijklmnopqrstuvwxyz", "aA0 #\x00é"]
SINGLE_PATTERN_SEARCHES = [
    kmp_search,
    z_search,
    rabin_karp_search,
    bmh_search,
    automaton_search,
]


def random_string(rng: random.Random, alphabet: str, max_len: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randrange(max_len + 1)))


def all_strings(alphabet: str, max_len: int):
    for length in range(max_len + 1):
        for chars in itertools.product(alphabet, repeat=length):
            yield "".join(chars)


class TestSinglePatternSearch(unittest.TestCase):
    def test_random_vs_naive(self) -> None:
        rng = random.Random(20261218)
        for alphabet in ALPHABETS:
            for _ in range(300):
                text = random_string(rng, alphabet, 60)
                # Half the time carve the pattern out of the text so
                # matches (often overlapping) actually occur.
                if text and rng.random() < 0.5:
                    start = rng.randrange(len(text))
                    pattern = text[start : start + rng.randrange(8)]
                else:
                    pattern = random_string(rng, alphabet, 8)
                expected = naive_search(text, pattern)
                for search in SINGLE_PATTERN_SEARCHES:
                    with self.subTest(search=search.__name__, text=text, pattern=pattern):
                        self.assertEqual(search(text, pattern), expected)
                self.assertEqual(DoubleHash(text).find_pattern(pattern), expected)
                self.assertEqual(SuffixArrayIndex(text).search(pattern), expected)
                self.assertEqual(
                    SuffixAutomaton(text).count_occurrences(pattern), len(expected)
                )

    def test_exhaustive_binary_alphabet(self) -> None:
        texts = list(all_strings("ab", 7))
        patterns = list(all_strings("ab", 4))
        for text in texts:
            index = SuffixArrayIndex(text)
            sam = SuffixAutomaton(text)
            for pattern in patterns:
                expected = naive_search(text, pattern)
                for search in SINGLE_PATTERN_SEARCHES:
                    self.assertEqual(search(text, pattern), expected)
                self.assertEqual(index.search(pattern), expected)
                self.assertEqual(sam.count_occurrences(pattern), len(expected))

    def test_edge_cases(self) -> None:
        for search in SINGLE_PATTERN_SEARCHES + [naive_search]:
            self.assertEqual(search("", ""), [0])
            self.assertEqual(search("", "a"), [])
            self.assertEqual(search("abc", ""), [0, 1, 2, 3])
            self.assertEqual(search("ab", "abc"), [])
            self.assertEqual(search("aaaa", "aa"), [0, 1, 2])

    def test_rabin_karp_spurious_hits_are_verified(self) -> None:
        # A modulus of 1 makes every window hash-collide; verification
        # must still return exactly the true matches.
        hits, spurious = rabin_karp_search_stats("abcababc", "abc", mod=1)
        self.assertEqual(hits, [0, 5])
        self.assertGreater(spurious, 0)
        hits, spurious = rabin_karp_search_stats("aaaa", "aa", mod=7)
        self.assertEqual(hits, [0, 1, 2])

    def test_rolling_hash_matches_direct_hash(self) -> None:
        rng = random.Random(7)
        for _ in range(100):
            text = random_string(rng, "abcd", 40)
            if len(text) < 5:
                continue
            roller = RollingHash(text, 5)
            for start in range(len(text) - 4):
                self.assertEqual(roller.hash, polynomial_hash(text[start : start + 5]))
                if start < len(text) - 5:
                    roller.advance()


class TestPrefixAndZ(unittest.TestCase):
    def test_prefix_function_brute_force(self) -> None:
        rng = random.Random(11)
        for alphabet in ALPHABETS[:4]:
            for _ in range(200):
                s = random_string(rng, alphabet, 30)
                pi = prefix_function(s)
                for i, value in enumerate(pi):
                    prefix = s[: i + 1]
                    # Longest proper border; k=0 always qualifies.
                    expected = max(
                        (k for k in range(len(prefix)) if prefix[:k] == prefix[-k:] if k),
                        default=0,
                    )
                    self.assertEqual(value, expected, (s, i))

    def test_z_function_brute_force(self) -> None:
        rng = random.Random(12)
        for alphabet in ALPHABETS[:4]:
            for _ in range(200):
                s = random_string(rng, alphabet, 30)
                z = z_function(s)
                self.assertEqual(len(z), len(s))
                for i in range(1, len(s)):
                    k = 0
                    while i + k < len(s) and s[k] == s[i + k]:
                        k += 1
                    self.assertEqual(z[i], k, (s, i))

    def test_borders_period_repetition(self) -> None:
        self.assertEqual(borders("ababab"), [4, 2, 0])
        self.assertEqual(shortest_period("abcabcab"), 3)
        self.assertTrue(is_repetition("abcabc"))
        self.assertFalse(is_repetition("abcab"))
        self.assertFalse(is_repetition("a"))
        rng = random.Random(13)
        for _ in range(200):
            s = random_string(rng, "ab", 20)
            if not s:
                continue
            period = shortest_period(s)
            self.assertTrue(all(s[i] == s[i - period] for i in range(period, len(s))))

    def test_automaton_transitions(self) -> None:
        rng = random.Random(14)
        for _ in range(100):
            pattern = random_string(rng, "abc", 8) or "a"
            trans = build_automaton(pattern, "abc")
            self.assertEqual(len(trans), len(pattern) + 1)
            self.assertEqual(failure_links(pattern)[1:], prefix_function(pattern))
            # Feeding any text: state = longest pattern prefix that is a
            # suffix of the text so far (capped at len(pattern)).
            text = random_string(rng, "abc", 30)
            state = 0
            for i, ch in enumerate(text):
                state = trans[state][ch]
                consumed = text[: i + 1]
                expected = max(
                    k
                    for k in range(min(len(pattern), len(consumed)) + 1)
                    if consumed.endswith(pattern[:k])
                )
                self.assertEqual(state, expected, (pattern, consumed))


class TestAhoCorasick(unittest.TestCase):
    def test_random_vs_naive(self) -> None:
        rng = random.Random(21)
        for alphabet in ALPHABETS[:4]:
            for _ in range(200):
                text = random_string(rng, alphabet, 50)
                patterns = [random_string(rng, alphabet, 5) or "a" for _ in range(6)]
                ac = AhoCorasick(patterns)
                got = sorted((start, idx) for start, idx, _ in ac.search(text))
                expected = sorted(
                    (start, idx)
                    for idx, pattern in enumerate(patterns)
                    for start in naive_search(text, pattern)
                )
                self.assertEqual(got, expected, (text, patterns))
                self.assertEqual(
                    ac.count_per_pattern(text),
                    [naive_count(text, p) for p in patterns],
                )

    def test_classic_example_and_duplicates(self) -> None:
        ac = AhoCorasick(["he", "she", "his", "hers"])
        self.assertEqual(
            sorted(ac.search("ushers")),
            [(1, 1, "she"), (2, 0, "he"), (2, 3, "hers")],
        )
        dup = AhoCorasick(["aa", "aa"])
        self.assertEqual(sorted(dup.search("aaa")), [(0, 0, "aa"), (0, 1, "aa"),
                                                      (1, 0, "aa"), (1, 1, "aa")])
        self.assertTrue(ac.contains_any("xxhisxx"))
        self.assertFalse(ac.contains_any("xyz"))
        # Empty patterns are ignored by design.
        self.assertEqual(AhoCorasick(["", "a"]).search("a"), [(0, 1, "a")])


class TestSuffixArray(unittest.TestCase):
    def test_random_vs_sorted_suffixes(self) -> None:
        rng = random.Random(31)
        for alphabet in ALPHABETS:
            for _ in range(150):
                s = random_string(rng, alphabet, 40)
                sa = suffix_array(s)
                self.assertEqual(sa, sorted(range(len(s)), key=lambda i: s[i:]), s)
                lcp = lcp_array(s, sa)
                self.assertEqual(len(lcp), len(s))
                for i in range(1, len(s)):
                    a, b = s[sa[i - 1] :], s[sa[i] :]
                    k = 0
                    while k < min(len(a), len(b)) and a[k] == b[k]:
                        k += 1
                    self.assertEqual(lcp[i], k, s)

    def test_index_queries(self) -> None:
        rng = random.Random(32)
        for _ in range(100):
            s = random_string(rng, "abc", 30)
            index = SuffixArrayIndex(s)
            substrings = {s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1)}
            self.assertEqual(index.distinct_substrings(), len(substrings))
            repeated = index.longest_repeated_substring()
            if repeated:
                self.assertGreaterEqual(naive_count(s, repeated), 2)
                longest = max(
                    (len(t) for t in substrings if naive_count(s, t) >= 2), default=0
                )
                self.assertEqual(len(repeated), longest)
            else:
                self.assertTrue(all(naive_count(s, t) < 2 for t in substrings))

    def test_longest_common_substring(self) -> None:
        self.assertEqual(longest_common_substring("abcdef", "zcdem"), "cde")
        self.assertEqual(longest_common_substring("", "abc"), "")
        rng = random.Random(33)
        for _ in range(100):
            a = random_string(rng, "abc", 20)
            b = random_string(rng, "abc", 20)
            got = longest_common_substring(a, b)
            self.assertIn(got, a if got else "x")
            self.assertIn(got, b if got else "x")
            best = max(
                (j - i for i in range(len(a)) for j in range(i, len(a) + 1)
                 if a[i:j] in b),
                default=0,
            )
            self.assertEqual(len(got), best, (a, b))


class TestSuffixAutomaton(unittest.TestCase):
    def test_random_vs_brute_force(self) -> None:
        rng = random.Random(41)
        for alphabet in ALPHABETS[:4]:
            for _ in range(120):
                s = random_string(rng, alphabet, 25)
                sam = SuffixAutomaton(s)
                # <= 2n-1 states for n >= 2; n=0 -> 1 state, n=1 -> 2.
                self.assertLessEqual(len(sam.states), max(2, 2 * len(s) - 1))
                substrings = {s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1)}
                self.assertEqual(sam.distinct_substrings(), len(substrings), s)
                for pattern in [random_string(rng, alphabet, 5) for _ in range(10)]:
                    self.assertEqual(sam.contains(pattern), pattern in s or pattern == "")
                    self.assertEqual(
                        sam.count_occurrences(pattern), naive_count(s, pattern)
                    )

    def test_longest_common_and_repeated(self) -> None:
        rng = random.Random(42)
        for _ in range(100):
            a = random_string(rng, "abc", 20)
            b = random_string(rng, "abc", 20)
            got = SuffixAutomaton(a).longest_common_substring(b)
            self.assertEqual(len(got), len(longest_common_substring(a, b)), (a, b))
            repeated = SuffixAutomaton(a).longest_repeated_substring(a)
            self.assertEqual(
                len(repeated), len(SuffixArrayIndex(a).longest_repeated_substring())
            )
            if repeated:
                self.assertGreaterEqual(naive_count(a, repeated), 2)

    def test_shortest_absent_and_incremental(self) -> None:
        sam = SuffixAutomaton("ab")
        self.assertEqual(sam.shortest_absent_substring("ab"), "aa")
        self.assertEqual(SuffixAutomaton("").shortest_absent_substring("ab"), "a")
        built = SuffixAutomaton()
        for ch in "banana":
            built.extend(ch)
        self.assertEqual(built.count_occurrences("ana"), 2)
        self.assertEqual(built.distinct_substrings(), 15)


class TestTrie(unittest.TestCase):
    def test_random_vs_set(self) -> None:
        rng = random.Random(51)
        words = [random_string(rng, "abc", 6) for _ in range(200)]
        trie = Trie(words)
        unique = set(words)
        self.assertEqual(len(trie), len(unique))
        self.assertEqual(trie.words(), sorted(unique))
        for _ in range(200):
            probe = random_string(rng, "abc", 6)
            self.assertEqual(trie.search(probe), probe in unique)
            self.assertEqual(trie.count_word(probe), words.count(probe))
            self.assertEqual(
                trie.autocomplete(probe),
                sorted(w for w in unique if w.startswith(probe)),
            )
            self.assertEqual(
                trie.count_with_prefix(probe),
                sum(1 for w in words if w.startswith(probe)),
            )
            self.assertEqual(
                trie.starts_with(probe),
                any(w.startswith(probe) for w in unique) or probe == "",
            )

    def test_delete_and_wildcard(self) -> None:
        trie = Trie(["cat", "cut", "cot", "dog", "cat"])
        self.assertEqual(trie.wildcard_search("c.t"), ["cat", "cot", "cut"])
        self.assertEqual(trie.wildcard_search("..."), ["cat", "cot", "cut", "dog"])
        self.assertTrue(trie.delete("cat"))  # one copy remains
        self.assertTrue(trie.search("cat"))
        self.assertTrue(trie.delete("cat"))
        self.assertFalse(trie.search("cat"))
        self.assertFalse(trie.delete("cat"))
        self.assertEqual(trie.autocomplete("c"), ["cot", "cut"])
        self.assertEqual(trie.longest_prefix_of("cutting"), "cut")
        self.assertEqual(longest_common_prefix(["flower", "flow", "flight"]), "fl")
        self.assertEqual(longest_common_prefix([]), "")
        self.assertEqual(longest_common_prefix(["abc", "abc"]), "abc")


class TestEditDistance(unittest.TestCase):
    @staticmethod
    def brute(a: str, b: str) -> int:
        # Exponential reference via recursion on small inputs only.
        from functools import lru_cache

        @lru_cache(maxsize=None)
        def go(i: int, j: int) -> int:
            if i == len(a):
                return len(b) - j
            if j == len(b):
                return len(a) - i
            return min(
                go(i + 1, j) + 1,
                go(i, j + 1) + 1,
                go(i + 1, j + 1) + (a[i] != b[j]),
            )

        return go(0, 0)

    def test_random_vs_brute_and_alignment(self) -> None:
        rng = random.Random(61)
        for _ in range(300):
            a = random_string(rng, "abc", 9)
            b = random_string(rng, "abc", 9)
            expected = self.brute(a, b)
            self.assertEqual(edit_distance(a, b), expected, (a, b))
            self.assertEqual(edit_distance(b, a), expected)  # symmetry
            distance, steps = edit_alignment(a, b)
            self.assertEqual(distance, expected)
            self.assertEqual(apply_alignment(a, steps), b)
            self.assertEqual(alignment_cost(steps), expected)
            # Triangle inequality spot check with a third string.
            c = random_string(rng, "abc", 9)
            self.assertLessEqual(
                edit_distance(a, c), edit_distance(a, b) + edit_distance(b, c)
            )

    def test_known_values(self) -> None:
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(hamming_distance("karolin", "kathrin"), 3)
        with self.assertRaises(ValueError):
            hamming_distance("ab", "abc")
        self.assertEqual(damerau_levenshtein("ab", "ba"), 1)
        self.assertEqual(lcs_length("abcde", "ace"), 3)
        rng = random.Random(62)
        for _ in range(100):
            a = random_string(rng, "abc", 10)
            b = random_string(rng, "abc", 10)
            # Insert/delete-only distance identity.
            self.assertLessEqual(edit_distance(a, b), len(a) + len(b) - 2 * lcs_length(a, b))


class TestManacher(unittest.TestCase):
    def test_random_vs_brute_force(self) -> None:
        rng = random.Random(71)
        for alphabet in ALPHABETS[:4]:
            for _ in range(150):
                s = random_string(rng, alphabet, 30)
                palindromes = [
                    s[i:j]
                    for i in range(len(s))
                    for j in range(i + 1, len(s) + 1)
                    if s[i:j] == s[i:j][::-1]
                ]
                self.assertEqual(count_palindromic_substrings(s), len(palindromes), s)
                longest = longest_palindromic_substring(s)
                self.assertEqual(longest, longest[::-1])
                self.assertEqual(
                    len(longest), max((len(p) for p in palindromes), default=0), s
                )
                index = PalindromeIndex(s)
                for i in range(len(s) + 1):
                    for j in range(i, len(s) + 1):
                        self.assertEqual(
                            index.is_palindrome(i, j), s[i:j] == s[i:j][::-1], (s, i, j)
                        )
                # Radii sanity: d1[i] palindromes centred at i, etc.
                for i, radius in enumerate(manacher_odd(s)):
                    piece = s[i - radius + 1 : i + radius]
                    self.assertEqual(piece, piece[::-1])
                for i, radius in enumerate(manacher_even(s)):
                    piece = s[i - radius : i + radius]
                    self.assertEqual(piece, piece[::-1])


class TestHashing(unittest.TestCase):
    def test_random_substring_equality_and_lcp(self) -> None:
        rng = random.Random(81)
        for _ in range(150):
            s = random_string(rng, "abcd", 40)
            hashed = DoubleHash(s)
            for _ in range(30):
                l1 = rng.randrange(len(s) + 1)
                r1 = rng.randrange(l1, len(s) + 1)
                l2 = rng.randrange(len(s) + 1)
                r2 = l2 + (r1 - l1)
                if r2 > len(s):
                    continue
                self.assertEqual(
                    hashed.equal(l1, r1, l2, r2), s[l1:r1] == s[l2:r2], s
                )
                self.assertEqual(hashed.hash(l1, r1), hash_string(s[l1:r1]))
            for _ in range(20):
                if not s:
                    break
                i, j = rng.randrange(len(s)), rng.randrange(len(s))
                k = 0
                while i + k < len(s) and j + k < len(s) and s[i + k] == s[j + k]:
                    k += 1
                self.assertEqual(hashed.lcp(i, j), k, (s, i, j))

    def test_distinct_substring_count(self) -> None:
        hashed = DoubleHash("banana")
        self.assertEqual(hashed.count_distinct_substrings_of_length(3), 3)  # ban ana nan
        self.assertEqual(hashed.count_distinct_substrings_of_length(0), 0)
        self.assertEqual(hashed.count_distinct_substrings_of_length(99), 0)


class TestBooth(unittest.TestCase):
    def test_random_vs_brute_force(self) -> None:
        rng = random.Random(91)
        for alphabet in ALPHABETS[:5]:
            for _ in range(200):
                s = random_string(rng, alphabet, 25)
                if not s:
                    self.assertEqual(minimal_rotation(s), "")
                    self.assertEqual(minimal_rotation_index(s), -1)
                    continue
                rotations = [s[i:] + s[:i] for i in range(len(s))]
                self.assertEqual(minimal_rotation(s), min(rotations), s)
                self.assertEqual(rotations[minimal_rotation_index(s)], min(rotations))
                self.assertEqual(maximal_rotation(s), max(rotations), s)
                rotated = rotations[rng.randrange(len(s))]
                self.assertTrue(are_rotations(s, rotated))
                self.assertFalse(are_rotations(s, s + "x"))


class TestCoding(unittest.TestCase):
    def test_rle_round_trip(self) -> None:
        rng = random.Random(101)
        for _ in range(200):
            s = "".join(rng.choice("aabbbc") for _ in range(rng.randrange(60)))
            self.assertEqual(rle_decode(rle_encode(s)), s)
            data = bytes(rng.choice(b"\x00\x00\x01\x02\xff") for _ in range(rng.randrange(300)))
            self.assertEqual(rle_decode_bytes(rle_encode_bytes(data)), data)
        self.assertEqual(rle_decode_bytes(rle_encode_bytes(b"a" * 600)), b"a" * 600)
        with self.assertRaises(ValueError):
            rle_decode([("a", 0)])
        with self.assertRaises(ValueError):
            rle_decode_bytes(b"\x01")

    def test_huffman_round_trip_and_bounds(self) -> None:
        rng = random.Random(102)
        for _ in range(100):
            alphabet = "abcdef"[: rng.randrange(1, 7)]
            text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 200)))
            code = HuffmanCode.from_text(text)
            bits = code.encode(text)
            self.assertEqual(code.decode(bits), text)
            packed, bit_length = code.encode_packed(text)
            self.assertEqual(bit_length, len(bits))
            self.assertEqual(code.decode_packed(packed, bit_length), text)
            self.assertTrue(code.is_prefix_free())
            # Entropy bound H <= L < H + 1 (for >= 2 symbols; a single
            # symbol gets a 1-bit code here, so L = 1 while H = 0).
            if len(code.frequencies) >= 2:
                self.assertLessEqual(code.entropy(), code.average_code_length() + 1e-9)
                self.assertLess(code.average_code_length(), code.entropy() + 1)
            # Huffman never worse than fixed-length coding (for >=2 symbols
            # the optimal prefix code beats ceil(log2 sigma) average only
            # when frequencies are skewed; the safe bound is L <= that
            # fixed length when all symbols appear... use the weaker
            # universally-true bound L < log2(sigma) + 1 via entropy.)
        single = HuffmanCode.from_text("aaaa")
        self.assertEqual(single.encode("aaa"), "000")
        self.assertEqual(single.decode("000"), "aaa")
        with self.assertRaises(ValueError):
            HuffmanCode({})
        with self.assertRaises(KeyError):
            HuffmanCode.from_text("ab").encode("abc")
        with self.assertRaises(ValueError):
            HuffmanCode.from_text("ab").decode("2")


class TestVisualizer(unittest.TestCase):
    def test_svg_and_html_well_formed_enough(self) -> None:
        svg = kmp_automaton_svg("ababaca")
        self.assertTrue(svg.startswith("<svg"))
        self.assertIn("failure link", svg)
        self.assertEqual(svg.count("<circle"), 8 + 1)  # 8 states + accept ring
        ac_svg = aho_corasick_svg(["he", "she", "his", "hers"])
        self.assertTrue(ac_svg.startswith("<svg"))
        self.assertIn("output", ac_svg)
        page = render_html()
        self.assertIn("<!DOCTYPE html>", page)
        self.assertEqual(page.count("<svg"), 2)
        self.assertIn("<table>", page)
        # Escaping: hostile pattern characters cannot inject markup.
        hostile = kmp_automaton_svg("<script>")
        self.assertNotIn("<script>", hostile.replace("&lt;script&gt;", ""))
        self.assertIn("&lt;", hostile)


if __name__ == "__main__":
    unittest.main(verbosity=2)
