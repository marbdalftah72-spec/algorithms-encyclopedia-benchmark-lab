"""Strings module of the Algorithms Encyclopedia (Module 4/8).

Pure Python stdlib, implemented from scratch:

- single-pattern search: naive (oracle), KMP, Z-algorithm, Rabin-Karp,
  Boyer-Moore-Horspool
- multi-pattern search: Aho-Corasick
- indexes / automata: suffix array + Kasai LCP, suffix automaton, trie
- similarity & structure: edit distance + alignment, Manacher,
  double string hashing, Booth minimal rotation
- coding: run-length encoding, Huffman coding
- visualizer: SVG/HTML for the KMP automaton and Aho-Corasick trie

Convention: an empty pattern matches at every position 0..len(text)
(like ``str.count("")``); overlapping occurrences are always reported.
Aho-Corasick ignores empty patterns.  See README.md for the complexity
table and per-algorithm proof notes (also in each module docstring).
"""

from .aho_corasick import AhoCorasick, aho_corasick_search
from .booth import are_rotations, canonical_necklace, maximal_rotation
from .booth import minimal_rotation, minimal_rotation_index
from .boyer_moore_horspool import bmh_count, bmh_find, bmh_search, shift_table
from .coding import HuffmanCode, rle_decode, rle_decode_bytes
from .coding import rle_encode, rle_encode_bytes
from .edit_distance import alignment_cost, apply_alignment
from .edit_distance import damerau_levenshtein, edit_alignment, edit_distance
from .edit_distance import hamming_distance, lcs_length
from .kmp import automaton_search, borders, build_automaton, failure_links
from .kmp import is_repetition, kmp_count, kmp_find, kmp_search
from .kmp import prefix_function, shortest_period
from .manacher import PalindromeIndex, count_palindromic_substrings
from .manacher import longest_palindromic_substring, manacher_even, manacher_odd
from .naive import naive_count, naive_find, naive_search
from .rabin_karp import RollingHash, polynomial_hash
from .rabin_karp import rabin_karp_count, rabin_karp_search
from .rabin_karp import rabin_karp_search_stats
from .string_hashing import DoubleHash, hash_string
from .suffix_array import SuffixArrayIndex, lcp_array, longest_common_substring
from .suffix_array import suffix_array
from .suffix_automaton import SuffixAutomaton
from .trie import Trie, longest_common_prefix
from .z_algorithm import longest_prefix_match, z_count, z_function, z_search

__all__ = [
    "AhoCorasick",
    "DoubleHash",
    "HuffmanCode",
    "PalindromeIndex",
    "RollingHash",
    "SuffixArrayIndex",
    "SuffixAutomaton",
    "Trie",
    "aho_corasick_search",
    "alignment_cost",
    "apply_alignment",
    "are_rotations",
    "automaton_search",
    "bmh_count",
    "bmh_find",
    "bmh_search",
    "borders",
    "build_automaton",
    "canonical_necklace",
    "count_palindromic_substrings",
    "damerau_levenshtein",
    "edit_alignment",
    "edit_distance",
    "failure_links",
    "hamming_distance",
    "hash_string",
    "is_repetition",
    "kmp_count",
    "kmp_find",
    "kmp_search",
    "lcp_array",
    "lcs_length",
    "longest_common_prefix",
    "longest_common_substring",
    "longest_palindromic_substring",
    "longest_prefix_match",
    "manacher_even",
    "manacher_odd",
    "maximal_rotation",
    "minimal_rotation",
    "minimal_rotation_index",
    "naive_count",
    "naive_find",
    "naive_search",
    "polynomial_hash",
    "prefix_function",
    "rabin_karp_count",
    "rabin_karp_search",
    "rabin_karp_search_stats",
    "rle_decode",
    "rle_decode_bytes",
    "rle_encode",
    "rle_encode_bytes",
    "shift_table",
    "shortest_period",
    "suffix_array",
    "z_count",
    "z_function",
    "z_search",
]
