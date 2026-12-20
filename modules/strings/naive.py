"""Naive string matching -- the reference oracle for every property test.

The naive algorithm tries every alignment of the pattern against the text
and compares character by character until a mismatch or a full match.

Complexity
----------
Time:  O(n * m) worst case, where n = len(text), m = len(pattern).
       The worst case is real: text = "a" * n, pattern = "a" * (m-1) + "b"
       forces m comparisons at almost every one of the n alignments.
       Expected time on random text over an alphabet of size sigma is
       O(n * (1 + 1/sigma + 1/sigma**2 + ...)) = O(n), because a mismatch
       usually occurs at the first character.
Space: O(1) extra (besides the output list).

Convention used throughout this package
---------------------------------------
An empty pattern matches at every position ``0..len(text)`` inclusive,
mirroring ``str.count("") == len(text) + 1``.  Overlapping occurrences are
always reported: ``naive_search("aaa", "aa") == [0, 1]``.
"""

from __future__ import annotations


def naive_search(text: str, pattern: str) -> list[int]:
    """Return the start index of every (possibly overlapping) occurrence.

    >>> naive_search("ababab", "abab")
    [0, 2]
    >>> naive_search("aaaa", "aa")
    [0, 1, 2]
    >>> naive_search("abc", "")
    [0, 1, 2, 3]
    >>> naive_search("", "a")
    []
    """
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1))
    if m > n:
        return []
    occurrences: list[int] = []
    append = occurrences.append
    for start in range(n - m + 1):
        j = 0
        while j < m and text[start + j] == pattern[j]:
            j += 1
        if j == m:
            append(start)
    return occurrences


def naive_count(text: str, pattern: str) -> int:
    """Number of (possibly overlapping) occurrences of ``pattern``."""
    return len(naive_search(text, pattern))


def naive_find(text: str, pattern: str) -> int:
    """First occurrence index, or -1.  Mirrors ``str.find`` semantics."""
    hits = naive_search(text, pattern)
    return hits[0] if hits else -1
