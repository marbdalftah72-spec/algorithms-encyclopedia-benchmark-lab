"""Suffix array (O(n log n) doubling + radix sort) and LCP (Kasai).

The suffix array SA of ``s`` lists the starting positions of all
suffixes in lexicographic order.  The doubling algorithm maintains, for
each position, the rank of the length-k prefix of its suffix.  Sorting
by the pair (rank[i], rank[i+k]) -- two counting-sort passes, O(n) --
yields ranks for length 2k.  After O(log n) rounds k exceeds n and the
ranks are a total order: the suffix array.

Complexity: O(n log n) time, O(n) space.  (SA-IS achieves O(n); the
doubling algorithm is the standard practical O(n log n).)

Kasai's algorithm computes the LCP array (longest common prefix of
adjacent suffixes in SA order) in O(n): walking suffixes in text order,
the LCP with the previous suffix in SA order can drop by at most one
per step, so the comparison pointer ``h`` moves O(n) times in total.
"""

from __future__ import annotations


def _counting_sort(sa: list[int], rank: list[int], k: int, max_rank: int) -> list[int]:
    """Sort ``sa`` by key rank[i+k] (missing = -1, sorts first).  O(n)."""
    n = len(sa)
    # Keys shifted by +1 so the sentinel -1 becomes bucket 0.
    size = max_rank + 2
    count = [0] * size
    for i in sa:
        key = rank[i + k] + 1 if i + k < n else 0
        count[key] += 1
    total = 0
    for i in range(size):
        count[i], total = total, total + count[i]
    out = [0] * n
    for i in sa:
        key = rank[i + k] + 1 if i + k < n else 0
        out[count[key]] = i
        count[key] += 1
    return out


def suffix_array(s: str) -> list[int]:
    """Suffix array of ``s``.

    >>> suffix_array("banana")
    [5, 3, 1, 0, 4, 2]
    >>> suffix_array("")
    []
    >>> suffix_array("aaaa")
    [3, 2, 1, 0]
    """
    n = len(s)
    if n == 0:
        return []
    sa = list(range(n))
    rank = [ord(c) for c in s]
    tmp = [0] * n
    k = 1
    while True:
        max_rank = max(rank)
        # Radix sort by (rank[i], rank[i+k]): second key, then first.
        sa = _counting_sort(sa, rank, k, max_rank)
        sa = _counting_sort(sa, rank, 0, max_rank)
        tmp[sa[0]] = 0
        r = 0
        for a, b in zip(sa, sa[1:]):
            pair_a = (rank[a], rank[a + k] if a + k < n else -1)
            pair_b = (rank[b], rank[b + k] if b + k < n else -1)
            if pair_a != pair_b:
                r += 1
            tmp[b] = r
        rank = tmp[:]
        if r == n - 1:  # all ranks distinct: total order reached
            return sa
        k <<= 1


def lcp_array(s: str, sa: list[int] | None = None) -> list[int]:
    """Kasai LCP: ``lcp[i]`` = LCP length of suffixes sa[i] and sa[i-1].

    ``lcp[0]`` is 0 by convention.  Length equals ``len(s)``.

    >>> lcp_array("banana")
    [0, 1, 3, 0, 0, 2]
    """
    n = len(s)
    if n == 0:
        return []
    if sa is None:
        sa = suffix_array(s)
    rank = [0] * n
    for i, pos in enumerate(sa):
        rank[pos] = i
    lcp = [0] * n
    h = 0
    for i in range(n):
        r = rank[i]
        if r == 0:
            continue
        j = sa[r - 1]
        while i + h < n and j + h < n and s[i + h] == s[j + h]:
            h += 1
        lcp[r] = h
        if h:
            h -= 1  # the key Kasai observation: drop by at most one
    return lcp


class SuffixArrayIndex:
    """Reusable index over one text: pattern search in O(m log n).

    Binary search over the suffix array finds the interval of suffixes
    having the pattern as a prefix; every suffix in it is an occurrence.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.sa = suffix_array(text)
        self.lcp = lcp_array(text, self.sa)

    def _bounds(self, pattern: str) -> tuple[int, int]:
        """Half-open SA interval [lo, hi) of suffixes starting with pattern."""
        n, m = len(self.text), len(pattern)
        lo, hi = 0, n
        while lo < hi:  # first suffix >= pattern
            mid = (lo + hi) // 2
            if self.text[self.sa[mid] : self.sa[mid] + m] < pattern:
                lo = mid + 1
            else:
                hi = mid
        left = lo
        hi = n
        while lo < hi:  # first suffix > pattern (as a prefix comparison)
            mid = (lo + hi) // 2
            if self.text[self.sa[mid] : self.sa[mid] + m] <= pattern:
                lo = mid + 1
            else:
                hi = mid
        return left, lo

    def search(self, pattern: str) -> list[int]:
        """All occurrence start indices, sorted ascending."""
        if not pattern:
            return list(range(len(self.text) + 1))
        lo, hi = self._bounds(pattern)
        return sorted(self.sa[lo:hi])

    def count(self, pattern: str) -> int:
        """Number of (possibly overlapping) occurrences, O(m log n)."""
        if not pattern:
            return len(self.text) + 1
        lo, hi = self._bounds(pattern)
        return hi - lo

    def longest_repeated_substring(self) -> str:
        """A longest substring occurring at least twice ('' if none).

        The maximum LCP value is the answer's length: adjacent suffixes
        in SA order share the longest prefixes.
        """
        if not self.lcp:
            return ""
        best = max(range(len(self.lcp)), key=lambda i: self.lcp[i])
        length = self.lcp[best]
        if length == 0:
            return ""
        start = self.sa[best]
        return self.text[start : start + length]

    def distinct_substrings(self) -> int:
        """Number of distinct non-empty substrings.

        Each suffix contributes (its length) prefixes, minus those
        already contributed by the previous suffix: exactly its LCP.
        Sum = n(n+1)/2 - sum(lcp).  O(1) given the arrays.
        """
        n = len(self.text)
        return n * (n + 1) // 2 - sum(self.lcp)


def longest_common_substring(a: str, b: str) -> str:
    """A longest string that is a substring of both ``a`` and ``b``.

    Builds the SA of ``a + sentinel + b`` and takes the largest LCP
    between adjacent suffixes coming from different sides.  The
    sentinel is a character smaller than everything (``\\0``) and must
    not occur in either input; if it does, fall back to checking with
    a private-use character, and ultimately to a brute-force-free
    dynamic program is unnecessary -- callers with NUL in both strings
    get a ValueError rather than a wrong answer.
    """
    if not a or not b:
        return ""
    for sentinel in ("\x00", "\x01", "\ue000"):
        if sentinel not in a and sentinel not in b:
            break
    else:
        raise ValueError("inputs contain all candidate sentinels")
    combined = a + sentinel + b
    sa = suffix_array(combined)
    lcp = lcp_array(combined, sa)
    boundary = len(a)  # positions <= boundary are from a (+sentinel)
    best_len, best_pos = 0, 0
    for i in range(1, len(sa)):
        prev, cur = sa[i - 1], sa[i]
        if (prev <= boundary) != (cur <= boundary) and lcp[i] > best_len:
            # Cap at the sentinel: LCP cannot cross it since it is unique.
            best_len, best_pos = lcp[i], cur
    return combined[best_pos : best_pos + best_len]
