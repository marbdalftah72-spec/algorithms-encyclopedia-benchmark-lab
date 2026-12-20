"""Manacher's algorithm -- all maximal palindromic radii in O(n).

``d1[i]`` = number of odd-length palindromes centred at i (equivalently
the radius count: the longest spans ``s[i-d1[i]+1 : i+d1[i]]``).
``d2[i]`` = number of even-length palindromes centred between i-1 and i
(longest spans ``s[i-d2[i] : i+d2[i]]``).

The algorithm keeps the palindrome reaching furthest right, [l, r].
For a centre i inside it, the mirror centre's radius gives a free
lower bound (capped at the boundary), so characters are only compared
beyond r.  Since r moves right at most n times and each centre causes
at most one failed comparison, total comparisons are O(n) -- the same
Z-box argument as the Z-algorithm, applied to palindromes.  Space O(n).
"""

from __future__ import annotations


def manacher_odd(s: str) -> list[int]:
    """Odd radii counts d1.

    >>> manacher_odd("aaa")
    [1, 2, 1]
    >>> manacher_odd("abc")
    [1, 1, 1]
    """
    n = len(s)
    d1 = [0] * n
    l, r = 0, -1  # rightmost palindrome found so far is s[l:r+1]
    for i in range(n):
        k = 1 if i > r else min(d1[l + r - i], r - i + 1)
        while i - k >= 0 and i + k < n and s[i - k] == s[i + k]:
            k += 1
        d1[i] = k
        if i + k - 1 > r:
            l, r = i - k + 1, i + k - 1
    return d1


def manacher_even(s: str) -> list[int]:
    """Even radii counts d2.

    >>> manacher_even("aaaa")
    [0, 1, 2, 1]
    >>> manacher_even("abba")
    [0, 0, 2, 0]
    """
    n = len(s)
    d2 = [0] * n
    l, r = 0, -1
    for i in range(n):
        k = 0 if i > r else min(d2[l + r - i + 1], r - i + 1)
        while i - k - 1 >= 0 and i + k < n and s[i - k - 1] == s[i + k]:
            k += 1
        d2[i] = k
        if i + k - 1 > r:
            l, r = i - k, i + k - 1
    return d2


def longest_palindromic_substring(s: str) -> str:
    """A longest palindromic substring; earliest start wins ties.

    >>> longest_palindromic_substring("babad")
    'bab'
    >>> longest_palindromic_substring("cbbd")
    'bb'
    >>> longest_palindromic_substring("")
    ''
    """
    if not s:
        return ""
    d1, d2 = manacher_odd(s), manacher_even(s)
    best_start, best_len = 0, 1
    for i, radius in enumerate(d1):
        length = 2 * radius - 1
        start = i - radius + 1
        if length > best_len or (length == best_len and start < best_start):
            best_start, best_len = start, length
    for i, radius in enumerate(d2):
        length = 2 * radius
        start = i - radius
        if length > best_len or (length == best_len and start < best_start):
            best_start, best_len = start, length
    return s[best_start : best_start + best_len]


def count_palindromic_substrings(s: str) -> int:
    """Number of palindromic substrings, counted with multiplicity.

    Every centre contributes exactly its radius count, so the answer is
    sum(d1) + sum(d2).  O(n).

    >>> count_palindromic_substrings("aaa")
    6
    >>> count_palindromic_substrings("abc")
    3
    """
    return sum(manacher_odd(s)) + sum(manacher_even(s))


class PalindromeIndex:
    """O(n) preprocessing, O(1) 'is s[l:r] a palindrome?' queries."""

    def __init__(self, s: str) -> None:
        self.s = s
        self.d1 = manacher_odd(s)
        self.d2 = manacher_even(s)

    def is_palindrome(self, l: int, r: int) -> bool:
        """True iff the half-open slice s[l:r] is a palindrome."""
        if not (0 <= l <= r <= len(self.s)):
            raise IndexError("slice out of range")
        length = r - l
        if length <= 1:
            return True
        if length % 2 == 1:
            centre = (l + r - 1) // 2
            return self.d1[centre] >= (length + 1) // 2
        centre = (l + r) // 2  # d2 index: centre between centre-1, centre
        return self.d2[centre] >= length // 2
