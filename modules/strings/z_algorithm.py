"""The Z-algorithm.

``z[i]`` is the length of the longest prefix of ``s`` that matches the
substring starting at ``i``.  The algorithm maintains the rightmost
Z-box ``[l, r)`` (an interval known to match a prefix).  For a new ``i``
inside the box, ``z[i]`` starts at ``min(r - i, z[i - l])`` for free;
only characters beyond ``r`` are ever compared directly.

Complexity proof sketch
-----------------------
``r`` never moves left and increases at most n times.  Every successful
character comparison extends ``r`` (or is the comparison that ends a
box), and each position causes at most one failed comparison.  Hence
O(n) comparisons total.  Space O(n) for the Z-array.

Searching: build ``pattern + [sentinel] + text``; positions in the text
part with ``z[i] == len(pattern)`` are occurrences.  The sentinel is a
token equal to nothing else, so it caps every Z value at the pattern
length.  Using a list of tokens (instead of a magic character) makes
the search correct for arbitrary alphabets, including text containing
``"\\0"`` or ``"#"``.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def z_function(s: Sequence[Hashable]) -> list[int]:
    """Z-array of ``s``; ``z[0]`` is defined as 0 by convention here.

    >>> z_function("aaaaa")
    [0, 4, 3, 2, 1]
    >>> z_function("abacaba")
    [0, 0, 1, 0, 3, 0, 1]
    >>> z_function("")
    []
    """
    n = len(s)
    z = [0] * n
    l = r = 0  # current Z-box is s[l:r], matching s[0:r-l]
    for i in range(1, n):
        if i < r:
            z[i] = min(r - i, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] > r:
            l, r = i, i + z[i]
    return z


def z_search(text: str, pattern: str) -> list[int]:
    """All (possibly overlapping) occurrence start indices.

    >>> z_search("ababab", "abab")
    [0, 2]
    >>> z_search("abc", "")
    [0, 1, 2, 3]
    """
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1))
    if m > n:
        return []
    combined: list[Hashable] = list(pattern) + [None] + list(text)
    z = z_function(combined)
    offset = m + 1
    return [i - offset for i in range(offset, offset + n) if z[i] == m]


def z_count(text: str, pattern: str) -> int:
    """Number of (possibly overlapping) occurrences."""
    return len(z_search(text, pattern))


def longest_prefix_match(s: str, t: str) -> int:
    """Length of the longest common prefix of ``s`` and ``t``, via Z."""
    if not s or not t:
        return 0
    combined: list[Hashable] = list(s) + [None] + list(t)
    return z_function(combined)[len(s) + 1]
