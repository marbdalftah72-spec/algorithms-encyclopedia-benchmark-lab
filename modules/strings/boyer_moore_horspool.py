"""Boyer-Moore-Horspool (BMH) string matching.

BMH compares the pattern against the text right-to-left within each
window, but its shift rule looks only at the text character aligned
with the *last* pattern character: if that character's rightmost
occurrence in ``pattern[:-1]`` is at position k, shift by ``m-1-k``;
if it does not occur there at all, shift by the whole pattern length m.
No alignment skipped this way can be a match, because in any skipped
alignment that text character would have to equal a pattern character
at a position where it does not occur (or the pattern's last character
position is passed entirely).

Complexity notes
-----------------
Preprocessing O(m + sigma) for the shift table (a dict here, so O(m)).
Search: O(n * m) worst case (text "a"*n, pattern "b" + "a"*(m-1) --
every window compares m-1 characters then shifts by 1).  On random
text over alphabet size sigma the expected number of inspected windows
is about n / E[shift], and E[shift] grows with m for large alphabets:
BMH is sublinear in practice, examining roughly n/m characters for long
patterns over large alphabets.  Space O(min(m, sigma)) for the table.
"""

from __future__ import annotations


def shift_table(pattern: str) -> dict[str, int]:
    """Horspool bad-character shifts for characters in ``pattern[:-1]``.

    Characters absent from the table shift by ``len(pattern)``.

    >>> shift_table("abcd")
    {'a': 3, 'b': 2, 'c': 1}
    >>> shift_table("aaaa")
    {'a': 1}
    """
    m = len(pattern)
    table: dict[str, int] = {}
    for i in range(m - 1):
        table[pattern[i]] = m - 1 - i  # rightmost occurrence wins
    return table


def bmh_search(text: str, pattern: str) -> list[int]:
    """All (possibly overlapping) occurrence start indices.

    >>> bmh_search("ababab", "abab")
    [0, 2]
    >>> bmh_search("aaaa", "aa")
    [0, 1, 2]
    >>> bmh_search("abc", "")
    [0, 1, 2, 3]
    """
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1))
    if m > n:
        return []
    table = shift_table(pattern)
    occurrences: list[int] = []
    start = 0
    last = m - 1
    while start <= n - m:
        j = last
        while j >= 0 and text[start + j] == pattern[j]:
            j -= 1
        if j < 0:
            occurrences.append(start)
        # Shift by the character aligned with the pattern's last slot,
        # regardless of where the mismatch was (the Horspool rule).
        start += table.get(text[start + last], m)
    return occurrences


def bmh_count(text: str, pattern: str) -> int:
    """Number of (possibly overlapping) occurrences."""
    return len(bmh_search(text, pattern))


def bmh_find(text: str, pattern: str) -> int:
    """First occurrence index, or -1."""
    if not pattern:
        return 0
    hits = bmh_search(text, pattern)
    return hits[0] if hits else -1
