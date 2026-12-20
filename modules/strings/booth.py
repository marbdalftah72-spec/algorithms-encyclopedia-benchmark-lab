"""Booth's algorithm -- lexicographically minimal string rotation.

Two candidate rotation starts i and j race through the doubled string
``s + s`` with a matched length k.  When ``s[i+k] != s[j+k]``, the
candidate whose character is larger -- and every start between it and
the mismatch point -- cannot be the minimal rotation (each is beaten
by the corresponding offset of the winner), so it jumps past k.  Each
jump discards at least one candidate start and k resets, giving an
overall O(n) bound: i + j + k increases monotonically in the standard
analysis, and no start is ever reconsidered.

Complexity: O(n) time, O(n) space for the doubled string (O(1) extra
with modular indexing; the doubled string is kept for clarity).
Applications: canonical form of a necklace / cyclic string, rotation
equivalence testing in O(n).
"""

from __future__ import annotations


def minimal_rotation_index(s: str) -> int:
    """Start index of the lexicographically smallest rotation.

    Returns -1 for the empty string.  For periodic strings the smallest
    such index is returned.

    >>> minimal_rotation_index("banana")
    5
    >>> minimal_rotation_index("cba")
    2
    >>> minimal_rotation_index("aaaa")
    0
    """
    n = len(s)
    if n == 0:
        return -1
    doubled = s + s
    i, j, k = 0, 1, 0
    while i < n and j < n and k < n:
        a, b = doubled[i + k], doubled[j + k]
        if a == b:
            k += 1
        elif a < b:
            # Rotation j (and j+1 .. j+k) lose to i-offset counterparts.
            j = j + k + 1
            if j <= i:
                j = i + 1
            k = 0
        else:
            i = i + k + 1
            if i <= j:
                i = j + 1
            k = 0
    return min(i, j)


def minimal_rotation(s: str) -> str:
    """The lexicographically smallest rotation of ``s``.

    >>> minimal_rotation("banana")
    'abanan'
    >>> minimal_rotation("")
    ''
    """
    if not s:
        return ""
    i = minimal_rotation_index(s)
    return s[i:] + s[:i]


def maximal_rotation(s: str) -> str:
    """The lexicographically largest rotation of ``s``.

    Implemented by Booth on an order-inverting transform is awkward for
    arbitrary Unicode, so this runs the same race with the comparison
    flipped -- still O(n).
    """
    n = len(s)
    if n == 0:
        return ""
    doubled = s + s
    i, j, k = 0, 1, 0
    while i < n and j < n and k < n:
        a, b = doubled[i + k], doubled[j + k]
        if a == b:
            k += 1
        elif a > b:
            j = j + k + 1
            if j <= i:
                j = i + 1
            k = 0
        else:
            i = i + k + 1
            if i <= j:
                i = j + 1
            k = 0
    start = min(i, j)
    return s[start:] + s[:start]


def are_rotations(a: str, b: str) -> bool:
    """True iff ``b`` is a rotation of ``a``.  O(n) via canonical forms.

    >>> are_rotations("abcde", "cdeab"), are_rotations("abc", "acb")
    (True, False)
    """
    return len(a) == len(b) and minimal_rotation(a) == minimal_rotation(b)


def canonical_necklace(s: str) -> str:
    """Canonical representative of the cyclic string (minimal rotation)."""
    return minimal_rotation(s)
