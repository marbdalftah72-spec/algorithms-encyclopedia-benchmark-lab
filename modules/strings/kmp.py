"""Knuth-Morris-Pratt (KMP) string matching.

Idea
----
When a mismatch occurs after matching ``pattern[:j]``, the text characters
just consumed are known to equal ``pattern[:j]``.  Some suffix of that
matched prefix may itself be a prefix of the pattern, so the scan can
resume from that shorter prefix instead of restarting at the next text
position.  The prefix function ``pi[j]`` precomputes, for every prefix of
the pattern, the length of its longest proper border (a string that is
both a proper prefix and a suffix).

Complexity proof sketch
-----------------------
Preprocessing is O(m): computing ``pi`` is the same scan as searching,
run on the pattern against itself.  In the search, the text index ``i``
only moves forward.  The matched length ``j`` increases by at most one
per text character (so at most n increments overall) and every fallback
``j = pi[j-1]`` strictly decreases ``j``.  Hence the total number of
fallbacks is bounded by the total number of increments, O(n).  This is
the classic amortised / potential argument with potential ``j``.

Time:  O(n + m).   Space: O(m) for the prefix function.
The automaton form materialises every transition: O(m * |alphabet|)
time and space, then O(1) per text character with no fallback loop.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def prefix_function(pattern: Sequence[Hashable]) -> list[int]:
    """``pi[i]`` = length of longest proper border of ``pattern[:i+1]``.

    >>> prefix_function("ababaca")
    [0, 0, 1, 2, 3, 0, 1]
    >>> prefix_function("aaaa")
    [0, 1, 2, 3]
    >>> prefix_function("")
    []
    """
    pi = [0] * len(pattern)
    j = 0  # length of current candidate border
    for i in range(1, len(pattern)):
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    return pi


def borders(pattern: str) -> list[int]:
    """All border lengths of ``pattern``, longest first (excluding itself).

    >>> borders("ababab")
    [4, 2, 0]
    """
    if not pattern:
        return []
    pi = prefix_function(pattern)
    result = []
    k = pi[-1]
    while True:
        result.append(k)
        if k == 0:
            return result
        k = pi[k - 1]


def kmp_search(text: str, pattern: str) -> list[int]:
    """All (possibly overlapping) occurrence start indices, in order.

    >>> kmp_search("ababab", "abab")
    [0, 2]
    >>> kmp_search("aaaa", "aa")
    [0, 1, 2]
    >>> kmp_search("abc", "")
    [0, 1, 2, 3]
    """
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1))
    if m > n:
        return []
    pi = prefix_function(pattern)
    occurrences: list[int] = []
    j = 0  # length of the longest pattern prefix ending at text[i-1]
    for i in range(n):
        while j > 0 and text[i] != pattern[j]:
            j = pi[j - 1]
        if text[i] == pattern[j]:
            j += 1
        if j == m:
            occurrences.append(i - m + 1)
            j = pi[j - 1]  # allow overlapping matches
    return occurrences


def kmp_count(text: str, pattern: str) -> int:
    """Number of (possibly overlapping) occurrences."""
    return len(kmp_search(text, pattern))


def kmp_find(text: str, pattern: str) -> int:
    """First occurrence index, or -1 (``str.find`` semantics)."""
    if not pattern:
        return 0
    hits = kmp_search(text, pattern)
    return hits[0] if hits else -1


def failure_links(pattern: str) -> list[int]:
    """Failure link of each automaton state 0..m.

    State ``s`` means "the longest prefix of the pattern that is a suffix
    of the text consumed so far has length s".  On a mismatch in state
    ``s > 0`` the automaton falls back to ``failure_links[s]``.
    ``failure_links[0] == 0`` and ``failure_links[s] == pi[s-1]`` for s>=1.

    >>> failure_links("ababaca")
    [0, 0, 0, 1, 2, 3, 0, 1]
    """
    if not pattern:
        return [0]
    return [0] + prefix_function(pattern)


def build_automaton(
    pattern: str, alphabet: Sequence[str] | None = None
) -> list[dict[str, int]]:
    """Full KMP transition table: ``trans[state][char] -> next_state``.

    States are 0..m (m = full match).  Characters outside ``alphabet``
    are not in the table; treat a missing key as a transition to the
    state reached by falling back until the character fits (or 0).
    The default alphabet is the sorted set of characters in the pattern.

    >>> build_automaton("ab")[0]
    {'a': 1, 'b': 0}
    >>> build_automaton("ab")[2]
    {'a': 1, 'b': 0}
    """
    if alphabet is None:
        alphabet = sorted(set(pattern))
    m = len(pattern)
    pi = prefix_function(pattern)
    trans: list[dict[str, int]] = []
    for state in range(m + 1):
        row: dict[str, int] = {}
        for ch in alphabet:
            if state < m and ch == pattern[state]:
                row[ch] = state + 1
            elif state == 0:
                row[ch] = 0
            else:
                # pi[state-1] < state, so that row is already built.
                row[ch] = trans[pi[state - 1]][ch]
        trans.append(row)
    return trans


def automaton_search(text: str, pattern: str) -> list[int]:
    """Search using the materialised automaton (same result as kmp_search).

    Characters not in the pattern's alphabet reset the state to 0, which
    is correct: no non-empty pattern prefix can end with such a character.
    """
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1))
    trans = build_automaton(pattern)
    occurrences: list[int] = []
    state = 0
    for i, ch in enumerate(text):
        state = trans[state].get(ch, 0)
        if state == m:
            occurrences.append(i - m + 1)
            # Do not reset: trans[m] already encodes the overlap fallback
            # for the *next* character, but the state itself must drop to
            # the longest border so a following character is handled from
            # the right state.  Feeding through trans[m] on the next char
            # is equivalent, so keep state == m here.
    return occurrences


def shortest_period(s: str) -> int:
    """Length of the shortest period of ``s`` (``len(s)`` if aperiodic).

    A string with border ``b`` has period ``len(s) - b``; the longest
    border gives the shortest period.  The period need not divide the
    length (e.g. "ababab" has period 2, "abcab" has period 3).

    >>> shortest_period("ababab"), shortest_period("abcab"), shortest_period("abcd")
    (2, 3, 4)
    """
    if not s:
        return 0
    return len(s) - prefix_function(s)[-1]


def is_repetition(s: str) -> bool:
    """True iff ``s`` is a whole number (>= 2) of repeats of a shorter string."""
    if len(s) < 2:
        return False
    period = shortest_period(s)
    return period < len(s) and len(s) % period == 0
