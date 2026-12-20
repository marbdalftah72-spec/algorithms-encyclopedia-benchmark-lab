"""Rabin-Karp string matching with a rolling polynomial hash.

The hash of a window ``w`` of length m is
``H(w) = sum(val(w[i]) * B**(m-1-i)) mod MOD``.  Sliding the window one
step right removes the leading term, multiplies by B and adds the new
character -- O(1) arithmetic per step instead of O(m) re-hashing.

Complexity / correctness notes
------------------------------
Time: O(n + m) expected.  A hash hit is always verified character by
character (Las Vegas variant), so the result is never wrong; the only
cost of a collision is a wasted O(m) verification.  With a prime modulus
near 1e9 and a random base, the probability that a given non-matching
window collides is about 1/MOD (for a fixed pair of distinct strings the
difference is a non-zero polynomial of degree < m, which has < m roots
modulo a prime -- Schwartz-Zippel -- so over a uniformly random base the
collision probability is < m / MOD).  Expected spurious verifications
over n windows are therefore negligible.  Adversarial worst case is
O(n * m) (e.g. a tiny modulus, as demonstrated in the tests), which is
why the modulus/base should not be attacker-controlled.
Space: O(1) extra besides output.
"""

from __future__ import annotations

DEFAULT_BASE = 9113823
DEFAULT_MOD = 1_000_000_007


def _val(ch: str) -> int:
    # +1 so that leading NUL characters still contribute to the hash.
    return ord(ch) + 1


def polynomial_hash(s: str, base: int = DEFAULT_BASE, mod: int = DEFAULT_MOD) -> int:
    """Direct O(len(s)) polynomial hash (the definition, not rolling)."""
    h = 0
    for ch in s:
        h = (h * base + _val(ch)) % mod
    return h


class RollingHash:
    """A sliding window hash over a fixed text.

    ``advance()`` moves the window one character right in O(1).
    """

    def __init__(
        self, text: str, window: int, base: int = DEFAULT_BASE, mod: int = DEFAULT_MOD
    ) -> None:
        if window <= 0:
            raise ValueError("window must be positive")
        if window > len(text):
            raise ValueError("window longer than text")
        self.text = text
        self.window = window
        self.base = base
        self.mod = mod
        self.pos = 0
        self.hash = polynomial_hash(text[:window], base, mod)
        self._lead_power = pow(base, window - 1, mod)

    def advance(self) -> int:
        """Slide right by one; return the new hash.  Raises at the end."""
        if self.pos + self.window >= len(self.text):
            raise IndexError("window is already at the end of the text")
        outgoing = _val(self.text[self.pos])
        incoming = _val(self.text[self.pos + self.window])
        self.hash = (
            (self.hash - outgoing * self._lead_power) * self.base + incoming
        ) % self.mod
        self.pos += 1
        return self.hash


def rabin_karp_search(
    text: str,
    pattern: str,
    base: int = DEFAULT_BASE,
    mod: int = DEFAULT_MOD,
) -> list[int]:
    """All (possibly overlapping) occurrence start indices.

    >>> rabin_karp_search("ababab", "abab")
    [0, 2]
    >>> rabin_karp_search("abc", "")
    [0, 1, 2, 3]
    """
    occurrences, _ = rabin_karp_search_stats(text, pattern, base, mod)
    return occurrences


def rabin_karp_search_stats(
    text: str,
    pattern: str,
    base: int = DEFAULT_BASE,
    mod: int = DEFAULT_MOD,
) -> tuple[list[int], int]:
    """Like :func:`rabin_karp_search`, also returning spurious-hit count.

    A spurious hit is a hash equality that fails character verification.
    With a tiny modulus these are easy to force, which the tests use to
    prove verification really happens.
    """
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1)), 0
    if m > n:
        return [], 0
    target = polynomial_hash(pattern, base, mod)
    # Inline the rolling update (same arithmetic as RollingHash.advance)
    # to avoid a method call per window on large texts.
    window_hash = polynomial_hash(text[:m], base, mod)
    lead_power = pow(base, m - 1, mod)
    occurrences: list[int] = []
    spurious = 0
    for start in range(n - m + 1):
        if window_hash == target:
            if text[start : start + m] == pattern:
                occurrences.append(start)
            else:
                spurious += 1
        if start < n - m:
            window_hash = (
                (window_hash - (ord(text[start]) + 1) * lead_power) * base
                + ord(text[start + m])
                + 1
            ) % mod
    return occurrences, spurious


def rabin_karp_count(text: str, pattern: str) -> int:
    """Number of (possibly overlapping) occurrences."""
    return len(rabin_karp_search(text, pattern))
