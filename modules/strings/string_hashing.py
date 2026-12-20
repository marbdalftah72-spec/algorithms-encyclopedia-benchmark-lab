"""Double polynomial string hashing for O(1) substring equality.

Prefix hashes ``H[i+1] = H[i]*B + val(s[i]) (mod MOD)`` give any
substring hash in O(1): ``hash(l, r) = H[r] - H[l]*B**(r-l)``.
Two independent (base, modulus) pairs make an accidental collision
require colliding under both -- probability ~1/(MOD1*MOD2) ~ 1e-18 for
random data, below hardware error rates.  This is a Monte Carlo
structure: equality answers are probabilistic unless verified, which
``find_pattern`` does by checking candidate windows directly.

Complexity: O(n) preprocessing, O(1) per substring hash / equality,
O(log n) longest-common-prefix via binary search on hash equality.
Space O(n).  Bases must exceed the alphabet's value range ideally and
be coprime to the moduli (both moduli are prime, bases are not
multiples of them, so powers never degenerate to 0).
"""

from __future__ import annotations

MOD1 = 1_000_000_007
MOD2 = 1_000_000_009
BASE1 = 9113823
BASE2 = 97266353


class DoubleHash:
    """Double rolling hash over one fixed string.

    >>> h = DoubleHash("banana")
    >>> h.equal(1, 4, 3, 6)   # "ana" == "ana"
    True
    >>> h.equal(0, 3, 3, 6)   # "ban" != "ana"
    False
    """

    def __init__(
        self,
        s: str,
        base1: int = BASE1,
        mod1: int = MOD1,
        base2: int = BASE2,
        mod2: int = MOD2,
    ) -> None:
        self.s = s
        self.n = len(s)
        self.base1, self.mod1 = base1, mod1
        self.base2, self.mod2 = base2, mod2
        self._pow1 = [1] * (self.n + 1)
        self._pow2 = [1] * (self.n + 1)
        self._pre1 = [0] * (self.n + 1)
        self._pre2 = [0] * (self.n + 1)
        for i, ch in enumerate(s):
            v = ord(ch) + 1
            self._pow1[i + 1] = self._pow1[i] * base1 % mod1
            self._pow2[i + 1] = self._pow2[i] * base2 % mod2
            self._pre1[i + 1] = (self._pre1[i] * base1 + v) % mod1
            self._pre2[i + 1] = (self._pre2[i] * base2 + v) % mod2

    def hash(self, l: int, r: int) -> tuple[int, int]:
        """Hash pair of the half-open substring s[l:r].  O(1)."""
        if not (0 <= l <= r <= self.n):
            raise IndexError("substring bounds out of range")
        length = r - l
        h1 = (self._pre1[r] - self._pre1[l] * self._pow1[length]) % self.mod1
        h2 = (self._pre2[r] - self._pre2[l] * self._pow2[length]) % self.mod2
        return h1, h2

    def equal(self, l1: int, r1: int, l2: int, r2: int) -> bool:
        """Probabilistic equality of s[l1:r1] and s[l2:r2].  O(1)."""
        if r1 - l1 != r2 - l2:
            return False
        return self.hash(l1, r1) == self.hash(l2, r2)

    def lcp(self, i: int, j: int) -> int:
        """Longest common prefix length of suffixes at i and j.  O(log n).

        Binary search on the monotone predicate "prefixes of length L
        hash-equal".  Probabilistic in the same sense as ``equal``.
        """
        max_len = min(self.n - i, self.n - j)
        lo, hi = 0, max_len
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.equal(i, i + mid, j, j + mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def find_pattern(self, pattern: str) -> list[int]:
        """All occurrences of ``pattern`` (hash candidates verified)."""
        n, m = self.n, len(pattern)
        if m == 0:
            return list(range(n + 1))
        if m > n:
            return []
        target = DoubleHash(pattern, self.base1, self.mod1, self.base2, self.mod2)
        wanted1, wanted2 = target.hash(0, m)
        # Inline hash(i, i+m) with local references for large texts.
        pre1, pre2 = self._pre1, self._pre2
        pow1, pow2 = self._pow1[m], self._pow2[m]
        mod1, mod2, text = self.mod1, self.mod2, self.s
        occurrences: list[int] = []
        for i in range(n - m + 1):
            if (
                (pre1[i + m] - pre1[i] * pow1) % mod1 == wanted1
                and (pre2[i + m] - pre2[i] * pow2) % mod2 == wanted2
                and text[i : i + m] == pattern
            ):
                occurrences.append(i)
        return occurrences

    def count_distinct_substrings_of_length(self, length: int) -> int:
        """Distinct substrings of exactly ``length`` (hash-based count)."""
        if length <= 0 or length > self.n:
            return 0
        return len({self.hash(i, i + length) for i in range(self.n - length + 1)})


def hash_string(s: str) -> tuple[int, int]:
    """Double hash of a standalone string (consistent with DoubleHash)."""
    return DoubleHash(s).hash(0, len(s))
