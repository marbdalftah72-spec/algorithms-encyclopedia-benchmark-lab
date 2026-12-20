"""Bloom filter: probabilistic set membership, no false negatives.

Proof notes: m bits, k hash functions, n inserts.  A given bit is
still 0 with probability (1-1/m)^(kn) ~= e^(-kn/m), so a false
positive needs all k probed bits set by others:
p ~= (1 - e^(-kn/m))^k, minimised at k = (m/n) ln 2, giving
m = -n ln p / (ln 2)^2 bits for target rate p (~9.6 bits/item at
p=1%).  Insert/query are O(k); space O(m) bits.  Double hashing
(h1 + i*h2) simulates k independent hashes (Kirsch-Mitzenmacher).
"""
from __future__ import annotations

import hashlib
import math


class BloomFilter:
    def __init__(self, capacity=1000, error_rate=0.01):
        if capacity < 1 or not 0 < error_rate < 1:
            raise ValueError((capacity, error_rate))
        self._m = max(8, math.ceil(-capacity * math.log(error_rate) / math.log(2) ** 2))
        self._k = max(1, round(self._m / capacity * math.log(2)))
        self._bits = bytearray((self._m + 7) // 8)
        self._n = 0
        self._capacity, self._error_rate = capacity, error_rate

    @property
    def bit_count(self):
        return self._m

    @property
    def hash_count(self):
        return self._k

    def _positions(self, item):
        digest = hashlib.sha256(repr(item).encode()).digest()
        h1 = int.from_bytes(digest[:8], "little")
        h2 = int.from_bytes(digest[8:16], "little") | 1  # odd step
        return [(h1 + i * h2) % self._m for i in range(self._k)]

    def add(self, item):
        for pos in self._positions(item):
            self._bits[pos // 8] |= 1 << (pos % 8)
        self._n += 1

    def __contains__(self, item):
        return all(self._bits[pos // 8] >> (pos % 8) & 1
                   for pos in self._positions(item))

    def estimated_count(self):
        """n-hat from the fraction of set bits: -(m/k) ln(1 - X/m)."""
        set_bits = sum(bin(b).count("1") for b in self._bits)
        if set_bits >= self._m:
            return float("inf")
        return -(self._m / self._k) * math.log(1 - set_bits / self._m)

    def false_positive_rate(self):
        return (1 - math.exp(-self._k * self._n / self._m)) ** self._k

    def __len__(self):
        return self._n
