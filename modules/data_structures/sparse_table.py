"""Sparse table for idempotent range queries (RMQ min/max, gcd).

Proof notes: st[k][i] = op over [i, i+2^k).  Building level k from
level k-1 costs O(n), and there are floor(log2 n)+1 levels: O(n log n)
time/space.  A query [l,r] with len=L, k=floor(log2 L) overlaps two
blocks [l,l+2^k) and [r-2^k+1,r]; overlap is harmless iff op is
idempotent (min, max, gcd), giving O(1) query.  Not valid for sum.
"""
from __future__ import annotations

import math


class SparseTable:
    __slots__ = ("n", "_st", "_log", "_op", "_name")

    _OPS = {"min": min, "max": max, "gcd": math.gcd}

    def __init__(self, data, op="min"):
        data = list(data)
        if not data:
            raise ValueError("empty data")
        if op not in self._OPS:
            raise ValueError(f"op must be one of {sorted(self._OPS)} (idempotent only)")
        self._name, self._op = op, self._OPS[op]
        self.n = len(data)
        self._log = [0] * (self.n + 1)
        for i in range(2, self.n + 1):
            self._log[i] = self._log[i // 2] + 1
        self._st = [data]
        k = 1
        while (1 << k) <= self.n:
            prev, size, half = self._st[-1], self.n - (1 << k) + 1, 1 << (k - 1)
            self._st.append([self._op(prev[i], prev[i + half]) for i in range(size)])
            k += 1

    def query(self, l, r):
        """op over inclusive [l, r] in O(1)."""
        if not 0 <= l <= r < self.n:
            raise IndexError((l, r))
        k = self._log[r - l + 1]
        return self._op(self._st[k][l], self._st[k][r - (1 << k) + 1])

    def __len__(self):
        return self.n
