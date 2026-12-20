"""Fenwick tree (binary indexed tree).

Proof notes: cell i stores the sum of (i - lowbit(i), i].  Prefix query
strips the lowest set bit each step, so at most log2(n)+1 cells are
visited: O(log n).  Point update adds lowbit each step, also O(log n).
Linear build propagates each cell to its parent i+lowbit(i) once: O(n).
Range sum = prefix(r) - prefix(l-1).  find_kth binary-lifts over powers
of two maintaining the invariant prefix(idx) < k: O(log n).
Space O(n).
"""
from __future__ import annotations


class FenwickTree:
    __slots__ = ("n", "_bit")

    def __init__(self, data=None, size=None):
        if data is not None:
            data = list(data)
            self.n = len(data)
            self._bit = [0] * (self.n + 1)
            for i, v in enumerate(data, 1):
                self._bit[i] += v
                j = i + (i & -i)
                if j <= self.n:
                    self._bit[j] += self._bit[i]
        elif size is not None:
            self.n = int(size)
            self._bit = [0] * (self.n + 1)
        else:
            raise ValueError("pass data= or size=")

    def add(self, index, delta):
        """a[index] += delta. O(log n)."""
        if not 0 <= index < self.n:
            raise IndexError(index)
        i = index + 1
        while i <= self.n:
            self._bit[i] += delta
            i += i & -i

    def prefix_sum(self, index):
        """Sum of a[0..index]; index=-1 gives 0. O(log n)."""
        if index < 0:
            return 0
        if index >= self.n:
            raise IndexError(index)
        i, total = index + 1, 0
        while i > 0:
            total += self._bit[i]
            i -= i & -i
        return total

    def range_sum(self, l, r):
        if not 0 <= l <= r < self.n:
            raise IndexError((l, r))
        return self.prefix_sum(r) - self.prefix_sum(l - 1)

    def point_value(self, index):
        return self.range_sum(index, index)

    def total(self):
        return self.prefix_sum(self.n - 1) if self.n else 0

    def find_kth(self, k):
        """Smallest index with prefix_sum(index) >= k (k>=1, values >=0)."""
        if k < 1 or k > self.total():
            raise ValueError("k out of range")
        idx, step = 0, 1 << (self.n.bit_length())
        while step:
            nxt = idx + step
            if nxt <= self.n and self._bit[nxt] < k:
                idx = nxt
                k -= self._bit[nxt]
            step //= 2
        return idx  # 0-based: idx is count of elements before answer

    def __len__(self):
        return self.n
