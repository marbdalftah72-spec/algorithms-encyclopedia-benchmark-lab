"""Disjoint-set union with path compression + union by rank/size.

Proof notes: union by rank keeps tree height O(log n) (a rank-r root has
>=2^r elements, by induction).  Adding path compression, Tarjan's
analysis gives amortised O(alpha(n)) per operation, alpha the inverse
Ackermann function (<=4 for any practical n).  Space O(n).
"""
from __future__ import annotations


class DSU:
    __slots__ = ("_parent", "_rank", "_size", "_components")

    def __init__(self, n):
        if n < 0:
            raise ValueError(n)
        self._parent = list(range(n))
        self._rank = [0] * n
        self._size = [1] * n
        self._components = n

    def find(self, x):
        parent = self._parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression (halving by rewiring)
            parent[x], x = root, parent[x]
        return root

    def union(self, a, b):
        """Merge sets; return True iff they were separate."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        self._components -= 1
        return True

    def connected(self, a, b):
        return self.find(a) == self.find(b)

    def component_size(self, x):
        return self._size[self.find(x)]

    @property
    def components(self):
        return self._components

    def groups(self):
        out = {}
        for i in range(len(self._parent)):
            out.setdefault(self.find(i), []).append(i)
        return list(out.values())

    def __len__(self):
        return len(self._parent)
