"""Segment tree with lazy propagation (range add, range sum/min/max).

Complexity proof notes
----------------------
Build visits each of the <2n segment nodes once: T(n)=2T(n/2)+O(1)=O(n)
by the master theorem (a=2,b=2,f=O(1)).  A range operation recurses only
into nodes that straddle a boundary; at each of the O(log n) levels at
most 4 nodes are partially overlapped, so update/query are O(log n).
Lazy tags defer a whole-subtree add: applying a tag to a node is O(1)
(sum += tag*len, min/max += tag) and pushing propagates it to two
children in O(1), preserving the invariant that every node's aggregates
already include its pending tag.  Space is O(n): arrays of size 4n.
"""
from __future__ import annotations


class LazySegmentTree:
    """Range-add, range sum/min/max queries over a numeric array."""

    __slots__ = ("n", "_sum", "_mn", "_mx", "_lazy")

    def __init__(self, data):
        data = list(data)
        if not data:
            raise ValueError("segment tree needs at least one element")
        self.n = len(data)
        size = 4 * self.n
        self._sum = [0] * size
        self._mn = [0] * size
        self._mx = [0] * size
        self._lazy = [0] * size
        self._build(1, 0, self.n - 1, data)

    # -- internal helpers -------------------------------------------------
    def _build(self, node, lo, hi, data):
        if lo == hi:
            self._sum[node] = self._mn[node] = self._mx[node] = data[lo]
            return
        mid = (lo + hi) // 2
        self._build(node * 2, lo, mid, data)
        self._build(node * 2 + 1, mid + 1, hi, data)
        self._pull(node)

    def _pull(self, node):
        l, r = node * 2, node * 2 + 1
        self._sum[node] = self._sum[l] + self._sum[r]
        self._mn[node] = min(self._mn[l], self._mn[r])
        self._mx[node] = max(self._mx[l], self._mx[r])

    def _apply(self, node, lo, hi, delta):
        self._sum[node] += delta * (hi - lo + 1)
        self._mn[node] += delta
        self._mx[node] += delta
        self._lazy[node] += delta

    def _push(self, node, lo, hi):
        tag = self._lazy[node]
        if tag and lo != hi:
            mid = (lo + hi) // 2
            self._apply(node * 2, lo, mid, tag)
            self._apply(node * 2 + 1, mid + 1, hi, tag)
        self._lazy[node] = 0

    def _check(self, l, r):
        if not (0 <= l <= r < self.n):
            raise IndexError(f"range [{l},{r}] out of bounds for n={self.n}")

    # -- public API -------------------------------------------------------
    def range_add(self, l, r, delta):
        """Add ``delta`` to every element in inclusive range [l, r]. O(log n)."""
        self._check(l, r)
        self._add(1, 0, self.n - 1, l, r, delta)

    def _add(self, node, lo, hi, l, r, delta):
        if l <= lo and hi <= r:
            self._apply(node, lo, hi, delta)
            return
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        if l <= mid:
            self._add(node * 2, lo, mid, l, r, delta)
        if r > mid:
            self._add(node * 2 + 1, mid + 1, hi, l, r, delta)
        self._pull(node)

    def point_set(self, index, value):
        """Set a[i]=value via range_add of the difference. O(log n)."""
        self._check(index, index)
        current = self.range_sum(index, index)
        self.range_add(index, index, value - current)

    def _query(self, node, lo, hi, l, r, kind):
        if l <= lo and hi <= r:
            return (self._sum if kind == "sum"
                    else self._mn if kind == "min" else self._mx)[node]
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        parts = []
        if l <= mid:
            parts.append(self._query(node * 2, lo, mid, l, r, kind))
        if r > mid:
            parts.append(self._query(node * 2 + 1, mid + 1, hi, l, r, kind))
        if kind == "sum":
            return sum(parts)
        return min(parts) if kind == "min" else max(parts)

    def range_sum(self, l, r):
        self._check(l, r)
        return self._query(1, 0, self.n - 1, l, r, "sum")

    def range_min(self, l, r):
        self._check(l, r)
        return self._query(1, 0, self.n - 1, l, r, "min")

    def range_max(self, l, r):
        self._check(l, r)
        return self._query(1, 0, self.n - 1, l, r, "max")

    def to_list(self):
        return [self.range_sum(i, i) for i in range(self.n)]

    def __len__(self):
        return self.n

    def snapshot_nodes(self):
        """Return [(node, lo, hi, sum, lazy)] for the visualizer."""
        out = []

        def walk(node, lo, hi):
            out.append((node, lo, hi, self._sum[node], self._lazy[node]))
            if lo != hi:
                mid = (lo + hi) // 2
                walk(node * 2, lo, mid)
                walk(node * 2 + 1, mid + 1, hi)

        walk(1, 0, self.n - 1)
        return out
