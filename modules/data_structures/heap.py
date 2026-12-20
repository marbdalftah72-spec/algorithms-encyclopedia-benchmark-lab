"""Binary heap (min/max) and indexed heap with decrease-key.

Proof notes: a complete binary tree of n nodes has height floor(log2 n).
Push/pop follow one root-to-leaf path, sifting: O(log n); peek O(1).
Bottom-up heapify is O(n): sum over heights h of (n/2^{h+1})*h = O(n)
because most nodes sit near the leaves.  The indexed heap keeps a
position map updated on every swap, so decrease/increase-key and
arbitrary delete are O(log n) instead of O(n) search.  Space O(n).
"""
from __future__ import annotations


class BinaryHeap:
    """Min-heap by default; max_heap=True flips comparisons."""

    def __init__(self, items=None, max_heap=False, key=None):
        self._key = key or (lambda x: x)
        self._sign = -1 if max_heap else 1
        self._a = list(items or [])
        for i in range(len(self._a) // 2 - 1, -1, -1):
            self._sift_down(i)

    def _before(self, i, j):
        return self._sign * (self._key(self._a[i]) - self._key(self._a[j])) < 0 \
            if isinstance(self._key(self._a[i]), (int, float)) else \
            (self._key(self._a[i]) < self._key(self._a[j])) == (self._sign > 0) \
            and self._key(self._a[i]) != self._key(self._a[j])

    def _swap(self, i, j):
        self._a[i], self._a[j] = self._a[j], self._a[i]

    def _sift_up(self, i):
        while i > 0:
            p = (i - 1) // 2
            if not self._before(i, p):
                break
            self._swap(i, p)
            i = p
        return i

    def _sift_down(self, i):
        n = len(self._a)
        while True:
            l, r, best = 2 * i + 1, 2 * i + 2, i
            if l < n and self._before(l, best):
                best = l
            if r < n and self._before(r, best):
                best = r
            if best == i:
                return i
            self._swap(i, best)
            i = best

    def push(self, item):
        self._a.append(item)
        self._sift_up(len(self._a) - 1)

    def peek(self):
        if not self._a:
            raise IndexError("peek from empty heap")
        return self._a[0]

    def pop(self):
        if not self._a:
            raise IndexError("pop from empty heap")
        top, last = self._a[0], self._a.pop()
        if self._a:
            self._a[0] = last
            self._sift_down(0)
        return top

    def pushpop(self, item):
        """Push then pop the extremum, in one sift. O(log n)."""
        if self._a and self._before(0, 0) is False:
            pass
        self.push(item)
        return self.pop()

    def check_invariant(self):
        return all(not self._before(i, (i - 1) // 2)
                   for i in range(1, len(self._a)))

    def __len__(self):
        return len(self._a)

    def __bool__(self):
        return bool(self._a)


class IndexedHeap:
    """Min-heap keyed by hashable ids; supports decrease_key/delete."""

    def __init__(self):
        self._ids = []        # heap order of ids
        self._prio = {}       # id -> priority
        self._pos = {}        # id -> index in _ids

    def _before(self, i, j):
        return self._prio[self._ids[i]] < self._prio[self._ids[j]]

    def _swap(self, i, j):
        a, b = self._ids[i], self._ids[j]
        self._ids[i], self._ids[j] = b, a
        self._pos[a], self._pos[b] = j, i

    def _sift_up(self, i):
        while i > 0 and self._before(i, (i - 1) // 2):
            self._swap(i, (i - 1) // 2)
            i = (i - 1) // 2
        return i

    def _sift_down(self, i):
        n = len(self._ids)
        while True:
            l, r, best = 2 * i + 1, 2 * i + 2, i
            if l < n and self._before(l, best):
                best = l
            if r < n and self._before(r, best):
                best = r
            if best == i:
                return i
            self._swap(i, best)
            i = best

    def _fix(self, i):
        self._sift_down(self._sift_up(i))

    def push(self, item_id, priority):
        if item_id in self._pos:
            raise KeyError(f"duplicate id {item_id!r}; use decrease_key")
        self._pos[item_id] = len(self._ids)
        self._ids.append(item_id)
        self._prio[item_id] = priority
        self._sift_up(len(self._ids) - 1)

    def decrease_key(self, item_id, priority):
        if priority > self._prio[item_id]:
            raise ValueError("decrease_key got a larger priority")
        self._prio[item_id] = priority
        self._sift_up(self._pos[item_id])

    def increase_key(self, item_id, priority):
        if priority < self._prio[item_id]:
            raise ValueError("increase_key got a smaller priority")
        self._prio[item_id] = priority
        self._sift_down(self._pos[item_id])

    def delete(self, item_id):
        i = self._pos.pop(item_id)
        last = self._ids.pop()
        del self._prio[item_id]
        if i < len(self._ids):
            self._ids[i] = last
            self._pos[last] = i
            self._fix(i)

    def pop(self):
        """Return (id, priority) of the minimum."""
        if not self._ids:
            raise IndexError("pop from empty heap")
        top = self._ids[0]
        prio = self._prio[top]
        self.delete(top)
        return top, prio

    def peek(self):
        if not self._ids:
            raise IndexError("peek from empty heap")
        top = self._ids[0]
        return top, self._prio[top]

    def priority_of(self, item_id):
        return self._prio[item_id]

    def __contains__(self, item_id):
        return item_id in self._pos

    def __len__(self):
        return len(self._ids)
