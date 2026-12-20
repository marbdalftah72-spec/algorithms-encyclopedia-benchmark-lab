"""Interval tree: augmented treap keyed by interval start.

Each node stores max_end over its subtree.  Overlap search prunes a
subtree whose max_end < query start, and never descends right of a
node whose start exceeds the query end.
Proof notes: underlying treap gives expected O(log n) insert/delete;
overlap query costs O(log n + m) expected for m reported intervals in
the usual analysis (each visited non-reporting node lies on a search
path boundary).  Worst case O(n) when intervals all overlap the query
(then m=n, so output-sensitive bound still holds).  Space O(n).
Intervals are inclusive [start, end] with a payload value.
"""
from __future__ import annotations

import random


class _Node:
    __slots__ = ("start", "end", "value", "prio", "left", "right", "max_end")

    def __init__(self, start, end, value, prio):
        self.start, self.end, self.value, self.prio = start, end, value, prio
        self.left = self.right = None
        self.max_end = end


def _upd(node):
    if node:
        node.max_end = max(node.end,
                           node.left.max_end if node.left else node.end,
                           node.right.max_end if node.right else node.end)
    return node


def _split(node, key):
    """(start < key, start >= key)."""
    if not node:
        return None, None
    if node.start < key:
        l, r = _split(node.right, key)
        node.right = l
        return _upd(node), r
    l, r = _split(node.left, key)
    node.left = r
    return l, _upd(node)


def _merge(a, b):
    if not a:
        return b
    if not b:
        return a
    if a.prio < b.prio:
        a.right = _merge(a.right, b)
        return _upd(a)
    b.left = _merge(a, b.left)
    return _upd(b)


class IntervalTree:
    def __init__(self, intervals=None, seed=None):
        self._root, self._n = None, 0
        self._rng = random.Random(seed)
        for start, end, *rest in intervals or ():
            self.insert(start, end, rest[0] if rest else None)

    def insert(self, start, end, value=None):
        if end < start:
            raise ValueError("end < start")
        node = _Node(start, end, value, self._rng.random())
        l, r = _split(self._root, start)
        self._root = _merge(_merge(l, node), r)
        self._n += 1

    def erase(self, start, end, value=None):
        """Remove one interval exactly matching (start, end, value)."""
        removed = []

        def rec(node):
            if not node or removed:
                return node
            if start < node.start:
                node.left = rec(node.left)
            elif start > node.start:
                node.right = rec(node.right)
            elif node.end == end and node.value == value:
                removed.append(node)
                return _merge(node.left, node.right)
            else:  # same start, different end/value: search both sides
                node.left = rec(node.left)
                if not removed:
                    node.right = rec(node.right)
            return _upd(node)

        self._root = rec(self._root)
        if removed:
            self._n -= 1
            return True
        return False

    def overlaps(self, start, end):
        """All intervals intersecting [start, end], sorted by start."""
        if end < start:
            raise ValueError("end < start")
        out = []

        def walk(node):
            if not node or node.max_end < start:
                return
            walk(node.left)
            if node.start <= end and start <= node.end:
                out.append((node.start, node.end, node.value))
            if node.start <= end:
                walk(node.right)

        walk(self._root)
        return sorted(out)

    def stabbing(self, point):
        return self.overlaps(point, point)

    def all_intervals(self):
        out = []

        def walk(node):
            if node:
                walk(node.left)
                out.append((node.start, node.end, node.value))
                walk(node.right)

        walk(self._root)
        return out

    def __len__(self):
        return self._n
