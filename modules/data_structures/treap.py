"""Treap: BST by key, heap by random priority (split/merge form).

Proof notes: priorities are i.i.d., so the treap has the same shape
distribution as a BST built from a random permutation; expected depth
of a key is O(log n) (expected depth = sum_j 2/(|i-j|+1) = O(log n)).
Split/merge follow one root path: expected O(log n).  Insert =
split + merge, erase = split + merge of the middle's children.
Subtree sizes give order statistics (kth, rank) in expected O(log n).
Worst case O(n) with exponentially small probability.  Space O(n).
"""
from __future__ import annotations

import random


class _Node:
    __slots__ = ("key", "prio", "left", "right", "size")

    def __init__(self, key, prio):
        self.key, self.prio = key, prio
        self.left = self.right = None
        self.size = 1


def _sz(node):
    return node.size if node else 0


def _upd(node):
    if node:
        node.size = 1 + _sz(node.left) + _sz(node.right)
    return node


def _split(node, key):
    """(keys < key, keys >= key)."""
    if not node:
        return None, None
    if node.key < key:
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
    if a.prio < b.prio:  # smaller priority = higher (min-heap)
        a.right = _merge(a.right, b)
        return _upd(a)
    b.left = _merge(a, b.left)
    return _upd(b)


class Treap:
    """Ordered set with order statistics."""

    def __init__(self, keys=None, seed=None):
        self._root = None
        self._rng = random.Random(seed)
        for k in keys or ():
            self.insert(k)

    def insert(self, key):
        if key in self:
            return False
        l, r = _split(self._root, key)
        self._root = _merge(_merge(l, _Node(key, self._rng.random())), r)
        return True

    def erase(self, key):
        l, mid_r = _split(self._root, key)
        # split mid_r at key+epsilon: use a sentinel split by <= key
        mid, r = self._split_le(mid_r, key)
        self._root = _merge(l, r)
        return mid is not None

    @staticmethod
    def _split_le(node, key):
        """(keys <= key, keys > key)."""
        if not node:
            return None, None
        if node.key <= key:
            l, r = Treap._split_le(node.right, key)
            node.right = l
            return _upd(node), r
        l, r = Treap._split_le(node.left, key)
        node.left = r
        return l, _upd(node)

    def __contains__(self, key):
        node = self._root
        while node:
            if key == node.key:
                return True
            node = node.left if key < node.key else node.right
        return False

    def kth(self, k):
        """0-based k-th smallest. Expected O(log n)."""
        if not 0 <= k < len(self):
            raise IndexError(k)
        node = self._root
        while node:
            left = _sz(node.left)
            if k == left:
                return node.key
            if k < left:
                node = node.left
            else:
                k -= left + 1
                node = node.right
        raise AssertionError("unreachable")

    def rank(self, key):
        """Number of keys < key."""
        node, count = self._root, 0
        while node:
            if key <= node.key:
                node = node.left
            else:
                count += 1 + _sz(node.left)
                node = node.right
        return count

    def inorder(self):
        out, stack, node = [], [], self._root
        while stack or node:
            while node:
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append(node.key)
            node = node.right
        return out

    def height(self):
        def h(node):
            return 0 if not node else 1 + max(h(node.left), h(node.right))
        return h(self._root)

    def check_invariants(self):
        def walk(node, lo, hi):
            if not node:
                return 0
            assert lo is None or lo < node.key
            assert hi is None or node.key < hi
            for child in (node.left, node.right):
                assert child is None or node.prio <= child.prio
            size = 1 + walk(node.left, lo, node.key) + walk(node.right, node.key, hi)
            assert size == node.size
            return size
        walk(self._root, None, None)
        return True

    def __len__(self):
        return _sz(self._root)

    def __iter__(self):
        return iter(self.inorder())
