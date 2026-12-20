"""Skip list: layered linked lists, geometric tower heights.

Proof notes: each key is promoted with probability p=1/2 per level, so
level k holds ~n/2^k keys and the top level is O(log n).  Search
descends levels, moving right while the next key is smaller; the
expected number of steps per level is 1/p=2 (geometric), giving
expected O(log n) search/insert/delete and expected O(n) space
(2 pointers per key on average).  Worst case O(n), probability
exponentially small.  No rotations, unlike balanced BSTs.
"""
from __future__ import annotations

import random


class _Node:
    __slots__ = ("key", "forward")

    def __init__(self, key, level):
        self.key = key
        self.forward = [None] * (level + 1)


class SkipList:
    MAX_LEVEL = 32

    def __init__(self, keys=None, seed=None, p=0.5):
        self._p = p
        self._rng = random.Random(seed)
        self._head = _Node(None, self.MAX_LEVEL)
        self._level = 0
        self._n = 0
        for k in keys or ():
            self.insert(k)

    def _random_level(self):
        level = 0
        while level < self.MAX_LEVEL and self._rng.random() < self._p:
            level += 1
        return level

    def _predecessors(self, key):
        update = [None] * (self.MAX_LEVEL + 1)
        node = self._head
        for lvl in range(self._level, -1, -1):
            while node.forward[lvl] is not None and node.forward[lvl].key < key:
                node = node.forward[lvl]
            update[lvl] = node
        return update

    def __contains__(self, key):
        node = self._head
        for lvl in range(self._level, -1, -1):
            while node.forward[lvl] is not None and node.forward[lvl].key < key:
                node = node.forward[lvl]
        node = node.forward[0]
        return node is not None and node.key == key

    def insert(self, key):
        update = self._predecessors(key)
        nxt = update[0].forward[0]
        if nxt is not None and nxt.key == key:
            return False
        level = self._random_level()
        if level > self._level:
            for lvl in range(self._level + 1, level + 1):
                update[lvl] = self._head
            self._level = level
        node = _Node(key, level)
        for lvl in range(level + 1):
            node.forward[lvl] = update[lvl].forward[lvl]
            update[lvl].forward[lvl] = node
        self._n += 1
        return True

    def erase(self, key):
        update = self._predecessors(key)
        node = update[0].forward[0]
        if node is None or node.key != key:
            return False
        for lvl in range(len(node.forward)):
            if update[lvl].forward[lvl] is node:
                update[lvl].forward[lvl] = node.forward[lvl]
        while self._level > 0 and self._head.forward[self._level] is None:
            self._level -= 1
        self._n -= 1
        return True

    def to_list(self):
        out, node = [], self._head.forward[0]
        while node is not None:
            out.append(node.key)
            node = node.forward[0]
        return out

    def __len__(self):
        return self._n

    def __iter__(self):
        return iter(self.to_list())
