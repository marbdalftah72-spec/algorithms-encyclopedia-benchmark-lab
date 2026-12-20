"""LRU cache: hash map + doubly linked list (own implementation).

Proof notes: the map gives O(1) expected node lookup; the list keeps
recency order with head=least-recently-used, tail=most-recent.  Moving
a node to the tail and evicting the head are O(1) pointer surgery, so
get/put are O(1) expected.  Space O(capacity).
"""
from __future__ import annotations


class _Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key, self.value = key, value
        self.prev = self.next = None


class LRUCache:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError(capacity)
        self._cap = capacity
        self._map = {}
        self._head, self._tail = _Node(), _Node()  # sentinels
        self._head.next, self._tail.prev = self._tail, self._head
        self.hits = self.misses = 0

    def _unlink(self, node):
        node.prev.next, node.next.prev = node.next, node.prev

    def _push_tail(self, node):
        node.prev, node.next = self._tail.prev, self._tail
        self._tail.prev.next = node
        self._tail.prev = node

    def _touch(self, node):
        self._unlink(node)
        self._push_tail(node)

    def get(self, key, default=None):
        node = self._map.get(key)
        if node is None:
            self.misses += 1
            return default
        self.hits += 1
        self._touch(node)
        return node.value

    def put(self, key, value):
        node = self._map.get(key)
        if node is not None:
            node.value = value
            self._touch(node)
            return None
        node = _Node(key, value)
        self._map[key] = node
        self._push_tail(node)
        evicted = None
        if len(self._map) > self._cap:
            lru = self._head.next
            self._unlink(lru)
            del self._map[lru.key]
            evicted = (lru.key, lru.value)
        return evicted

    def delete(self, key):
        node = self._map.pop(key, None)
        if node is None:
            return False
        self._unlink(node)
        return True

    def keys_lru_to_mru(self):
        out, node = [], self._head.next
        while node is not self._tail:
            out.append(node.key)
            node = node.next
        return out

    def __contains__(self, key):
        return key in self._map

    def __len__(self):
        return len(self._map)
