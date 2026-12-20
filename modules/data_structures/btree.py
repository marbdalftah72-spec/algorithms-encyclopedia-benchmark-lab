"""B-tree (minimum degree t): ordered set, disk-friendly fan-out.

Invariants: every node holds t-1..2t-1 keys (root 1..2t-1), internal
nodes have keys+1 children, all leaves share one depth.
Proof notes: height h <= log_t((n+1)/2), because a height-h tree has
>= 2*t^h - 1 keys.  Search/insert/delete touch O(h) nodes and do
O(t) work per node (binary/linear scan + split/merge/borrow), i.e.
O(t log_t n); with t fixed that is O(log n).  Splitting a full node
on the way down (proactive) keeps insert single-pass; delete borrows
from a sibling or merges so no node underflows.  Space O(n).
"""
from __future__ import annotations

import bisect


class _Node:
    __slots__ = ("keys", "children", "leaf")

    def __init__(self, leaf=True):
        self.keys, self.children, self.leaf = [], [], leaf


class BTree:
    def __init__(self, t=3, keys=None):
        if t < 2:
            raise ValueError("minimum degree t must be >= 2")
        self.t, self._root, self._n = t, _Node(), 0
        for k in keys or ():
            self.insert(k)

    # search -------------------------------------------------------------
    def __contains__(self, key):
        node = self._root
        while True:
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                return True
            if node.leaf:
                return False
            node = node.children[i]

    # insert -------------------------------------------------------------
    def insert(self, key):
        if key in self:
            return False
        root = self._root
        if len(root.keys) == 2 * self.t - 1:
            new_root = _Node(leaf=False)
            new_root.children.append(root)
            self._split_child(new_root, 0)
            self._root = new_root
        self._insert_nonfull(self._root, key)
        self._n += 1
        return True

    def _split_child(self, parent, i):
        t, full = self.t, parent.children[i]
        right = _Node(leaf=full.leaf)
        median = full.keys[t - 1]
        right.keys = full.keys[t:]
        full.keys = full.keys[:t - 1]
        if not full.leaf:
            right.children = full.children[t:]
            full.children = full.children[:t]
        parent.keys.insert(i, median)
        parent.children.insert(i + 1, right)

    def _insert_nonfull(self, node, key):
        i = bisect.bisect_left(node.keys, key)
        if node.leaf:
            node.keys.insert(i, key)
            return
        if len(node.children[i].keys) == 2 * self.t - 1:
            self._split_child(node, i)
            if key > node.keys[i]:
                i += 1
        self._insert_nonfull(node.children[i], key)

    # delete -------------------------------------------------------------
    def erase(self, key):
        if key not in self:
            return False
        self._erase(self._root, key)
        if not self._root.keys and not self._root.leaf:
            self._root = self._root.children[0]
        self._n -= 1
        return True

    def _erase(self, node, key):
        t = self.t
        i = bisect.bisect_left(node.keys, key)
        if i < len(node.keys) and node.keys[i] == key:
            if node.leaf:
                node.keys.pop(i)
            else:
                left, right = node.children[i], node.children[i + 1]
                if len(left.keys) >= t:
                    pred = self._max_key(left)
                    node.keys[i] = pred
                    self._erase(left, pred)
                elif len(right.keys) >= t:
                    succ = self._min_key(right)
                    node.keys[i] = succ
                    self._erase(right, succ)
                else:
                    self._merge_children(node, i)
                    self._erase(node.children[i], key)
            return
        if node.leaf:
            return  # absent (guarded by caller)
        # ensure child i has >= t keys before descending
        if len(node.children[i].keys) == t - 1:
            i = self._fill(node, i)
        self._erase(node.children[i], key)

    @staticmethod
    def _max_key(node):
        while not node.leaf:
            node = node.children[-1]
        return node.keys[-1]

    @staticmethod
    def _min_key(node):
        while not node.leaf:
            node = node.children[0]
        return node.keys[0]

    def _merge_children(self, node, i):
        left, right = node.children[i], node.children[i + 1]
        left.keys.append(node.keys.pop(i))
        left.keys.extend(right.keys)
        left.children.extend(right.children)
        node.children.pop(i + 1)

    def _fill(self, node, i):
        """Give children[i] at least t keys; return its (maybe new) index."""
        t = self.t
        if i > 0 and len(node.children[i - 1].keys) >= t:
            child, sib = node.children[i], node.children[i - 1]
            child.keys.insert(0, node.keys[i - 1])
            node.keys[i - 1] = sib.keys.pop()
            if not child.leaf:
                child.children.insert(0, sib.children.pop())
            return i
        if i < len(node.children) - 1 and len(node.children[i + 1].keys) >= t:
            child, sib = node.children[i], node.children[i + 1]
            child.keys.append(node.keys[i])
            node.keys[i] = sib.keys.pop(0)
            if not child.leaf:
                child.children.append(sib.children.pop(0))
            return i
        if i > 0:
            self._merge_children(node, i - 1)
            return i - 1
        self._merge_children(node, i)
        return i

    # views --------------------------------------------------------------
    def inorder(self):
        out = []

        def walk(node):
            for i, k in enumerate(node.keys):
                if not node.leaf:
                    walk(node.children[i])
                out.append(k)
            if not node.leaf:
                walk(node.children[-1])

        walk(self._root)
        return out

    def height(self):
        node, h = self._root, 1
        while not node.leaf:
            node, h = node.children[0], h + 1
        return h

    def levels(self):
        """[[keys per node], ...] per depth, for the visualizer."""
        out, level = [], [self._root]
        while level:
            out.append([list(n.keys) for n in level])
            level = [c for n in level if not n.leaf for c in n.children]
        return out

    def check_invariants(self):
        depths = []

        def walk(node, lo, hi, depth, is_root):
            assert node.keys == sorted(node.keys)
            if not is_root:
                assert self.t - 1 <= len(node.keys) <= 2 * self.t - 1
            else:
                assert len(node.keys) <= 2 * self.t - 1
            for k in node.keys:
                assert (lo is None or lo < k) and (hi is None or k < hi)
            if node.leaf:
                depths.append(depth)
            else:
                assert len(node.children) == len(node.keys) + 1
                bounds = [lo] + node.keys + [hi]
                for i, child in enumerate(node.children):
                    walk(child, bounds[i], bounds[i + 1], depth + 1, False)

        walk(self._root, None, None, 0, True)
        assert len(set(depths)) <= 1, "leaves at differing depths"
        return True

    def __len__(self):
        return self._n

    def __iter__(self):
        return iter(self.inorder())
