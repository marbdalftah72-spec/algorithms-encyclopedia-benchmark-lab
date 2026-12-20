"""AVL tree (ordered set): |height(left)-height(right)| <= 1 everywhere.

Proof notes: let N(h) be the fewest nodes in an AVL tree of height h.
N(h)=N(h-1)+N(h-2)+1 (Fibonacci-like), so N(h)=Omega(phi^h) and
h <= 1.44*log2(n+2): height is O(log n).  Insert/delete walk one path
and restore balance with O(1) rotations per level (insert needs at
most one single/double rotation; delete may need O(log n) of them).
All operations O(log n) worst case.  Space O(n).
"""
from __future__ import annotations


class _Node:
    __slots__ = ("key", "left", "right", "height")

    def __init__(self, key):
        self.key, self.left, self.right, self.height = key, None, None, 1


def _h(node):
    return node.height if node else 0


def _upd(node):
    node.height = 1 + max(_h(node.left), _h(node.right))
    return node


def _balance(node):
    return _h(node.left) - _h(node.right) if node else 0


def _rot_right(y):
    x, t = y.left, y.left.right
    x.right, y.left = y, t
    return _upd(_upd(y) and x)


def _rot_left(x):
    y, t = x.right, x.right.left
    y.left, x.right = x, t
    return _upd(_upd(x) and y)


def _rebalance(node):
    _upd(node)
    b = _balance(node)
    if b > 1:
        if _balance(node.left) < 0:
            node.left = _rot_left(node.left)
        return _rot_right(node)
    if b < -1:
        if _balance(node.right) > 0:
            node.right = _rot_right(node.right)
        return _rot_left(node)
    return node


class AVLTree:
    def __init__(self, keys=None):
        self._root, self._n = None, 0
        for k in keys or ():
            self.insert(k)

    def insert(self, key):
        if key in self:
            return False
        self._root = self._insert(self._root, key)
        self._n += 1
        return True

    def _insert(self, node, key):
        if not node:
            return _Node(key)
        if key < node.key:
            node.left = self._insert(node.left, key)
        else:
            node.right = self._insert(node.right, key)
        return _rebalance(node)

    def erase(self, key):
        if key not in self:
            return False
        self._root = self._erase(self._root, key)
        self._n -= 1
        return True

    def _erase(self, node, key):
        if key < node.key:
            node.left = self._erase(node.left, key)
        elif key > node.key:
            node.right = self._erase(node.right, key)
        else:
            if not node.left or not node.right:
                return node.left or node.right
            succ = node.right
            while succ.left:
                succ = succ.left
            node.key = succ.key
            node.right = self._erase(node.right, succ.key)
        return _rebalance(node)

    def __contains__(self, key):
        node = self._root
        while node:
            if key == node.key:
                return True
            node = node.left if key < node.key else node.right
        return False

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

    @property
    def height(self):
        return _h(self._root)

    def check_invariants(self):
        def walk(node, lo, hi):
            if not node:
                return 0
            assert lo is None or lo < node.key
            assert hi is None or node.key < hi
            lh = walk(node.left, lo, node.key)
            rh = walk(node.right, node.key, hi)
            assert abs(lh - rh) <= 1, f"AVL balance violated at {node.key}"
            assert node.height == 1 + max(lh, rh)
            return node.height
        walk(self._root, None, None)
        return True

    def __len__(self):
        return self._n

    def __iter__(self):
        return iter(self.inorder())
