"""Red-black tree (ordered set) with insert and delete fix-ups.

Invariants: root black; red nodes have black children; every root-to-
leaf path contains the same number of black nodes (black-height bh).
Proof notes: a subtree of black-height bh has >= 2^bh - 1 nodes, and
bh >= height/2 (no two reds in a row), hence height <= 2*log2(n+1).
Insert/delete follow one path plus O(1) rotations and O(log n)
recolourings: O(log n) worst case.  Space O(n).  A single shared NIL
sentinel (black) simplifies delete fix-up.
"""
from __future__ import annotations

RED, BLACK = True, False


class _Node:
    __slots__ = ("key", "color", "left", "right", "parent")

    def __init__(self, key, color=RED):
        self.key, self.color = key, color
        self.left = self.right = self.parent = None


class RedBlackTree:
    def __init__(self, keys=None):
        self._nil = _Node(None, BLACK)
        self._nil.left = self._nil.right = self._nil.parent = self._nil
        self._root = self._nil
        self._n = 0
        for k in keys or ():
            self.insert(k)

    # rotations ----------------------------------------------------------
    def _rot_left(self, x):
        y = x.right
        x.right = y.left
        if y.left is not self._nil:
            y.left.parent = x
        y.parent = x.parent
        if x.parent is self._nil:
            self._root = y
        elif x is x.parent.left:
            x.parent.left = y
        else:
            x.parent.right = y
        y.left, x.parent = x, y

    def _rot_right(self, x):
        y = x.left
        x.left = y.right
        if y.right is not self._nil:
            y.right.parent = x
        y.parent = x.parent
        if x.parent is self._nil:
            self._root = y
        elif x is x.parent.right:
            x.parent.right = y
        else:
            x.parent.left = y
        y.right, x.parent = x, y

    # search -------------------------------------------------------------
    def _find(self, key):
        node = self._root
        while node is not self._nil and node.key != key:
            node = node.left if key < node.key else node.right
        return node

    def __contains__(self, key):
        return self._find(key) is not self._nil

    # insert -------------------------------------------------------------
    def insert(self, key):
        if key in self:
            return False
        node = _Node(key)
        node.left = node.right = node.parent = self._nil
        parent, cur = self._nil, self._root
        while cur is not self._nil:
            parent = cur
            cur = cur.left if key < cur.key else cur.right
        node.parent = parent
        if parent is self._nil:
            self._root = node
        elif key < parent.key:
            parent.left = node
        else:
            parent.right = node
        self._n += 1
        self._insert_fix(node)
        return True

    def _insert_fix(self, z):
        while z.parent.color == RED:
            gp = z.parent.parent
            if z.parent is gp.left:
                uncle = gp.right
                if uncle.color == RED:                      # case 1
                    z.parent.color = uncle.color = BLACK
                    gp.color = RED
                    z = gp
                else:
                    if z is z.parent.right:                 # case 2
                        z = z.parent
                        self._rot_left(z)
                    z.parent.color = BLACK                  # case 3
                    gp.color = RED
                    self._rot_right(gp)
            else:
                uncle = gp.left
                if uncle.color == RED:
                    z.parent.color = uncle.color = BLACK
                    gp.color = RED
                    z = gp
                else:
                    if z is z.parent.left:
                        z = z.parent
                        self._rot_right(z)
                    z.parent.color = BLACK
                    gp.color = RED
                    self._rot_left(gp)
        self._root.color = BLACK

    # delete -------------------------------------------------------------
    def _transplant(self, u, v):
        if u.parent is self._nil:
            self._root = v
        elif u is u.parent.left:
            u.parent.left = v
        else:
            u.parent.right = v
        v.parent = u.parent

    def _minimum(self, node):
        while node.left is not self._nil:
            node = node.left
        return node

    def erase(self, key):
        z = self._find(key)
        if z is self._nil:
            return False
        y, y_color = z, z.color
        if z.left is self._nil:
            x = z.right
            self._transplant(z, z.right)
        elif z.right is self._nil:
            x = z.left
            self._transplant(z, z.left)
        else:
            y = self._minimum(z.right)
            y_color = y.color
            x = y.right
            if y.parent is z:
                x.parent = y
            else:
                self._transplant(y, y.right)
                y.right = z.right
                y.right.parent = y
            self._transplant(z, y)
            y.left = z.left
            y.left.parent = y
            y.color = z.color
        self._n -= 1
        if y_color == BLACK:
            self._delete_fix(x)
        return True

    def _delete_fix(self, x):
        while x is not self._root and x.color == BLACK:
            if x is x.parent.left:
                w = x.parent.right
                if w.color == RED:                          # case 1
                    w.color = BLACK
                    x.parent.color = RED
                    self._rot_left(x.parent)
                    w = x.parent.right
                if w.left.color == BLACK and w.right.color == BLACK:
                    w.color = RED                           # case 2
                    x = x.parent
                else:
                    if w.right.color == BLACK:              # case 3
                        w.left.color = BLACK
                        w.color = RED
                        self._rot_right(w)
                        w = x.parent.right
                    w.color = x.parent.color                # case 4
                    x.parent.color = BLACK
                    w.right.color = BLACK
                    self._rot_left(x.parent)
                    x = self._root
            else:
                w = x.parent.left
                if w.color == RED:
                    w.color = BLACK
                    x.parent.color = RED
                    self._rot_right(x.parent)
                    w = x.parent.left
                if w.right.color == BLACK and w.left.color == BLACK:
                    w.color = RED
                    x = x.parent
                else:
                    if w.left.color == BLACK:
                        w.right.color = BLACK
                        w.color = RED
                        self._rot_left(w)
                        w = x.parent.left
                    w.color = x.parent.color
                    x.parent.color = BLACK
                    w.left.color = BLACK
                    self._rot_right(x.parent)
                    x = self._root
        x.color = BLACK

    # views --------------------------------------------------------------
    def inorder(self):
        out, stack, node = [], [], self._root
        while stack or node is not self._nil:
            while node is not self._nil:
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append(node.key)
            node = node.right
        return out

    def height(self):
        def h(node):
            return 0 if node is self._nil else 1 + max(h(node.left), h(node.right))
        return h(self._root)

    def check_invariants(self):
        assert self._root.color == BLACK

        def walk(node, lo, hi):
            if node is self._nil:
                return 1  # NIL counts as one black
            assert lo is None or lo < node.key
            assert hi is None or node.key < hi
            if node.color == RED:
                assert node.left.color == BLACK and node.right.color == BLACK
            lb = walk(node.left, lo, node.key)
            rb = walk(node.right, node.key, hi)
            assert lb == rb, f"black-height mismatch at {node.key}"
            return lb + (1 if node.color == BLACK else 0)

        walk(self._root, None, None)
        return True

    def __len__(self):
        return self._n

    def __iter__(self):
        return iter(self.inorder())
