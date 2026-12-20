"""Union-Find (disjoint-set union) with path compression + union by size.

Complexity proof note
---------------------
With both heuristics, a sequence of m operations on n elements costs
O(m * alpha(n)) amortised, where alpha is the inverse Ackermann
function -- at most 4 for any n that fits in this universe, i.e.
effectively constant.  Sketch (Tarjan 1975; CLRS ch. 21): union by size
alone bounds tree height by log2(n), because a node's tree at least
doubles in size each time its depth grows.  Path compression then
flattens trees on every find, and the rank/level accounting in CLRS
shows the total work of all finds is O(m alpha(n)).  Neither heuristic
alone achieves this bound.

Uses in this package: Kruskal's MST (cycle test per edge), connected
components, and the property tests' brute-force oracles.
"""

from __future__ import annotations

from typing import Dict, Hashable, Iterable, List

Node = Hashable


class UnionFind:
    """Disjoint sets over hashable elements, created lazily on first use."""

    def __init__(self, elements: Iterable[Node] = ()) -> None:
        self._parent: Dict[Node, Node] = {}
        self._size: Dict[Node, int] = {}
        self._components = 0
        for element in elements:
            self.add(element)

    def add(self, x: Node) -> None:
        """Create a singleton set {x} if x is new.  Amortised O(1)."""
        if x not in self._parent:
            self._parent[x] = x
            self._size[x] = 1
            self._components += 1

    def find(self, x: Node) -> Node:
        """Representative of x's set, with full path compression.

        Iterative two-pass version (no recursion-depth limit): walk to
        the root, then re-point every node on the path directly at it.
        """
        self.add(x)
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, x: Node, y: Node) -> bool:
        """Merge the sets of x and y (smaller under larger).

        Returns True if a merge happened, False if x and y were already
        in the same set -- the exact signal Kruskal needs to decide
        whether an edge closes a cycle.
        """
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self._size[rx] < self._size[ry]:
            rx, ry = ry, rx
        self._parent[ry] = rx
        self._size[rx] += self._size[ry]
        self._components -= 1
        return True

    def connected(self, x: Node, y: Node) -> bool:
        """True iff x and y are in the same set."""
        return self.find(x) == self.find(y)

    @property
    def component_count(self) -> int:
        return self._components

    def groups(self) -> Dict[Node, List[Node]]:
        """Map representative -> members.  O(n alpha(n))."""
        out: Dict[Node, List[Node]] = {}
        for x in list(self._parent):
            out.setdefault(self.find(x), []).append(x)
        return out

    def __contains__(self, x: Node) -> bool:
        return x in self._parent

    def __len__(self) -> int:
        return len(self._parent)
