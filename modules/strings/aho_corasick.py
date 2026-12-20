"""Aho-Corasick multi-pattern matching.

All patterns are stored in a trie.  Each node gets a failure link to
the node representing the longest proper suffix of the node's string
that is also a trie node -- exactly KMP's prefix function generalised
to a trie.  Scanning the text maintains the node for the longest suffix
of the consumed text that is a prefix of some pattern; failure links
are followed on mismatch, and every pattern ending at the current
position is reported via output (dictionary-suffix) links.

Complexity proof sketch
-----------------------
Building: O(total pattern length) trie insertion plus a BFS for failure
links; each node/edge is processed once, so O(total length) with dict
transitions (amortised -- following failure links while building is
bounded the same way as in KMP, by depth increases vs. decreases).
Scanning: the current depth increases by at most 1 per text character
and every failure-link step strictly decreases it, so total failure
steps are O(n).  Reporting costs O(1) per match via output links.
Total: O(n + total pattern length + number of matches).
Space: O(total pattern length).
"""

from __future__ import annotations

from collections import deque


class _Node:
    __slots__ = ("next", "fail", "output", "out_link", "depth", "char", "parent")

    def __init__(self, depth: int = 0, char: str = "", parent: int = -1) -> None:
        self.next: dict[str, int] = {}
        self.fail: int = 0
        self.output: list[int] = []  # pattern indices ending exactly here
        self.out_link: int = -1  # nearest fail-ancestor with output, or -1
        self.depth = depth
        self.char = char  # character on the edge from parent
        self.parent = parent


class AhoCorasick:
    """Multi-pattern matcher.  Empty patterns are ignored (documented).

    >>> ac = AhoCorasick(["he", "she", "his", "hers"])
    >>> sorted(ac.search("ushers"))
    [(1, 1, 'she'), (2, 0, 'he'), (2, 3, 'hers')]
    """

    def __init__(self, patterns: list[str]) -> None:
        self.patterns = list(patterns)
        self.nodes: list[_Node] = [_Node()]
        for idx, pattern in enumerate(self.patterns):
            if pattern:
                self._insert(pattern, idx)
        self._build_failure_links()

    # -- construction -------------------------------------------------
    def _insert(self, pattern: str, idx: int) -> None:
        state = 0
        for ch in pattern:
            nxt = self.nodes[state].next.get(ch)
            if nxt is None:
                nxt = len(self.nodes)
                self.nodes[state].next[ch] = nxt
                self.nodes.append(
                    _Node(depth=self.nodes[state].depth + 1, char=ch, parent=state)
                )
            state = nxt
        self.nodes[state].output.append(idx)

    def _build_failure_links(self) -> None:
        queue: deque[int] = deque()
        for child in self.nodes[0].next.values():
            self.nodes[child].fail = 0
            queue.append(child)
        while queue:
            state = queue.popleft()
            node = self.nodes[state]
            # Output link: nearest failure ancestor that ends a pattern.
            fail_node = self.nodes[node.fail]
            node.out_link = node.fail if fail_node.output else fail_node.out_link
            for ch, child in node.next.items():
                f = node.fail
                while f and ch not in self.nodes[f].next:
                    f = self.nodes[f].fail
                self.nodes[child].fail = self.nodes[f].next.get(ch, 0)
                queue.append(child)

    # -- inspection (used by the visualizer) --------------------------
    def failure_links(self) -> list[int]:
        """``failure_links()[state]`` = failure target of ``state``."""
        return [node.fail for node in self.nodes]

    def node_strings(self) -> list[str]:
        """The string spelled from the root to each node."""
        result = [""] * len(self.nodes)
        for i, node in enumerate(self.nodes):
            if i:
                result[i] = result[node.parent] + node.char
        return result

    # -- searching ----------------------------------------------------
    def _step(self, state: int, ch: str) -> int:
        while state and ch not in self.nodes[state].next:
            state = self.nodes[state].fail
        return self.nodes[state].next.get(ch, 0)

    def search(self, text: str) -> list[tuple[int, int, str]]:
        """All matches as ``(start_index, pattern_index, pattern)``.

        Matches are emitted in order of end position; matches ending at
        the same position are emitted longest-pattern first.
        """
        matches: list[tuple[int, int, str]] = []
        nodes, patterns = self.nodes, self.patterns
        state = 0
        for i, ch in enumerate(text):
            # Inline _step: follow failure links until ch can be consumed.
            while state and ch not in nodes[state].next:
                state = nodes[state].fail
            state = nodes[state].next.get(ch, 0)
            node_id = state
            while node_id != -1:
                for idx in nodes[node_id].output:
                    pattern = patterns[idx]
                    matches.append((i - len(pattern) + 1, idx, pattern))
                node_id = nodes[node_id].out_link
        return matches

    def count_per_pattern(self, text: str) -> list[int]:
        """Occurrence count for each pattern, in pattern order."""
        counts = [0] * len(self.patterns)
        for _, idx, _ in self.search(text):
            counts[idx] += 1
        return counts

    def contains_any(self, text: str) -> bool:
        """True iff at least one pattern occurs in ``text``."""
        state = 0
        for ch in text:
            state = self._step(state, ch)
            if self.nodes[state].output or self.nodes[state].out_link != -1:
                return True
        return False


def aho_corasick_search(
    text: str, patterns: list[str]
) -> list[tuple[int, int, str]]:
    """Convenience wrapper: build an automaton and search once."""
    return AhoCorasick(patterns).search(text)
