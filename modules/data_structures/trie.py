"""Trie (prefix tree) with word counts and prefix enumeration.

Proof notes: insert/lookup/delete follow one node per character:
O(L) for a word of length L, independent of the number of stored
words.  Prefix enumeration costs O(L + total output size).  Space is
O(total characters) worst case, less when prefixes are shared.
Deleting prunes childless non-terminal nodes on the way back up.
"""
from __future__ import annotations


class _Node:
    __slots__ = ("children", "count", "is_word")

    def __init__(self):
        self.children, self.count, self.is_word = {}, 0, False


class Trie:
    def __init__(self, words=None):
        self._root, self._n = _Node(), 0
        for w in words or ():
            self.insert(w)

    def insert(self, word):
        node = self._root
        for ch in word:
            node = node.children.setdefault(ch, _Node())
            node.count += 1
        if not node.is_word:
            node.is_word = True
            self._n += 1
            return True
        return False

    def _walk(self, prefix):
        node = self._root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def __contains__(self, word):
        node = self._walk(word)
        return bool(node and node.is_word)

    def startswith(self, prefix):
        return self._walk(prefix) is not None

    def count_prefix(self, prefix):
        """How many inserted words (with duplicates) carry this prefix."""
        if prefix == "":
            return sum(c.count for c in self._root.children.values()) \
                if self._root.children else 0
        node = self._walk(prefix)
        return node.count if node else 0

    def words_with_prefix(self, prefix, limit=None):
        node = self._walk(prefix)
        if node is None:
            return []
        out = []

        def dfs(n, suffix):
            if limit is not None and len(out) >= limit:
                return
            if n.is_word:
                out.append(prefix + suffix)
            for ch in sorted(n.children):
                dfs(n.children[ch], suffix + ch)

        dfs(node, "")
        return out

    def erase(self, word):
        if word not in self:
            return False
        path = [self._root]
        node = self._root
        for ch in word:
            node = node.children[ch]
            node.count -= 1
            path.append(node)
        node.is_word = False
        self._n -= 1
        for depth in range(len(word), 0, -1):
            child, parent = path[depth], path[depth - 1]
            if child.count == 0 and not child.is_word and not child.children:
                del parent.children[word[depth - 1]]
            else:
                break
        return True

    def __len__(self):
        return self._n
