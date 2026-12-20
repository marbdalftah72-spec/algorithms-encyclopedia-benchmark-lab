"""Trie (prefix tree) and trie-based search.

A trie stores a set of words as a tree of characters: each root-to-node
path spells a prefix, and nodes flagged terminal mark complete words.
Words sharing a prefix share nodes, so total space is O(total length of
distinct prefixes) <= O(total word length), and lookup/insert/delete of
a word of length m cost O(m) dict steps -- independent of how many
words are stored (contrast a balanced BST's O(m log N) comparisons).

Trie-based search applications included here:
- autocomplete / prefix enumeration (DFS from the prefix node),
- wildcard search where '.' matches any single character
  (branching DFS; worst case O(number of trie nodes)),
- longest word in the trie that is a prefix of a query,
- counting words with a given prefix in O(m) via subtree counters.
"""

from __future__ import annotations


class _TrieNode:
    __slots__ = ("children", "is_word", "word_count", "prefix_count")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.is_word = False
        self.word_count = 0  # times this exact word was inserted
        self.prefix_count = 0  # words in this subtree (with multiplicity)


class Trie:
    """A multiset of words with prefix queries.

    >>> t = Trie(["apple", "app", "application", "banana"])
    >>> t.search("app"), t.search("appl"), t.starts_with("appl")
    (True, False, True)
    >>> t.autocomplete("app")
    ['app', 'apple', 'application']
    """

    def __init__(self, words: list[str] | None = None) -> None:
        self.root = _TrieNode()
        self._size = 0  # distinct words
        self._total = 0  # insertions, with multiplicity
        for word in words or []:
            self.insert(word)

    def __len__(self) -> int:
        return self._size

    def __contains__(self, word: str) -> bool:
        return self.search(word)

    # -- mutation -----------------------------------------------------
    def insert(self, word: str) -> None:
        """Insert ``word`` (duplicates increase its count).  O(len(word))."""
        node = self.root
        node.prefix_count += 1
        for ch in word:
            node = node.children.setdefault(ch, _TrieNode())
            node.prefix_count += 1
        if not node.is_word:
            node.is_word = True
            self._size += 1
        node.word_count += 1
        self._total += 1

    def delete(self, word: str) -> bool:
        """Remove one occurrence of ``word``; True iff it was present.

        Prunes nodes that no longer lead to any word.  O(len(word)).
        """
        path: list[tuple[_TrieNode, str]] = []
        node = self.root
        for ch in word:
            child = node.children.get(ch)
            if child is None:
                return False
            path.append((node, ch))
            node = child
        if not node.is_word:
            return False
        node.word_count -= 1
        self._total -= 1
        self.root.prefix_count -= 1
        for parent, ch in path:
            parent.children[ch].prefix_count -= 1
        if node.word_count > 0:
            return True
        node.is_word = False
        self._size -= 1
        # Prune dead branches bottom-up.
        for parent, ch in reversed(path):
            child = parent.children[ch]
            if child.prefix_count == 0:
                del parent.children[ch]
            else:
                break
        return True

    # -- queries ------------------------------------------------------
    def _find_node(self, prefix: str) -> _TrieNode | None:
        node = self.root
        for ch in prefix:
            nxt = node.children.get(ch)
            if nxt is None:
                return None
            node = nxt
        return node

    def search(self, word: str) -> bool:
        """True iff ``word`` was inserted (and not fully deleted)."""
        node = self._find_node(word)
        return node is not None and node.is_word

    def count_word(self, word: str) -> int:
        """How many times ``word`` was inserted minus deletions."""
        node = self._find_node(word)
        return node.word_count if node is not None else 0

    def starts_with(self, prefix: str) -> bool:
        """True iff some stored word has ``prefix`` as a prefix."""
        return self._find_node(prefix) is not None

    def count_with_prefix(self, prefix: str) -> int:
        """Number of stored words (with multiplicity) having ``prefix``."""
        node = self._find_node(prefix)
        return node.prefix_count if node is not None else 0

    def autocomplete(self, prefix: str, limit: int | None = None) -> list[str]:
        """All distinct stored words with ``prefix``, sorted.

        Cost is O(size of the subtree under the prefix node); output is
        sorted because children are visited in sorted character order.
        """
        node = self._find_node(prefix)
        if node is None:
            return []
        results: list[str] = []

        def dfs(current: _TrieNode, built: str) -> None:
            if limit is not None and len(results) >= limit:
                return
            if current.is_word:
                results.append(built)
            for ch in sorted(current.children):
                dfs(current.children[ch], built + ch)

        dfs(node, prefix)
        return results

    def wildcard_search(self, pattern: str) -> list[str]:
        """Words matching ``pattern`` where '.' matches any one character.

        >>> Trie(["cat", "cut", "dog", "cot"]).wildcard_search("c.t")
        ['cat', 'cot', 'cut']
        """
        results: list[str] = []

        def dfs(node: _TrieNode, i: int, built: str) -> None:
            if i == len(pattern):
                if node.is_word:
                    results.append(built)
                return
            ch = pattern[i]
            if ch == ".":
                for c in sorted(node.children):
                    dfs(node.children[c], i + 1, built + c)
            elif ch in node.children:
                dfs(node.children[ch], i + 1, built + ch)

        dfs(self.root, 0, "")
        return results

    def longest_prefix_of(self, query: str) -> str:
        """Longest stored word that is a prefix of ``query`` ('' if none)."""
        node = self.root
        best = ""  # the empty word, if stored, is a prefix of everything
        for i, ch in enumerate(query):
            nxt = node.children.get(ch)
            if nxt is None:
                break
            node = nxt
            if node.is_word:
                best = query[: i + 1]
        return best

    def words(self) -> list[str]:
        """All distinct stored words, sorted."""
        return self.autocomplete("")


def longest_common_prefix(words: list[str]) -> str:
    """Longest common prefix of all ``words``, via a trie walk.

    >>> longest_common_prefix(["flower", "flow", "flight"])
    'fl'
    >>> longest_common_prefix([])
    ''
    """
    if not words:
        return ""
    trie = Trie(words)
    node = trie.root
    prefix_chars: list[str] = []
    # Descend while every word passes through exactly one child and no
    # word ends here (a word ending here caps the common prefix).
    while len(node.children) == 1 and not node.is_word:
        (ch, node), = node.children.items()
        prefix_chars.append(ch)
    return "".join(prefix_chars)
