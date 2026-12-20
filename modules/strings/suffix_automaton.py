"""Suffix automaton (SAM) -- the minimal DFA recognising all substrings.

Each state represents a set of substrings (the endpos-equivalence class
of suffixes of some string) whose lengths form a contiguous interval
``(link.len, state.len]``.  Extending the text by one character adds at
most two states (the new ``last`` and possibly a clone), so a text of
length n has at most 2n-1 states (n >= 2) and at most 3n-4 transitions.

Complexity notes
----------------
Construction is O(n) amortised: suffix-link walks during extension
strictly decrease state length, and lengths only grow via the new
``last`` -- the standard potential argument.  With dict transitions
each step is amortised O(1).  Substring membership for a pattern of
length m is O(m); occurrence counting is O(m) after an O(n) endpos
propagation (counting sort of states by length, then pushing counts
along suffix links).  Number of distinct substrings is
``sum(state.len - link.len)`` over all states, O(n).
"""

from __future__ import annotations


class _State:
    __slots__ = ("next", "link", "length", "occ", "first_pos")

    def __init__(self, length: int = 0) -> None:
        self.next: dict[str, int] = {}
        self.link: int = -1
        self.length = length
        self.occ = 0  # endpos count (filled by propagation)
        self.first_pos = -1  # an end position of this state's substrings


class SuffixAutomaton:
    """SAM built incrementally; ``extend`` may be called repeatedly.

    >>> sam = SuffixAutomaton("banana")
    >>> sam.contains("nan"), sam.contains("nab")
    (True, False)
    >>> sam.count_occurrences("ana")
    2
    >>> sam.distinct_substrings()
    15
    """

    def __init__(self, text: str = "") -> None:
        self.states: list[_State] = [_State()]
        self.last = 0
        self.text_length = 0
        self._occ_dirty = True
        for ch in text:
            self.extend(ch)

    def extend(self, ch: str) -> None:
        """Append one character.  Amortised O(1)."""
        cur = len(self.states)
        self.states.append(_State(self.states[self.last].length + 1))
        self.states[cur].occ = 1  # each new end position starts here
        self.states[cur].first_pos = self.text_length
        self.text_length += 1
        p = self.last
        while p != -1 and ch not in self.states[p].next:
            self.states[p].next[ch] = cur
            p = self.states[p].link
        if p == -1:
            self.states[cur].link = 0
        else:
            q = self.states[p].next[ch]
            if self.states[p].length + 1 == self.states[q].length:
                self.states[cur].link = q
            else:
                clone = len(self.states)
                clone_state = _State(self.states[p].length + 1)
                clone_state.next = dict(self.states[q].next)
                clone_state.link = self.states[q].link
                clone_state.first_pos = self.states[q].first_pos
                clone_state.occ = 0  # clones own no end position initially
                self.states.append(clone_state)
                while p != -1 and self.states[p].next.get(ch) == q:
                    self.states[p].next[ch] = clone
                    p = self.states[p].link
                self.states[q].link = self.states[cur].link = clone
        self.last = cur
        self._occ_dirty = True

    # -- internal -----------------------------------------------------
    def _walk(self, pattern: str) -> int:
        """State reached by ``pattern`` from the root, or -1."""
        state = 0
        for ch in pattern:
            nxt = self.states[state].next.get(ch)
            if nxt is None:
                return -1
            state = nxt
        return state

    def _propagate_occ(self) -> None:
        """Push endpos counts along suffix links, longest states first."""
        if not self._occ_dirty:
            return
        max_len = max(s.length for s in self.states)
        bucket: list[list[int]] = [[] for _ in range(max_len + 1)]
        for i, state in enumerate(self.states):
            bucket[state.length].append(i)
        for length in range(max_len, 0, -1):
            for i in bucket[length]:
                link = self.states[i].link
                if link >= 0:
                    self.states[link].occ += self.states[i].occ
        self._occ_dirty = False

    # -- queries ------------------------------------------------------
    def contains(self, pattern: str) -> bool:
        """True iff ``pattern`` is a substring (empty string: True)."""
        return self._walk(pattern) != -1

    def count_occurrences(self, pattern: str) -> int:
        """Number of (possibly overlapping) occurrences of ``pattern``.

        The empty pattern occurs ``text_length + 1`` times by the
        package convention.
        """
        if not pattern:
            return self.text_length + 1
        state = self._walk(pattern)
        if state == -1:
            return 0
        self._propagate_occ()
        return self.states[state].occ

    def distinct_substrings(self) -> int:
        """Number of distinct non-empty substrings, O(number of states)."""
        total = 0
        for state in self.states[1:]:
            total += state.length - self.states[state.link].length
        return total

    def longest_common_substring(self, other: str) -> str:
        """A longest substring shared with ``other``.  O(len(other))."""
        state, length = 0, 0
        best_len, best_end = 0, -1
        for i, ch in enumerate(other):
            if ch in self.states[state].next:
                state = self.states[state].next[ch]
                length += 1
            else:
                while state != -1 and ch not in self.states[state].next:
                    state = self.states[state].link
                if state == -1:
                    state, length = 0, 0
                    continue
                length = self.states[state].length + 1
                state = self.states[state].next[ch]
            if length > best_len:
                best_len, best_end = length, i
        if best_len == 0:
            return ""
        return other[best_end - best_len + 1 : best_end + 1]

    def longest_repeated_substring(self, text: str) -> str:
        """A longest substring occurring at least twice.

        ``text`` must be the string the automaton was built from (used
        to materialise the substring from a stored end position).
        """
        self._propagate_occ()
        best_state, best_len = -1, 0
        for i, state in enumerate(self.states):
            if state.occ >= 2 and state.length > best_len:
                best_state, best_len = i, state.length
        if best_state == -1:
            return ""
        end = self.states[best_state].first_pos
        return text[end - best_len + 1 : end + 1]

    def shortest_absent_substring(self, alphabet: str) -> str:
        """Shortest string over ``alphabet`` that is NOT a substring.

        BFS over states by increasing length.  Always terminates: a
        finite text misses some string over any non-empty alphabet.
        """
        if not alphabet:
            raise ValueError("alphabet must be non-empty")
        from collections import deque

        queue: deque[tuple[int, str]] = deque([(0, "")])
        seen = {0}
        while queue:
            state, prefix = queue.popleft()
            for ch in alphabet:
                nxt = self.states[state].next.get(ch)
                if nxt is None:
                    return prefix + ch
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, prefix + ch))
        raise AssertionError("unreachable: BFS exhausted a finite automaton")
