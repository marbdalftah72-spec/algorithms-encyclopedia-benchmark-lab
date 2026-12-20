"""Deque on a circular (ring) buffer with geometric growth.

Proof notes: head/tail move modulo capacity, so push/pop at either end
touch exactly one slot: O(1) worst case except growth.  Doubling on
full (and halving below 1/4 full, avoiding thrash at the boundary)
makes growth amortised O(1) by the standard potential argument
(Phi = |2n - cap| pays for the copy).  Indexing is O(1): slot =
(head + i) mod cap.  A fixed-capacity ring overwrites the oldest item
instead of growing -- the classic streaming buffer.  Space O(n).
"""
from __future__ import annotations


class RingDeque:
    def __init__(self, items=None):
        self._cap = 8
        self._buf = [None] * self._cap
        self._head = 0
        self._n = 0
        for x in items or ():
            self.append(x)

    def _resize(self, cap):
        old = self.to_list()
        self._cap, self._buf, self._head = cap, [None] * cap, 0
        self._buf[:self._n] = old

    def append(self, x):
        if self._n == self._cap:
            self._resize(self._cap * 2)
        self._buf[(self._head + self._n) % self._cap] = x
        self._n += 1

    def appendleft(self, x):
        if self._n == self._cap:
            self._resize(self._cap * 2)
        self._head = (self._head - 1) % self._cap
        self._buf[self._head] = x
        self._n += 1

    def _maybe_shrink(self):
        if self._cap > 8 and self._n <= self._cap // 4:
            self._resize(self._cap // 2)

    def pop(self):
        if not self._n:
            raise IndexError("pop from empty deque")
        i = (self._head + self._n - 1) % self._cap
        x, self._buf[i] = self._buf[i], None
        self._n -= 1
        self._maybe_shrink()
        return x

    def popleft(self):
        if not self._n:
            raise IndexError("popleft from empty deque")
        x, self._buf[self._head] = self._buf[self._head], None
        self._head = (self._head + 1) % self._cap
        self._n -= 1
        self._maybe_shrink()
        return x

    def __getitem__(self, i):
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError(i)
        return self._buf[(self._head + i) % self._cap]

    def to_list(self):
        return [self[i] for i in range(self._n)]

    def __len__(self):
        return self._n

    def __iter__(self):
        return iter(self.to_list())

    def __bool__(self):
        return bool(self._n)


class FixedRingBuffer:
    """Bounded ring: pushing when full overwrites the oldest item."""

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError(capacity)
        self._cap, self._buf = capacity, [None] * capacity
        self._head = self._n = 0

    def push(self, x):
        """Append; return the overwritten item or None."""
        overwritten = None
        if self._n == self._cap:
            overwritten = self._buf[self._head]
            self._buf[self._head] = x
            self._head = (self._head + 1) % self._cap
        else:
            self._buf[(self._head + self._n) % self._cap] = x
            self._n += 1
        return overwritten

    def to_list(self):
        return [self._buf[(self._head + i) % self._cap] for i in range(self._n)]

    def __len__(self):
        return self._n

    def __iter__(self):
        return iter(self.to_list())
