"""Hash tables from scratch: chaining and open addressing.

Proof notes (uniform hashing, load factor alpha=n/m): chaining has
expected chain length alpha, so search/insert/delete are expected
O(1+alpha).  Open addressing (linear probing here) has expected probe
count ~ (1/2)(1+1/(1-alpha)) for a hit and (1/2)(1+1/(1-alpha)^2)
for a miss, which explodes as alpha->1; hence we resize (double) at
alpha>0.7 and shrink at alpha<0.15.  Doubling makes resizing amortised
O(1) per insert: total copy cost over n inserts is 1+2+4+...<2n.
Deletion in open addressing uses tombstones so probe chains that pass
through the slot stay intact; tombstones are cleared on resize.
Worst case O(n) under adversarial hashing.  Space O(n).
"""
from __future__ import annotations


def _hash(key):
    # FNV-1a over repr for non-int keys; splitmix-style mix for ints.
    if isinstance(key, int):
        x = (key + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return x ^ (x >> 31)
    h = 0xCBF29CE484222325
    for b in repr(key).encode():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class ChainingHashTable:
    def __init__(self, capacity=16):
        self._cap = max(4, capacity)
        self._buckets = [[] for _ in range(self._cap)]
        self._n = 0

    def _bucket(self, key):
        return self._buckets[_hash(key) % self._cap]

    def _resize(self, cap):
        old = [pair for b in self._buckets for pair in b]
        self._cap, self._buckets, self._n = cap, [[] for _ in range(cap)], 0
        for k, v in old:
            self.put(k, v)

    def put(self, key, value):
        bucket = self._bucket(key)
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self._n += 1
        if self._n > 0.75 * self._cap:
            self._resize(self._cap * 2)

    def get(self, key, default=None):
        for k, v in self._bucket(key):
            if k == key:
                return v
        return default

    def delete(self, key):
        bucket = self._bucket(key)
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket.pop(i)
                self._n -= 1
                if self._cap > 16 and self._n < 0.15 * self._cap:
                    self._resize(self._cap // 2)
                return True
        return False

    def __contains__(self, key):
        return any(k == key for k, _ in self._bucket(key))

    def __len__(self):
        return self._n

    def items(self):
        return [pair for b in self._buckets for pair in b]

    @property
    def load_factor(self):
        return self._n / self._cap

    @property
    def capacity(self):
        return self._cap


_EMPTY, _TOMB = object(), object()


class OpenAddressingHashTable:
    """Linear probing with tombstones and resizing."""

    def __init__(self, capacity=16):
        self._cap = 4
        while self._cap < capacity:
            self._cap *= 2
        self._keys = [_EMPTY] * self._cap
        self._vals = [None] * self._cap
        self._n = self._used = 0  # used = live + tombstones

    def _probe(self, key):
        """Index of key, or of the slot where it would be inserted."""
        mask, i, first_tomb = self._cap - 1, _hash(key) & (self._cap - 1), None
        while True:
            cur = self._keys[i]
            if cur is _EMPTY:
                return first_tomb if first_tomb is not None else i, False
            if cur is _TOMB:
                if first_tomb is None:
                    first_tomb = i
            elif cur == key:
                return i, True
            i = (i + 1) & mask

    def _resize(self, cap):
        pairs = [(k, v) for k, v in zip(self._keys, self._vals)
                 if k is not _EMPTY and k is not _TOMB]
        self._cap = cap
        self._keys, self._vals = [_EMPTY] * cap, [None] * cap
        self._n = self._used = 0
        for k, v in pairs:
            self.put(k, v)

    def put(self, key, value):
        i, found = self._probe(key)
        if found:
            self._vals[i] = value
            return
        if self._keys[i] is _EMPTY:
            self._used += 1
        self._keys[i], self._vals[i] = key, value
        self._n += 1
        if self._used > 0.7 * self._cap:
            self._resize(self._cap * 2)

    def get(self, key, default=None):
        i, found = self._probe(key)
        return self._vals[i] if found else default

    def delete(self, key):
        i, found = self._probe(key)
        if not found:
            return False
        self._keys[i], self._vals[i] = _TOMB, None
        self._n -= 1
        if self._cap > 16 and self._n < 0.15 * self._cap:
            self._resize(self._cap // 2)
        return True

    def __contains__(self, key):
        return self._probe(key)[1]

    def __len__(self):
        return self._n

    def items(self):
        return [(k, v) for k, v in zip(self._keys, self._vals)
                if k is not _EMPTY and k is not _TOMB]

    @property
    def load_factor(self):
        return self._n / self._cap

    @property
    def capacity(self):
        return self._cap
