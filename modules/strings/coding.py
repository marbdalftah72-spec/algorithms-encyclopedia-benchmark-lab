"""Run-length encoding and Huffman coding.

Run-length encoding (RLE)
-------------------------
Replace each maximal run of equal symbols by (symbol, count).  O(n)
time/space.  Wins only when runs are long; worst case it expands data
(alternating symbols) -- the byte form caps counts at 255 and splits
longer runs.

Huffman coding
--------------
Builds an optimal prefix code for known symbol frequencies: repeatedly
merge the two least frequent nodes.  Optimality is the classic exchange
argument -- in some optimal tree the two rarest symbols are siblings at
maximum depth, so merging them and recursing (induction) is safe.
Building is O(sigma log sigma) with a heap; encoding/decoding are
O(total bits).  The expected code length L satisfies
H <= L < H + 1 (for at least two symbols) where H is the entropy
(each symbol's ideal length is -log2(p); Huffman rounds up to integers
in an optimal way).  Decoding walks the tree bit by bit, so the code
must be prefix-free -- guaranteed because symbols live only at leaves.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from itertools import count as _counter


# ---------------------------------------------------------------- RLE
def rle_encode(s: str) -> list[tuple[str, int]]:
    """Run-length encode as (character, run length) pairs.

    >>> rle_encode("aaabbc")
    [('a', 3), ('b', 2), ('c', 1)]
    >>> rle_encode("")
    []
    """
    runs: list[tuple[str, int]] = []
    for ch in s:
        if runs and runs[-1][0] == ch:
            runs[-1] = (ch, runs[-1][1] + 1)
        else:
            runs.append((ch, 1))
    return runs


def rle_decode(runs: list[tuple[str, int]]) -> str:
    """Inverse of :func:`rle_encode`.  Rejects non-positive counts."""
    parts: list[str] = []
    for ch, run in runs:
        if run <= 0:
            raise ValueError("run length must be positive")
        if len(ch) != 1:
            raise ValueError("run symbol must be a single character")
        parts.append(ch * run)
    return "".join(parts)


def rle_encode_bytes(data: bytes) -> bytes:
    """Byte RLE: (count, value) pairs, count in 1..255."""
    out = bytearray()
    i = 0
    while i < len(data):
        j = i
        while j < len(data) and data[j] == data[i] and j - i < 255:
            j += 1
        out += bytes((j - i, data[i]))
        i = j
    return bytes(out)


def rle_decode_bytes(data: bytes) -> bytes:
    """Inverse of :func:`rle_encode_bytes`."""
    if len(data) % 2:
        raise ValueError("encoded RLE bytes must have even length")
    out = bytearray()
    for i in range(0, len(data), 2):
        run, value = data[i], data[i + 1]
        if run == 0:
            raise ValueError("run length must be positive")
        out += bytes([value]) * run
    return bytes(out)


# ------------------------------------------------------------ Huffman
class _HuffmanNode:
    __slots__ = ("symbol", "left", "right")

    def __init__(
        self,
        symbol: str | None = None,
        left: "_HuffmanNode | None" = None,
        right: "_HuffmanNode | None" = None,
    ) -> None:
        self.symbol = symbol
        self.left = left
        self.right = right


class HuffmanCode:
    """Huffman code built from a text or an explicit frequency table.

    >>> code = HuffmanCode.from_text("aabbc")
    >>> code.decode(code.encode("abcba"))
    'abcba'
    """

    def __init__(self, frequencies: dict[str, int]) -> None:
        freq = {s: f for s, f in frequencies.items() if f > 0}
        if not freq:
            raise ValueError("need at least one symbol with positive frequency")
        self.frequencies = freq
        self.root = self._build(freq)
        self.codes: dict[str, str] = {}
        self._collect(self.root, "")
        if len(freq) == 1:
            # Degenerate tree: give the only symbol the 1-bit code "0"
            # so encoding length still reflects the symbol count.
            self.codes = {next(iter(freq)): "0"}

    @classmethod
    def from_text(cls, text: str) -> "HuffmanCode":
        if not text:
            raise ValueError("cannot build a Huffman code from empty text")
        return cls(dict(Counter(text)))

    @staticmethod
    def _build(freq: dict[str, int]) -> _HuffmanNode:
        tie = _counter()  # deterministic tie-breaking, avoids node compares
        heap: list[tuple[int, int, _HuffmanNode]] = [
            (f, next(tie), _HuffmanNode(symbol=s)) for s, f in sorted(freq.items())
        ]
        heapq.heapify(heap)
        while len(heap) > 1:
            f1, _, left = heapq.heappop(heap)
            f2, _, right = heapq.heappop(heap)
            heapq.heappush(heap, (f1 + f2, next(tie), _HuffmanNode(left=left, right=right)))
        return heap[0][2]

    def _collect(self, node: _HuffmanNode, prefix: str) -> None:
        if node.symbol is not None:
            self.codes[node.symbol] = prefix
            return
        assert node.left is not None and node.right is not None
        self._collect(node.left, prefix + "0")
        self._collect(node.right, prefix + "1")

    # -- encode / decode ----------------------------------------------
    def encode(self, text: str) -> str:
        """Encode to a '0'/'1' string.  Unknown symbols raise KeyError."""
        try:
            return "".join(self.codes[ch] for ch in text)
        except KeyError as exc:
            raise KeyError(f"symbol {exc.args[0]!r} not in Huffman alphabet") from None

    def decode(self, bits: str) -> str:
        """Decode a '0'/'1' string.  Truncated/invalid input raises."""
        if set(bits) - {"0", "1"}:
            raise ValueError("bits must contain only '0' and '1'")
        if len(self.frequencies) == 1:
            symbol = next(iter(self.frequencies))
            if "1" in bits:
                raise ValueError("invalid code for single-symbol alphabet")
            return symbol * len(bits)
        out: list[str] = []
        node = self.root
        for bit in bits:
            node = node.left if bit == "0" else node.right
            assert node is not None
            if node.symbol is not None:
                out.append(node.symbol)
                node = self.root
        if node is not self.root:
            raise ValueError("truncated Huffman bit string")
        return "".join(out)

    def encode_packed(self, text: str) -> tuple[bytes, int]:
        """Encode and pack bits into bytes; returns (bytes, bit_length)."""
        bits = self.encode(text)
        padding = (-len(bits)) % 8
        padded = bits + "0" * padding
        packed = bytes(int(padded[i : i + 8], 2) for i in range(0, len(padded), 8))
        return packed, len(bits)

    def decode_packed(self, packed: bytes, bit_length: int) -> str:
        """Inverse of :func:`encode_packed`."""
        bits = "".join(f"{byte:08b}" for byte in packed)[:bit_length]
        return self.decode(bits)

    # -- statistics ----------------------------------------------------
    def average_code_length(self) -> float:
        """Expected bits per symbol under the build frequencies."""
        total = sum(self.frequencies.values())
        return (
            sum(self.frequencies[s] * len(self.codes[s]) for s in self.frequencies)
            / total
        )

    def entropy(self) -> float:
        """Shannon entropy (bits/symbol) of the build distribution."""
        total = sum(self.frequencies.values())
        return -sum(
            (f / total) * math.log2(f / total) for f in self.frequencies.values()
        )

    def is_prefix_free(self) -> bool:
        """Verify no codeword is a prefix of another (by construction)."""
        codes = sorted(self.codes.values())
        return all(
            not codes[i + 1].startswith(codes[i]) for i in range(len(codes) - 1)
        )
