"""Data structures encyclopedia: stdlib-only, from scratch.

Run tests:  python3 -m unittest discover -s tests -v   (from this dir)
Benchmark:  python3 bench.py          -> results.json
Visualizer: python3 visualizer.py     -> visualizer.html (+ .svg files)
"""
from .segment_tree import LazySegmentTree
from .fenwick import FenwickTree
from .sparse_table import SparseTable
from .dsu import DSU
from .heap import BinaryHeap, IndexedHeap
from .treap import Treap
from .avl import AVLTree
from .red_black import RedBlackTree
from .btree import BTree
from .trie import Trie
from .hash_table import ChainingHashTable, OpenAddressingHashTable
from .deque_ring import RingDeque, FixedRingBuffer
from .skip_list import SkipList
from .lru_cache import LRUCache
from .bloom_filter import BloomFilter
from .interval_tree import IntervalTree

__all__ = [
    "LazySegmentTree", "FenwickTree", "SparseTable", "DSU",
    "BinaryHeap", "IndexedHeap", "Treap", "AVLTree", "RedBlackTree",
    "BTree", "Trie", "ChainingHashTable", "OpenAddressingHashTable",
    "RingDeque", "FixedRingBuffer", "SkipList", "LRUCache",
    "BloomFilter", "IntervalTree",
]
