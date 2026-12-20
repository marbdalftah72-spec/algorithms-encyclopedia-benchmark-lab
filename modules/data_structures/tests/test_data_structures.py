"""Property tests: random operation sequences vs naive list/dict/set models.

Every structure is driven with the same seeded random ops as a trivially
correct model; any divergence fails.  Run from the module directory:
    python3 -m unittest discover -s tests -v
"""
import os
import random
import sys
import unittest
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from segment_tree import LazySegmentTree
from fenwick import FenwickTree
from sparse_table import SparseTable
from dsu import DSU
from heap import BinaryHeap, IndexedHeap
from treap import Treap
from avl import AVLTree
from red_black import RedBlackTree
from btree import BTree
from trie import Trie
from hash_table import ChainingHashTable, OpenAddressingHashTable
from deque_ring import RingDeque, FixedRingBuffer
from skip_list import SkipList
from lru_cache import LRUCache
from bloom_filter import BloomFilter
from interval_tree import IntervalTree

RNG = random.Random(20261218)
OPS = 4000


def rand_range(rng, n):
    a, b = rng.randrange(n), rng.randrange(n)
    return (a, b) if a <= b else (b, a)


class TestSegmentTree(unittest.TestCase):
    def test_random_vs_list(self):
        rng = random.Random(1)
        model = [rng.randint(-50, 50) for _ in range(97)]
        tree = LazySegmentTree(model)
        for _ in range(OPS):
            l, r = rand_range(rng, len(model))
            if rng.random() < 0.5:
                d = rng.randint(-20, 20)
                tree.range_add(l, r, d)
                for i in range(l, r + 1):
                    model[i] += d
            else:
                self.assertEqual(tree.range_sum(l, r), sum(model[l:r + 1]))
                self.assertEqual(tree.range_min(l, r), min(model[l:r + 1]))
                self.assertEqual(tree.range_max(l, r), max(model[l:r + 1]))
        self.assertEqual(tree.to_list(), model)

    def test_bounds(self):
        with self.assertRaises(IndexError):
            LazySegmentTree([1]).range_sum(0, 1)
        with self.assertRaises(ValueError):
            LazySegmentTree([])


class TestFenwick(unittest.TestCase):
    def test_random_vs_list(self):
        rng = random.Random(2)
        model = [rng.randint(0, 30) for _ in range(128)]
        bit = FenwickTree(model)
        for _ in range(OPS):
            if rng.random() < 0.5:
                i, d = rng.randrange(len(model)), rng.randint(0, 10)
                bit.add(i, d)
                model[i] += d
            else:
                l, r = rand_range(rng, len(model))
                self.assertEqual(bit.range_sum(l, r), sum(model[l:r + 1]))
        for k in (1, bit.total() // 2, bit.total()):
            idx = bit.find_kth(k)
            self.assertGreaterEqual(sum(model[:idx + 1]), k)
            self.assertLess(sum(model[:idx]), k)


class TestSparseTable(unittest.TestCase):
    def test_rmq_vs_naive(self):
        rng = random.Random(3)
        data = [rng.randint(-100, 100) for _ in range(257)]
        for op, fn in (("min", min), ("max", max)):
            st = SparseTable(data, op)
            for _ in range(2000):
                l, r = rand_range(rng, len(data))
                self.assertEqual(st.query(l, r), fn(data[l:r + 1]))
        import math
        st = SparseTable([abs(x) + 1 for x in data], "gcd")
        for _ in range(500):
            l, r = rand_range(rng, len(data))
            g = 0
            for x in data[l:r + 1]:
                g = math.gcd(g, abs(x) + 1)
            self.assertEqual(st.query(l, r), g)


class TestDSU(unittest.TestCase):
    def test_random_vs_bfs_model(self):
        rng = random.Random(4)
        n, dsu, edges = 200, DSU(200), []

        def connected(a, b):
            adj = {}
            for u, v in edges:
                adj.setdefault(u, []).append(v)
                adj.setdefault(v, []).append(u)
            seen, stack = {a}, [a]
            while stack:
                for w in adj.get(stack.pop(), []):
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
            return b in seen

        for _ in range(600):
            a, b = rng.randrange(n), rng.randrange(n)
            if rng.random() < 0.6:
                was = connected(a, b)
                self.assertEqual(dsu.union(a, b), not was)
                edges.append((a, b))
            else:
                self.assertEqual(dsu.connected(a, b), connected(a, b))
        self.assertEqual(sum(len(g) for g in dsu.groups()), n)
        self.assertEqual(len(dsu.groups()), dsu.components)


class TestHeaps(unittest.TestCase):
    def test_binary_heap_vs_sorted(self):
        rng = random.Random(5)
        for max_heap in (False, True):
            heap, model = BinaryHeap(max_heap=max_heap), []
            for _ in range(OPS):
                if model and rng.random() < 0.45:
                    expected = max(model) if max_heap else min(model)
                    model.remove(expected)
                    self.assertEqual(heap.pop(), expected)
                else:
                    x = rng.randint(-500, 500)
                    heap.push(x)
                    model.append(x)
                self.assertTrue(heap.check_invariant())
            drained = [heap.pop() for _ in range(len(heap))]
            self.assertEqual(drained, sorted(model, reverse=max_heap))
        self.assertEqual([BinaryHeap([3, 1, 2]).pop()], [1])  # heapify O(n)

    def test_indexed_heap_vs_dict(self):
        rng = random.Random(6)
        heap, model = IndexedHeap(), {}
        for step in range(OPS):
            action = rng.random()
            if action < 0.4 or not model:
                key = rng.randrange(300)
                if key not in model:
                    model[key] = rng.randint(0, 1000)
                    heap.push(key, model[key])
            elif action < 0.6:
                key = rng.choice(list(model))
                model[key] -= rng.randint(0, 50)
                heap.decrease_key(key, model[key])
            elif action < 0.8:
                key = rng.choice(list(model))
                del model[key]
                heap.delete(key)
            else:
                key, prio = heap.pop()
                self.assertEqual(prio, min(model.values()))
                self.assertEqual(model.pop(key), prio)
            self.assertEqual(len(heap), len(model))
            if model:
                self.assertEqual(heap.peek()[1], min(model.values()))


def ordered_set_property(test, make, check=None):
    rng = random.Random(7)
    tree, model = make(), set()
    for step in range(OPS):
        key = rng.randrange(600)
        if rng.random() < 0.55:
            test.assertEqual(tree.insert(key), key not in model)
            model.add(key)
        else:
            test.assertEqual(tree.erase(key), key in model)
            model.discard(key)
        test.assertEqual(key in tree, key in model)
        if step % 500 == 0:
            test.assertEqual(tree.inorder(), sorted(model))
            if check:
                check(tree)
    test.assertEqual(tree.inorder(), sorted(model))
    test.assertEqual(len(tree), len(model))
    if check:
        check(tree)
    return tree, model


class TestOrderedSets(unittest.TestCase):
    def test_treap(self):
        tree, model = ordered_set_property(
            self, lambda: Treap(seed=11), lambda t: t.check_invariants())
        s = sorted(model)
        for i, k in enumerate(s):
            self.assertEqual(tree.kth(i), k)
            self.assertEqual(tree.rank(k), i)
        self.assertLess(tree.height(), 60)

    def test_avl(self):
        tree, _ = ordered_set_property(
            self, AVLTree, lambda t: t.check_invariants())
        import math
        self.assertLessEqual(tree.height, 1.45 * math.log2(len(tree) + 2) + 1)

    def test_red_black(self):
        tree, _ = ordered_set_property(
            self, RedBlackTree, lambda t: t.check_invariants())
        import math
        self.assertLessEqual(tree.height(), 2 * math.log2(len(tree) + 1) + 1)

    def test_btree(self):
        for t in (2, 3, 5):
            ordered_set_property(self, lambda t=t: BTree(t=t),
                                 lambda tr: tr.check_invariants())

    def test_skip_list(self):
        rng = random.Random(8)
        sl, model = SkipList(seed=3), set()
        for _ in range(OPS):
            key = rng.randrange(600)
            if rng.random() < 0.55:
                self.assertEqual(sl.insert(key), key not in model)
                model.add(key)
            else:
                self.assertEqual(sl.erase(key), key in model)
                model.discard(key)
        self.assertEqual(sl.to_list(), sorted(model))

    def test_sorted_insert_delete_all(self):
        # Adversarial order for unbalanced BSTs; balanced ones must cope.
        for make in (AVLTree, RedBlackTree, lambda: BTree(t=3),
                     lambda: Treap(seed=1), lambda: SkipList(seed=1)):
            tree = make()
            for k in range(1000):
                tree.insert(k)
            for k in range(0, 1000, 2):
                self.assertTrue(tree.erase(k))
            inorder = tree.inorder() if hasattr(tree, "inorder") else tree.to_list()
            self.assertEqual(inorder, list(range(1, 1000, 2)))


class TestTrie(unittest.TestCase):
    def test_random_vs_set(self):
        rng = random.Random(9)
        alphabet = "abcde"
        words = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8)))
                 for _ in range(800)]
        trie, model = Trie(), set()
        for w in words:
            self.assertEqual(trie.insert(w), w not in model)
            model.add(w)
        for w in words + ["zzz", "a", ""]:
            self.assertEqual(w in trie, w in model)
        for prefix in ("a", "ab", "c", "e", "zz"):
            self.assertEqual(trie.words_with_prefix(prefix),
                             sorted(w for w in model if w.startswith(prefix)))
        for w in words[::3]:
            self.assertEqual(trie.erase(w), w in model)
            model.discard(w)
        self.assertEqual(trie.words_with_prefix(""), sorted(model))
        self.assertEqual(len(trie), len(model))


class TestHashTables(unittest.TestCase):
    def _property(self, table):
        rng = random.Random(10)
        model = {}
        for _ in range(OPS * 2):
            key = rng.choice([rng.randrange(400), f"k{rng.randrange(400)}"])
            action = rng.random()
            if action < 0.5:
                model[key] = rng.randint(0, 10 ** 6)
                table.put(key, model[key])
            elif action < 0.75:
                self.assertEqual(table.delete(key), key in model)
                model.pop(key, None)
            else:
                self.assertEqual(table.get(key), model.get(key))
                self.assertEqual(key in table, key in model)
            self.assertEqual(len(table), len(model))
        self.assertEqual(dict(table.items()), model)
        self.assertLess(table.load_factor, 0.8)

    def test_chaining(self):
        self._property(ChainingHashTable())

    def test_open_addressing(self):
        self._property(OpenAddressingHashTable())

    def test_resize_grows_and_shrinks(self):
        for cls in (ChainingHashTable, OpenAddressingHashTable):
            table = cls()
            start = table.capacity
            for i in range(5000):
                table.put(i, i * i)
            self.assertGreater(table.capacity, start)
            for i in range(4990):
                table.delete(i)
            self.assertLess(table.capacity, 5000)
            self.assertEqual([table.get(i) for i in range(4990, 5000)],
                             [i * i for i in range(4990, 5000)])


class TestDequeRing(unittest.TestCase):
    def test_random_vs_collections_deque(self):
        rng = random.Random(12)
        ring, model = RingDeque(), deque()
        for _ in range(OPS * 2):
            action = rng.random()
            if action < 0.35:
                x = rng.randint(0, 999)
                ring.append(x)
                model.append(x)
            elif action < 0.7:
                x = rng.randint(0, 999)
                ring.appendleft(x)
                model.appendleft(x)
            elif model and action < 0.85:
                self.assertEqual(ring.pop(), model.pop())
            elif model:
                self.assertEqual(ring.popleft(), model.popleft())
            self.assertEqual(ring.to_list(), list(model))
            if model:
                i = rng.randrange(len(model))
                self.assertEqual(ring[i], model[i])
                self.assertEqual(ring[-1], model[-1])

    def test_fixed_ring_overwrites_oldest(self):
        ring = FixedRingBuffer(4)
        overwritten = [ring.push(i) for i in range(10)]
        self.assertEqual(overwritten, [None] * 4 + [0, 1, 2, 3, 4, 5])
        self.assertEqual(ring.to_list(), [6, 7, 8, 9])


class TestLRU(unittest.TestCase):
    def test_random_vs_naive_model(self):
        rng = random.Random(13)
        cap = 17
        cache, order, model = LRUCache(cap), [], {}
        for _ in range(OPS):
            key = rng.randrange(60)
            if rng.random() < 0.5:
                expected = model.get(key)
                self.assertEqual(cache.get(key), expected)
                if key in model:
                    order.remove(key)
                    order.append(key)
            else:
                model[key] = rng.randint(0, 999)
                cache.put(key, model[key])
                if key in order:
                    order.remove(key)
                order.append(key)
                while len(order) > cap:
                    del model[order.pop(0)]
            self.assertEqual(cache.keys_lru_to_mru(), order)
            self.assertEqual(len(cache), len(model))

    def test_eviction_return(self):
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual(cache.put("c", 3), ("b", 2))


class TestBloomFilter(unittest.TestCase):
    def test_no_false_negatives_and_low_fp(self):
        bf = BloomFilter(capacity=2000, error_rate=0.01)
        items = [f"item-{i}" for i in range(2000)]
        for x in items:
            bf.add(x)
        self.assertTrue(all(x in bf for x in items))  # never a false negative
        false_pos = sum(f"other-{i}" in bf for i in range(5000))
        self.assertLess(false_pos / 5000, 0.03)  # near the 1% target
        self.assertAlmostEqual(bf.estimated_count(), 2000, delta=250)


class TestIntervalTree(unittest.TestCase):
    def test_random_vs_naive_scan(self):
        rng = random.Random(14)
        tree, model = IntervalTree(seed=5), []
        for _ in range(600):
            a = rng.randint(0, 200)
            b = a + rng.randint(0, 40)
            tree.insert(a, b, len(model))
            model.append((a, b, len(model) - 1 + 1 - 1))
            model[-1] = (a, b, len(model) - 1)
        for _ in range(1000):
            a = rng.randint(0, 220)
            b = a + rng.randint(0, 50)
            expected = sorted(iv for iv in model if iv[0] <= b and a <= iv[1])
            self.assertEqual(tree.overlaps(a, b), expected)
        for iv in model[::7]:
            self.assertTrue(tree.erase(*iv))
            model.remove(iv)
        self.assertEqual(sorted(tree.all_intervals()), sorted(model))
        self.assertEqual(len(tree), len(model))


if __name__ == "__main__":
    unittest.main(verbosity=2)
