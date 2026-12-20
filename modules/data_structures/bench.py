"""Benchmarks: 200k operations per structure vs naive list baselines.

Naive baselines are O(n) per op, so running all 200k ops through them
would take minutes-to-hours; they run a smaller op count (recorded in
results.json as ``naive_ops``) on the same data/queries and comparison
is by per-operation time.  Structure timings always use OPS=200_000
operations (build/setup excluded, stated per entry).  Results are
written to results.json next to this file and printed as a table.

Usage: python3 bench.py [--ops 200000]
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
from deque_ring import RingDeque
from skip_list import SkipList
from lru_cache import LRUCache
from bloom_filter import BloomFilter
from interval_tree import IntervalTree

HERE = os.path.dirname(os.path.abspath(__file__))


def timed(fn):
    start = time.perf_counter()
    checksum = fn()
    return time.perf_counter() - start, checksum


def entry(name, ops, seconds, naive_ops, naive_seconds, note=""):
    print(f"done {name}: {seconds:.2f}s vs naive {naive_seconds:.2f}s", flush=True)
    return {
        "name": name, "ops": ops, "seconds": round(seconds, 4),
        "per_op_us": round(seconds / ops * 1e6, 3),
        "naive_ops": naive_ops, "naive_seconds": round(naive_seconds, 4),
        "naive_per_op_us": round(naive_seconds / naive_ops * 1e6, 3),
        "speedup_per_op": round((naive_seconds / naive_ops) / (seconds / ops), 2),
        "note": note,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", type=int, default=200_000)
    args = parser.parse_args()
    OPS = args.ops
    rng = random.Random(42)
    results = []

    # --- segment tree vs list (n=4096, mixed range add / range sum) ---
    n = 4096
    data = [rng.randint(0, 100) for _ in range(n)]
    queries = []
    for _ in range(OPS):
        a, b = sorted((rng.randrange(n), rng.randrange(n)))
        queries.append((a, b, rng.randint(-5, 5)))
    tree = LazySegmentTree(data)

    def seg_run():
        total = 0
        for i, (l, r, d) in enumerate(queries):
            if i & 1:
                total += tree.range_sum(l, r)
            else:
                tree.range_add(l, r, d)
        return total

    sec, _ = timed(seg_run)
    model, naive_q = list(data), queries[:2000]

    def seg_naive():
        total = 0
        for i, (l, r, d) in enumerate(naive_q):
            if i & 1:
                total += sum(model[l:r + 1])
            else:
                for j in range(l, r + 1):
                    model[j] += d
        return total

    nsec, _ = timed(seg_naive)
    results.append(entry("segment_tree range_add/sum n=4096", OPS, sec,
                         len(naive_q), nsec))

    # --- fenwick vs list prefix sums ---
    bit = FenwickTree(data)

    def bit_run():
        total = 0
        for i, (l, r, d) in enumerate(queries):
            if i & 1:
                total += bit.range_sum(l, r)
            else:
                bit.add(l, d)
        return total

    sec, _ = timed(bit_run)
    model = list(data)

    def bit_naive():
        total = 0
        for i, (l, r, d) in enumerate(naive_q):
            if i & 1:
                total += sum(model[l:r + 1])
            else:
                model[l] += d
        return total

    nsec, _ = timed(bit_naive)
    results.append(entry("fenwick add/range_sum n=4096", OPS, sec,
                         len(naive_q), nsec))

    # --- sparse table RMQ vs min(slice) ---
    st = SparseTable(data, "min")
    sec, _ = timed(lambda: sum(st.query(l, r) for l, r, _ in queries))
    nsec, _ = timed(lambda: sum(min(data[l:r + 1]) for l, r, _ in queries[:20000]))
    results.append(entry("sparse_table rmq_min n=4096", OPS, sec, 20000, nsec))

    # --- DSU vs naive component relabelling ---
    pairs = [(rng.randrange(5000), rng.randrange(5000)) for _ in range(OPS)]
    dsu = DSU(5000)
    sec, _ = timed(lambda: sum(dsu.union(a, b) for a, b in pairs))
    labels = list(range(5000))

    def dsu_naive():
        merged = 0
        for a, b in pairs[:500]:
            la, lb = labels[a], labels[b]
            if la != lb:
                merged += 1
                for i in range(len(labels)):
                    if labels[i] == lb:
                        labels[i] = la
        return merged

    nsec, _ = timed(dsu_naive)
    results.append(entry("dsu union n=5000", OPS, sec, 500, nsec))

    # --- binary heap push/pop vs insort list ---
    values = [rng.randint(0, 10 ** 9) for _ in range(OPS)]
    heap = BinaryHeap()

    def heap_run():
        for v in values:
            heap.push(v)
        return sum(heap.pop() for _ in range(len(values)))

    sec, _ = timed(heap_run)
    sorted_list = []

    def heap_naive():
        for v in values[:20000]:
            bisect.insort(sorted_list, v)
        return sum(sorted_list.pop(0) for _ in range(len(sorted_list)))

    nsec, _ = timed(heap_naive)
    results.append(entry("binary_heap push+pop (2 ops/value)", 2 * OPS, sec,
                         40000, nsec))

    # --- indexed heap decrease-key vs linear scan for min ---
    ih = IndexedHeap()
    for i in range(50000):
        ih.push(i, rng.randint(0, 10 ** 6))
    decreases = [(rng.randrange(50000), rng.randint(0, 100)) for _ in range(OPS)]

    def ih_run():
        for key, prio in decreases:
            if prio < ih.priority_of(key):
                ih.decrease_key(key, prio)
        return ih.peek()[1]

    sec, _ = timed(ih_run)
    prio_list = [rng.randint(0, 10 ** 6) for _ in range(50000)]
    nsec, _ = timed(lambda: sum(min(prio_list) for _ in range(200)))
    results.append(entry("indexed_heap decrease_key n=50000", OPS, sec, 200,
                         nsec, "naive = min() scan per Dijkstra extraction"))

    # --- ordered sets: insert+lookup+erase mix vs insort list ---
    keys = [rng.randrange(300000) for _ in range(OPS)]
    for name, make in (("treap", lambda: Treap(seed=1)), ("avl", AVLTree),
                       ("red_black", RedBlackTree),
                       ("btree_t8", lambda: BTree(t=8)),
                       ("skip_list", lambda: SkipList(seed=1))):
        tree = make()

        def ordered_run(tree=tree):
            hits = 0
            for i, k in enumerate(keys):
                if i % 3 == 2:
                    hits += k in tree
                else:
                    tree.insert(k)
            return hits

        sec, _ = timed(ordered_run)
        lst = []

        def ordered_naive():
            hits = 0
            for i, k in enumerate(keys[:20000]):
                if i % 3 == 2:
                    j = bisect.bisect_left(lst, k)
                    hits += j < len(lst) and lst[j] == k
                else:
                    j = bisect.bisect_left(lst, k)
                    if j == len(lst) or lst[j] != k:
                        lst.insert(j, k)
            return hits

        nsec, _ = timed(ordered_naive)
        results.append(entry(f"{name} insert/lookup", OPS, sec, 20000, nsec))

    # --- trie prefix search vs list scan ---
    words = ["".join(rng.choice("abcdefghij") for _ in range(rng.randint(3, 10)))
             for _ in range(20000)]
    trie = Trie(words)
    prefixes = [w[:3] for w in rng.choices(words, k=OPS)]
    sec, _ = timed(lambda: sum(trie.count_prefix(p) for p in prefixes))
    nsec, _ = timed(lambda: sum(
        sum(1 for w in words if w.startswith(p)) for p in prefixes[:50]))
    results.append(entry("trie count_prefix (20k words)", OPS, sec, 50, nsec))

    # --- hash tables vs list of pairs ---
    hkeys = [rng.randrange(100000) for _ in range(OPS)]
    for name, table in (("hash_chaining", ChainingHashTable()),
                        ("hash_open_addressing", OpenAddressingHashTable())):
        def hash_run(table=table):
            for i, k in enumerate(hkeys):
                if i & 1:
                    table.get(k)
                else:
                    table.put(k, i)
            return len(table)

        sec, _ = timed(hash_run)
        pairs_list = []

        def hash_naive():
            for i, k in enumerate(hkeys[:2000]):
                found = None
                for j, (kk, _) in enumerate(pairs_list):
                    if kk == k:
                        found = j
                        break
                if i & 1:
                    pass
                elif found is None:
                    pairs_list.append((k, i))
                else:
                    pairs_list[found] = (k, i)
            return len(pairs_list)

        nsec, _ = timed(hash_naive)
        results.append(entry(f"{name} put/get", OPS, sec, 2000, nsec))

    # --- ring deque vs list pop(0)/insert(0) ---
    ring = RingDeque()

    def deque_run():
        total = 0
        for i in range(OPS):
            ring.append(i)
            ring.appendleft(i)
            total += ring.pop() + ring.popleft()
        return total

    sec, _ = timed(deque_run)
    lst = list(range(50000))

    def deque_naive():
        total = 0
        for i in range(20000):
            lst.append(i)
            lst.insert(0, i)
            total += lst.pop() + lst.pop(0)
        return total

    nsec, _ = timed(deque_naive)
    results.append(entry("ring_deque both-ends (4 ops/iter, ~empty)", 4 * OPS,
                         sec, 80000, nsec,
                         "naive list held at 50k elements; ring stays small"))

    # --- LRU vs naive list-ordered dict ---
    cache = LRUCache(1000)
    accesses = [rng.randrange(5000) for _ in range(OPS)]

    def lru_run():
        hits = 0
        for i, k in enumerate(accesses):
            if cache.get(k) is None:
                cache.put(k, i)
            else:
                hits += 1
        return hits

    sec, _ = timed(lru_run)
    order, store = [], {}

    def lru_naive():
        hits = 0
        for i, k in enumerate(accesses[:20000]):
            if k in store:
                hits += 1
                order.remove(k)
                order.append(k)
            else:
                store[k] = i
                order.append(k)
                if len(order) > 1000:
                    del store[order.pop(0)]
        return hits

    nsec, _ = timed(lru_naive)
    results.append(entry("lru_cache get/put cap=1000", OPS, sec, 20000, nsec))

    # --- bloom filter vs set (set is exact; bloom trades accuracy/space) ---
    bloom = BloomFilter(capacity=OPS, error_rate=0.01)
    items = [f"user-{i}" for i in range(OPS)]

    def bloom_run():
        for x in items:
            bloom.add(x)
        return sum(x in bloom for x in items)

    sec, hits = timed(bloom_run)
    exact = set()

    def set_run():
        for x in items:
            exact.add(x)
        return sum(x in exact for x in items)

    nsec, _ = timed(set_run)
    results.append(entry("bloom add+contains (2 ops/item)", 2 * OPS, sec,
                         2 * OPS, nsec,
                         f"exact set baseline; bloom {bloom.bit_count} bits, "
                         f"k={bloom.hash_count}, hits={hits}"))

    # --- interval tree overlap vs linear scan ---
    intervals = []
    itree = IntervalTree(seed=1)
    for i in range(50000):
        a = rng.randint(0, 1000000)
        b = a + rng.randint(0, 100)
        intervals.append((a, b, i))
        itree.insert(a, b, i)
    probes = [(rng.randint(0, 1000000),) for _ in range(OPS)]
    probes = [(a, a + 50) for (a,) in probes]
    sec, _ = timed(lambda: sum(len(itree.overlaps(a, b)) for a, b in probes))
    nsec, _ = timed(lambda: sum(
        sum(1 for s, e, _ in intervals if s <= b and a <= e)
        for a, b in probes[:50]))
    results.append(entry("interval_tree overlap (50k intervals)", OPS, sec,
                         50, nsec))

    payload = {"ops_per_structure": OPS, "python": sys.version.split()[0],
               "results": results}
    out = os.path.join(HERE, "results.json")
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"{'benchmark':52s} {'ops':>8s} {'sec':>8s} {'us/op':>9s} "
          f"{'naive us/op':>12s} {'speedup':>8s}")
    for r in results:
        print(f"{r['name']:52s} {r['ops']:8d} {r['seconds']:8.3f} "
              f"{r['per_op_us']:9.2f} {r['naive_per_op_us']:12.2f} "
              f"{r['speedup_per_op']:7.1f}x")
    print(f"\nwrote {out}")
    return payload


if __name__ == "__main__":
    main()
