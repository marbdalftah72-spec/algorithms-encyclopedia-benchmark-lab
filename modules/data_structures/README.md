# Data Structures Encyclopedia (Module 5/8 — Algorithms)

Python standard library only, every structure implemented from scratch.
Each module's docstring carries its complexity proof notes; this file
summarises the table and the key proof idea per structure.

## Run

```bash
cd ~/workspace/mega5/02_algorithms/modules/data_structures
python3 -m unittest discover -s tests -v   # property tests vs naive models
python3 bench.py                            # 200k ops/structure -> results.json
python3 visualizer.py                       # visualizer.html + 3 SVGs
```

## Complexity table

| Structure | Operations | Time | Space | Proof idea |
|---|---|---|---|---|
| Lazy segment tree | range add, range sum/min/max | build O(n), op O(log n) | O(n) | ≤4 partial nodes per level; lazy tag applied in O(1) |
| Fenwick tree | point add, prefix/range sum, find_kth | O(log n), build O(n) | O(n) | lowbit strips one set bit per step |
| Sparse table | RMQ min/max/gcd | build O(n log n), query O(1) | O(n log n) | two overlapping 2^k blocks; needs idempotent op |
| DSU | union, find | amortised O(α(n)) | O(n) | union by rank ⇒ height O(log n); + compression ⇒ α (Tarjan) |
| Binary heap | push/pop/peek, heapify | O(log n)/O(1), heapify O(n) | O(n) | one root path; Σ (n/2^{h+1})·h = O(n) |
| Indexed heap | + decrease/increase-key, delete | O(log n) | O(n) | position map updated per swap |
| Treap | insert/erase/kth/rank | expected O(log n) | O(n) | random priorities ≡ random-permutation BST |
| AVL tree | insert/erase/search | O(log n) worst | O(n) | N(h)=N(h−1)+N(h−2)+1 ⇒ h ≤ 1.44 log₂(n+2) |
| Red-black tree | insert/erase/search | O(log n) worst | O(n) | black-height ≥ h/2, nodes ≥ 2^bh − 1 ⇒ h ≤ 2 log₂(n+1) |
| B-tree (degree t) | insert/erase/search | O(t·log_t n) | O(n) | height ≤ log_t((n+1)/2); split/merge/borrow per level |
| Trie | insert/lookup/prefix | O(L) per word | O(total chars) | one node per character |
| Hash table (chaining) | put/get/delete | expected O(1+α) | O(n) | uniform hashing, expected chain α |
| Hash table (open addressing) | put/get/delete | expected O(1) at α≤0.7 | O(n) | probe cost ~½(1+1/(1−α)²); tombstones; doubling ⇒ amortised O(1) |
| Ring deque / fixed ring | both-ends push/pop, index | amortised O(1) | O(n)/O(cap) | modular head/tail; geometric growth potential argument |
| Skip list | insert/erase/search | expected O(log n) | expected O(n) | geometric towers p=½, ~2 steps/level |
| LRU cache | get/put with eviction | expected O(1) | O(capacity) | hash map + doubly linked recency list |
| Bloom filter | add/contains | O(k), no false negatives | O(m) bits | p≈(1−e^{−kn/m})^k, optimal k=(m/n)ln 2 |
| Interval tree | insert/erase/overlap | expected O(log n + m) | O(n) | treap by start + subtree max-end pruning |

## Files

- `segment_tree.py`, `fenwick.py`, `sparse_table.py`, `dsu.py`
- `heap.py` (binary + indexed), `treap.py`, `avl.py`, `red_black.py`, `btree.py`
- `trie.py`, `hash_table.py` (chaining + open addressing, both resizing)
- `deque_ring.py`, `skip_list.py`, `lru_cache.py`, `bloom_filter.py`, `interval_tree.py`
- `tests/test_data_structures.py` — seeded random-op property tests against
  naive list/dict/set/BFS models, plus invariant checkers (AVL balance,
  red-black black-height, B-tree occupancy/leaf depth, treap heap+size).
- `bench.py` — 200,000 ops per structure vs naive list baselines
  (naive runs fewer ops, recorded in `results.json`; compared per-op).
- `visualizer.py` — renders the live segment tree (sums + lazy tags),
  treap (key/priority/subtree size) and B-tree (levels) to
  `visualizer.html`, `segment_tree.svg`, `treap.svg`, `btree.svg`.

## Notes / honest limits

- Pure Python: constants are large; a C-backed `sorted list`/`set`
  baseline sometimes wins per-op at small n (see `results.json`) — the
  structures win asymptotically, which the naive per-op column shows.
- Bloom filter false positives are inherent (~1% at design load);
  false negatives are impossible and are property-tested.
- Treap/skip-list bounds are expected, not worst-case; AVL/red-black/
  B-tree bounds are worst-case.
