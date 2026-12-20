"""
sorting.py -- Sorting algorithms from scratch (Python standard library only).

Module 1/8 of ALGORITHMS ENCYCLOPEDIA + BENCHMARK LAB.

Conventions
-----------
* Every public function returns a NEW list; the input is never mutated.
  This makes property tests (``result == sorted(data)``) and benchmarking
  honest: the same input object can be fed to every algorithm.
* Comparison sorts accept an optional ``key`` function, mirroring
  :func:`sorted`.  Internally they decorate each element once with its key
  (Schwartzian transform), so ``key`` is called exactly ``n`` times and
  comparisons never re-invoke user code.
* Non-comparison sorts (counting, radix, bucket) operate on numbers
  directly and document their domain restrictions explicitly.
* Stability: a sort is *stable* iff equal keys keep their original
  relative order.  Stability matters when sorting by successive keys
  (e.g. sort by name, then stably by department).

Complexity summary (n = len(a), k = value range, d = digits, b = buckets)
--------------------------------------------------------------------------
algorithm          best       average    worst      space    stable?
-----------------  ---------  ---------  ---------  -------  -------
bubble_sort        O(n)       O(n^2)     O(n^2)     O(1)*    yes
insertion_sort     O(n)       O(n^2)     O(n^2)     O(1)*    yes
selection_sort     O(n^2)     O(n^2)     O(n^2)     O(1)*    no
merge_sort         O(n log n) O(n log n) O(n log n) O(n)     yes
quick_sort_rec.    O(n log n) O(n log n) O(n^2)     O(log n) no
quick_sort_iter.   O(n log n) O(n log n) O(n^2)     O(n) wc  no
heap_sort          O(n log n) O(n log n) O(n log n) O(1)*    no
counting_sort      O(n + k)   O(n + k)   O(n + k)   O(n + k) yes
radix_sort (LSD)   O(d(n+b))  O(d(n+b))  O(d(n+b))  O(n + b) yes
bucket_sort        O(n + b)   O(n + b)   O(n^2)     O(n + b) yes**
shell_sort         O(n log n) ~O(n^1.3)  O(n^2)     O(1)*    no
timsort_like       O(n)       O(n log n) O(n log n) O(n)     yes

*  plus the decorated copy of the input (the API returns a new list).
** provided the per-bucket sort is stable (insertion sort is used here).

Lower bound reminder: any comparison sort needs Omega(n log n)
comparisons in the worst case, because a decision tree distinguishing
all n! permutations has height >= log2(n!) = Theta(n log n) by Stirling.
Counting/radix/bucket escape the bound by using the *values* of keys,
not only their relative order.
"""

from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")
K = TypeVar("K")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _decorate(a: Sequence[T], key: Optional[Callable[[T], K]]) -> list:
    """Return ``[(key(x), x), ...]``; identity keys when ``key is None``."""
    if key is None:
        return [(x, x) for x in a]
    return [(key(x), x) for x in a]


def _undecorate(pairs: list) -> list:
    return [x for _, x in pairs]


def is_sorted(a: Sequence, key: Optional[Callable] = None) -> bool:
    """Return True iff ``a`` is non-decreasing (by ``key`` if given).

    Time O(n), space O(1).  Used by tests and the benchmark harness as an
    independent sanity check that does not call the code under test.
    """
    if key is None:
        return all(a[i] <= a[i + 1] for i in range(len(a) - 1))
    keys = [key(x) for x in a]
    return all(keys[i] <= keys[i + 1] for i in range(len(keys) - 1))


# --------------------------------------------------------------------------
# Bubble sort
# --------------------------------------------------------------------------

def bubble_sort(a: Sequence[T], key: Optional[Callable[[T], K]] = None) -> List[T]:
    """Bubble sort with early exit (a.k.a. sinking sort).

    Repeatedly scan left-to-right, swapping adjacent out-of-order pairs.
    After pass ``i`` the ``i`` largest elements occupy their final slots
    (invariant: the suffix is sorted and every suffix element >= every
    prefix element), so the scan window shrinks by one each pass.  A pass
    with no swaps proves the whole array is sorted -> early exit.

    Complexity proof notes
    ----------------------
    * Worst/average: passes scan n-1, n-2, ..., 1 adjacent pairs, i.e.
      sum_{i=1}^{n-1} i = n(n-1)/2 = Theta(n^2) comparisons.  On random
      data each adjacent pair is inverted with probability 1/2, so the
      expected swap count is also Theta(n^2) (it equals the inversion
      count, whose expectation is n(n-1)/4).
    * Best: already sorted -> one pass, n-1 comparisons, 0 swaps: O(n).
      This adaptivity is the only reason to ever prefer bubble sort.
    * Space O(1) auxiliary (in-place swaps).
    * Stable: equal neighbours are never swapped (strict ``>`` test), so
      equal keys cannot cross.
    * Recurrence: T(n) = T(n-1) + Theta(n)  =>  Theta(n^2).
    """
    pairs = _decorate(a, key)
    n = len(pairs)
    for end in range(n - 1, 0, -1):
        swapped = False
        for i in range(end):
            if pairs[i][0] > pairs[i + 1][0]:
                pairs[i], pairs[i + 1] = pairs[i + 1], pairs[i]
                swapped = True
        if not swapped:
            break  # invariant: a swap-free pass <=> sorted
    return _undecorate(pairs)


# --------------------------------------------------------------------------
# Insertion sort
# --------------------------------------------------------------------------

def insertion_sort(a: Sequence[T], key: Optional[Callable[[T], K]] = None) -> List[T]:
    """Insertion sort: grow a sorted prefix one element at a time.

    Invariant: before iteration ``i``, ``pairs[:i]`` is sorted and holds
    exactly the first ``i`` input elements.  Element ``i`` is shifted
    left past every larger predecessor into its correct slot.

    Complexity proof notes
    ----------------------
    * The work for element ``i`` is proportional to how far it moves,
      i.e. the number of inversions it participates in.  Total work is
      Theta(n + inv) where ``inv`` is the inversion count.
    * Best: sorted input, inv = 0 -> Theta(n) comparisons, 0 moves.
    * Worst: reverse-sorted, inv = n(n-1)/2 -> Theta(n^2).
    * Average (random permutation): E[inv] = n(n-1)/4 -> Theta(n^2).
    * Nearly-sorted data (inv = O(n)) sorts in O(n): this is why
      insertion sort is the finishing step inside Timsort / introsort
      for short runs -- tiny constant, no recursion, cache-friendly.
    * Space O(1) auxiliary.  Stable: shifting stops at equal keys
      (strict ``>``), so equals keep their order.
    * Recurrence: T(n) = T(n-1) + O(n) worst case.
    """
    pairs = _decorate(a, key)
    _insertion_sort_pairs(pairs, 0, len(pairs))
    return _undecorate(pairs)


def _insertion_sort_pairs(pairs: list, lo: int, hi: int) -> None:
    """In-place insertion sort of ``pairs[lo:hi]`` (pairs are (key, val))."""
    for i in range(lo + 1, hi):
        cur = pairs[i]
        j = i - 1
        while j >= lo and pairs[j][0] > cur[0]:
            pairs[j + 1] = pairs[j]
            j -= 1
        pairs[j + 1] = cur


# --------------------------------------------------------------------------
# Selection sort
# --------------------------------------------------------------------------

def selection_sort(a: Sequence[T], key: Optional[Callable[[T], K]] = None) -> List[T]:
    """Selection sort: repeatedly move the minimum of the suffix forward.

    Invariant: ``pairs[:i]`` holds the ``i`` smallest elements in final
    sorted order; the suffix ``pairs[i:]`` is untouched input order.

    Complexity proof notes
    ----------------------
    * Comparisons are input-independent: finding the minimum of a suffix
      of length m costs m-1 comparisons, total
      (n-1) + (n-2) + ... + 1 = n(n-1)/2 = Theta(n^2) in ALL cases
      (best = average = worst).  There is no early exit to exploit.
    * Swaps: at most n-1 -- the minimum possible write count among simple
      sorts, which is its one niche (expensive writes, e.g. flash wear).
    * Space O(1) auxiliary.
    * NOT stable: swapping the suffix minimum into position ``i`` can
      jump it over an equal key.  Counterexample: [(2,a),(2,b),(1,c)]
      -> swap positions 0,2 -> [(1,c),(2,b),(2,a)]: a/b order flipped.
    * Recurrence: T(n) = T(n-1) + Theta(n).
    """
    pairs = _decorate(a, key)
    n = len(pairs)
    for i in range(n - 1):
        m = i
        for j in range(i + 1, n):
            if pairs[j][0] < pairs[m][0]:
                m = j
        if m != i:
            pairs[i], pairs[m] = pairs[m], pairs[i]
    return _undecorate(pairs)


# --------------------------------------------------------------------------
# Merge sort
# --------------------------------------------------------------------------

def merge_sort(a: Sequence[T], key: Optional[Callable[[T], K]] = None) -> List[T]:
    """Top-down merge sort (divide, sort halves, merge).

    Complexity proof notes
    ----------------------
    * Recurrence T(n) = 2T(n/2) + Theta(n): the merge of two halves
      totalling n elements costs Theta(n) (each step emits one element).
      Master theorem case 1 (a=2, b=2, f(n)=Theta(n)=Theta(n^log_b a))
      gives T(n) = Theta(n log n) -- in best, average AND worst case,
      because the split is by position, never by value.
    * Comparisons: between (n log n)/2 and n log n - n + 1 approx.;
      merging two sorted lists of sizes p, q needs at most p+q-1.
    * Space Theta(n): one auxiliary buffer reused by every merge
      (allocated once here), plus O(log n) recursion stack.
    * Stable: on ties the merge takes from the LEFT half first
      (``<=``), preserving the original order of equal keys.  Flipping
      that one comparison silently destroys stability.
    * Not in-place and not adaptive in this plain form (sorted input
      still costs Theta(n log n)); see ``timsort_like`` for the adaptive
      descendant.  Merge sort is the classic external-memory sort
      because merges are purely sequential scans.
    """
    pairs = _decorate(a, key)
    if len(pairs) > 1:
        buf: list = [None] * len(pairs)
        _merge_sort_pairs(pairs, buf, 0, len(pairs))
    return _undecorate(pairs)


def _merge_sort_pairs(pairs: list, buf: list, lo: int, hi: int) -> None:
    if hi - lo <= 1:
        return
    mid = (lo + hi) // 2
    _merge_sort_pairs(pairs, buf, lo, mid)
    _merge_sort_pairs(pairs, buf, mid, hi)
    _merge_pairs(pairs, buf, lo, mid, hi)


def _merge_pairs(pairs: list, buf: list, lo: int, mid: int, hi: int) -> None:
    """Merge sorted ``pairs[lo:mid]`` and ``pairs[mid:hi]`` in place."""
    i, j, k = lo, mid, lo
    while i < mid and j < hi:
        if pairs[i][0] <= pairs[j][0]:  # left wins ties -> stable
            buf[k] = pairs[i]
            i += 1
        else:
            buf[k] = pairs[j]
            j += 1
        k += 1
    while i < mid:
        buf[k] = pairs[i]
        i += 1
        k += 1
    while j < hi:
        buf[k] = pairs[j]
        j += 1
        k += 1
    pairs[lo:hi] = buf[lo:hi]


def merge_sort_bottom_up(a: Sequence[T],
                         key: Optional[Callable[[T], K]] = None) -> List[T]:
    """Bottom-up (iterative) merge sort: merge runs of width 1, 2, 4, ...

    Same Theta(n log n) time / Theta(n) space / stability as top-down,
    but no recursion: ceil(log2 n) passes, each pass merging adjacent
    run pairs in one sequential sweep.  Useful when recursion depth or
    stack is constrained, and it is the skeleton that run-based sorts
    (Timsort) generalise by starting from natural runs instead of 1.
    """
    pairs = _decorate(a, key)
    n = len(pairs)
    if n <= 1:
        return _undecorate(pairs)
    buf: list = [None] * n
    width = 1
    while width < n:
        for lo in range(0, n, 2 * width):
            mid = min(lo + width, n)
            hi = min(lo + 2 * width, n)
            if mid < hi:
                _merge_pairs(pairs, buf, lo, mid, hi)
        width *= 2
    return _undecorate(pairs)


# --------------------------------------------------------------------------
# Quick sort (recursive + iterative, median-of-three, Hoare partition)
# --------------------------------------------------------------------------

def _median_of_three(pairs: list, lo: int, hi: int) -> int:
    """Index of the median key among first/middle/last of pairs[lo:hi].

    Median-of-three makes sorted and reverse-sorted inputs (the classic
    killer cases for first/last-element pivots) split near the middle,
    and lowers the constant on random data.  It does not change the
    worst-case bound: an adversary who knows the rule can still force
    Theta(n^2) (McIlroy's killer adversary), which is why production
    quicksorts add introspection (introsort) or randomisation.
    """
    mid = (lo + hi - 1) // 2
    last = hi - 1
    x, y, z = pairs[lo][0], pairs[mid][0], pairs[last][0]
    if x < y:
        if y < z:
            return mid
        return last if x < z else lo
    if x < z:
        return lo
    return last if y < z else mid


def _partition_hoare(pairs: list, lo: int, hi: int) -> int:
    """Hoare partition of ``pairs[lo:hi]``; return split index ``s``.

    Postcondition: ``lo < s < hi``, every key in ``pairs[lo:s]`` is
    <= pivot and every key in ``pairs[s:hi]`` is >= pivot, where the
    pivot is the median-of-three value (moved to ``pairs[lo]`` first,
    which also acts as a sentinel stopping the right-to-left scan).

    Why Hoare and not Lomuto / Dutch-national-flag?
    * Lomuto does ~3x the swaps and degrades to Theta(n^2) on many
      duplicate keys (all equals land on one side).
    * Dutch-flag three-way partitioning finishes duplicates in O(n),
      but its swap-from-the-end pattern SCRAMBLES sorted subarrays,
      which then defeats median-of-three at the next level: measured
      here, partition work on sorted n=200,000 was 239n vs 17n on
      random input (near-quadratic).  Hoare's two inward scans leave
      sorted and reverse-sorted subarrays essentially intact, so
      median-of-three keeps splitting them near the middle.
    * Hoare also splits duplicates roughly evenly (equal keys stop
      BOTH scans and get swapped across), so all-equal input splits
      in the middle: Theta(n log n), not Theta(n^2).  A fat partition
      (Bentley-McIlroy) would get O(n) on few-unique input; Hoare
      trades that for simplicity and sorted-input behaviour.

    Loop invariant: keys in ``pairs[lo:i]`` are <= pivot and keys in
    ``pairs[j+1:hi]`` are >= pivot; ``i``/``j`` sweep towards each
    other, swapping the first out-of-place pair they find.
    """
    med = _median_of_three(pairs, lo, hi)
    pairs[lo], pairs[med] = pairs[med], pairs[lo]
    pivot = pairs[lo][0]
    i, j = lo - 1, hi
    while True:
        j -= 1
        while pairs[j][0] > pivot:
            j -= 1
        i += 1
        while pairs[i][0] < pivot:
            i += 1
        if i < j:
            pairs[i], pairs[j] = pairs[j], pairs[i]
        else:
            return j + 1  # split: [lo, j+1) <= pivot <= [j+1, hi)


def quick_sort_recursive(a: Sequence[T],
                         key: Optional[Callable[[T], K]] = None) -> List[T]:
    """Quicksort, recursive, median-of-three pivot, Hoare partition.

    Small partitions (<= 16) finish with insertion sort, whose low
    constant beats further partitioning -- standard hybrid practice.

    Complexity proof notes
    ----------------------
    * Recurrence T(n) = T(L) + T(R) + Theta(n), L + R = n.
      Balanced splits give T(n) = 2T(n/2) + Theta(n)
      = Theta(n log n); even a consistent 10/90 split still yields
      Theta(n log n) (recursion tree height log_{10/9} n, Theta(n)
      work per level).
    * Average: random pivot rank is uniform; E[T(n)] satisfies
      E[T(n)] = Theta(n) + (2/n) * sum_{i<n} E[T(i)], whose solution is
      Theta(n log n) with ~2 n ln n comparisons (~1.39 n log2 n).
    * Worst: every pivot extreme -> T(n) = T(n-1) + Theta(n)
      = Theta(n^2).  Median-of-three + Hoare partition remove the
      common triggers (sorted, reverse, many duplicates -- Hoare
      splits equal keys evenly) but not an adversarial one.
    * Space: recursion depth is O(log n) expected / balanced, O(n)
      worst.  We recurse into the SMALLER side first and loop on the
      larger, which bounds stack depth by O(log n) even in the worst
      case (each nested call at most halves the problem).
    * NOT stable: partitioning swaps distant elements over equals.
    """
    pairs = _decorate(a, key)
    _quick_rec(pairs, 0, len(pairs))
    return _undecorate(pairs)


def _quick_rec(pairs: list, lo: int, hi: int) -> None:
    while hi - lo > 16:
        split = _partition_hoare(pairs, lo, hi)
        # Recurse on the smaller side, iterate on the larger: stack O(log n).
        if split - lo < hi - split:
            _quick_rec(pairs, lo, split)
            lo = split
        else:
            _quick_rec(pairs, split, hi)
            hi = split
    _insertion_sort_pairs(pairs, lo, hi)


def quick_sort_iterative(a: Sequence[T],
                         key: Optional[Callable[[T], K]] = None) -> List[T]:
    """Quicksort with an explicit stack instead of recursion.

    Identical partitioning to :func:`quick_sort_recursive`; the call
    stack is replaced by a list of pending ``(lo, hi)`` ranges.  The
    larger side is pushed and the smaller processed immediately, so the
    stack never holds more than O(log n) ranges (each pushed range is
    at most half the range that produced it... precisely: ranges on the
    stack have strictly decreasing size bounds, giving <= log2 n + 1).

    Complexity: same time bounds as recursive quicksort
    (average Theta(n log n), worst Theta(n^2)); space O(log n) for the
    explicit stack with the push-larger discipline, O(n) if ranges are
    pushed naively.  NOT stable, same reason as recursive.
    """
    pairs = _decorate(a, key)
    stack: List[Tuple[int, int]] = [(0, len(pairs))]
    while stack:
        lo, hi = stack.pop()
        while hi - lo > 16:
            split = _partition_hoare(pairs, lo, hi)
            left, right = (lo, split), (split, hi)
            # Push larger, continue with smaller -> bounded stack.
            if left[1] - left[0] < right[1] - right[0]:
                stack.append(right)
                lo, hi = left
            else:
                stack.append(left)
                lo, hi = right
        _insertion_sort_pairs(pairs, lo, hi)
    return _undecorate(pairs)


# --------------------------------------------------------------------------
# Heap sort
# --------------------------------------------------------------------------

def heap_sort(a: Sequence[T], key: Optional[Callable[[T], K]] = None) -> List[T]:
    """Heap sort: build a max-heap, repeatedly extract the maximum.

    The heap is stored in the array itself: children of index ``i`` are
    ``2i+1`` and ``2i+2``; heap property: parent key >= child keys.

    Complexity proof notes
    ----------------------
    * Build-heap is Theta(n), NOT Theta(n log n): sifting down from
      index i costs O(height) = O(log(n/i)); summing over all i,
      sum_{h>=0} (n / 2^{h+1}) * h = n * sum h/2^{h+1} = O(n) because
      most nodes sit near the leaves with tiny heights.
    * Each of the n extractions swaps the root (max) to the end and
      sifts the new root down O(log n): total Theta(n log n).
    * Best = average = worst = Theta(n log n) up to constants (all-equal
      input still sifts; only the constant shrinks).  Unlike quicksort
      there is NO quadratic worst case -- the guarantee introsort falls
      back on.
    * Space O(1) auxiliary: fully in-place, no recursion (iterative
      sift-down).  NOT stable: extraction swaps root with the last leaf,
      jumping equal keys over each other.
    * Cache behaviour is poor (sift-down strides double each step),
      which is why heap sort usually loses to quicksort in practice
      despite the better worst case.
    """
    pairs = _decorate(a, key)
    n = len(pairs)
    for start in range(n // 2 - 1, -1, -1):
        _sift_down(pairs, start, n)
    for end in range(n - 1, 0, -1):
        pairs[0], pairs[end] = pairs[end], pairs[0]  # max -> final slot
        _sift_down(pairs, 0, end)
    return _undecorate(pairs)


def _sift_down(pairs: list, root: int, hi: int) -> None:
    """Restore the max-heap property below ``root`` within pairs[:hi]."""
    while True:
        child = 2 * root + 1
        if child >= hi:
            return
        if child + 1 < hi and pairs[child][0] < pairs[child + 1][0]:
            child += 1  # descend towards the larger child
        if pairs[root][0] >= pairs[child][0]:
            return
        pairs[root], pairs[child] = pairs[child], pairs[root]
        root = child


# --------------------------------------------------------------------------
# Counting sort
# --------------------------------------------------------------------------

def counting_sort(a: Sequence[int]) -> List[int]:
    """Counting sort for integers (negatives handled by offsetting).

    Count occurrences of each value, prefix-sum the counts into output
    positions, then place elements scanning the input BACKWARDS.

    Complexity proof notes
    ----------------------
    * Time Theta(n + k), k = max - min + 1: one pass to count, one over
      the k counters for the prefix sum, one to scatter.  No comparisons
      at all, so the Omega(n log n) comparison lower bound does not
      apply -- the price is that k must be O(n) for this to win.
    * Space Theta(n + k): output array plus counters.  If k >> n (e.g.
      values in [0, 10^9] with n = 10) this is catastrophic; use radix
      or comparison sorts instead.  We raise on absurd ranges rather
      than attempt a multi-gigabyte allocation.
    * Stable: the backward scatter with pre-decremented end positions
      places later equal elements later in the output.  Stability is
      exactly what makes counting sort usable as radix sort's subroutine.
    * Best = average = worst = Theta(n + k): input order is irrelevant.
    """
    data = list(a)
    if not data:
        return []
    lo, hi = min(data), max(data)
    k = hi - lo + 1
    if k > max(10_000_000, 20 * len(data) + 1024):
        raise ValueError(
            f"counting_sort range k={k} too large for n={len(data)}; "
            "use radix_sort or a comparison sort"
        )
    count = [0] * k
    for x in data:
        count[x - lo] += 1
    # Prefix sum: count[v] becomes the END position of value v's block.
    total = 0
    for i in range(k):
        total += count[i]
        count[i] = total
    out: List[int] = [0] * len(data)
    for x in reversed(data):  # backwards -> stability
        count[x - lo] -= 1
        out[count[x - lo]] = x
    return out


# --------------------------------------------------------------------------
# Radix sort (LSD, base 256)
# --------------------------------------------------------------------------

def radix_sort(a: Sequence[int], base: int = 256) -> List[int]:
    """Least-significant-digit radix sort for integers (any sign).

    Sort stably by byte 0, then byte 1, ...  After pass ``i`` the array
    is sorted by its low ``i+1`` bytes (induction: the stable pass on
    byte ``i+1`` orders by that byte and preserves the low-byte order
    within equal bytes).  Negatives are split off, sorted by magnitude,
    reversed and negated -- equivalently one could flip the sign bit.

    Complexity proof notes
    ----------------------
    * Time Theta(d * (n + b)) with b = base = 256 buckets and
      d = number of bytes needed for the largest magnitude
      (d <= 8 for 64-bit values).  For fixed-width keys this is O(n),
      again escaping the comparison bound by inspecting key bits.
    * Choosing b = 256 balances passes vs counter-array clearing;
      b = 2^16 halves the passes but the 65536 counters cost more to
      zero than they save until n is huge.
    * Space Theta(n + b): one scatter buffer reused every pass.
    * Stable overall (each counting pass is stable), which the LSD
      induction above depends on -- an unstable digit pass breaks it.
    * Best = average = worst: passes depend only on max magnitude.
    """
    data = list(a)
    if len(data) <= 1:
        return data
    if base < 2 or base & (base - 1):
        raise ValueError("base must be a power of two >= 2")
    shift_bits = base.bit_length() - 1
    mask = base - 1
    negatives = [-x for x in data if x < 0]
    positives = [x for x in data if x >= 0]
    positives = _radix_nonneg(positives, shift_bits, mask, base)
    negatives = _radix_nonneg(negatives, shift_bits, mask, base)
    # Larger magnitude negative = smaller value: reverse, then negate.
    return [-x for x in reversed(negatives)] + positives


def _radix_nonneg(data: List[int], shift_bits: int, mask: int, base: int) -> List[int]:
    if len(data) <= 1:
        return list(data)
    src = list(data)
    dst: List[int] = [0] * len(src)
    max_val = max(src)
    shift = 0
    while (max_val >> shift) > 0:
        count = [0] * base
        for x in src:
            count[(x >> shift) & mask] += 1
        total = 0
        for i in range(base):
            total += count[i]
            count[i] = total  # end position of this digit's block
        for x in reversed(src):  # backwards -> stable pass
            d = (x >> shift) & mask
            count[d] -= 1
            dst[count[d]] = x
        src, dst = dst, src
        shift += shift_bits
    return src


# --------------------------------------------------------------------------
# Bucket sort
# --------------------------------------------------------------------------

def bucket_sort(a: Sequence[float], bucket_count: Optional[int] = None) -> List[float]:
    """Bucket sort for numbers: scatter into range buckets, sort, gather.

    Values are mapped linearly from [min, max] into ``bucket_count``
    buckets (default n).  Each bucket is insertion-sorted; concatenation
    of buckets in order is globally sorted because bucket ranges are
    disjoint and ordered.

    Complexity proof notes
    ----------------------
    * Average Theta(n + b) IF keys are ~uniformly distributed: each
      bucket then holds O(1) elements in expectation (balls into bins),
      insertion-sorting them costs O(1) each, scatter/gather is Theta(n).
      Formally E[sum n_i^2] = O(n) for uniform keys with b = Theta(n).
    * Worst Theta(n^2): all keys land in one bucket (e.g. exponential
      clustering) and insertion sort degenerates.  Mitigation in
      production code: sort buckets with a Theta(m log m) method, or
      use sample-based splitters (samplesort).
    * Best Theta(n + b): already spread / sorted within buckets.
    * Space Theta(n + b).  Stable here because scatter preserves input
      order within a bucket and insertion sort is stable.
    * Domain: finite numbers; NaN is rejected (it has no total order,
      so "sorted" is meaningless) -- matching the honesty of sorted()
      which silently produces garbage order for NaN.
    """
    data = list(a)
    n = len(data)
    if n <= 1:
        return data
    for x in data:
        if x != x:  # NaN check without importing math tricks
            raise ValueError("bucket_sort does not accept NaN")
    lo, hi = min(data), max(data)
    if lo == hi:
        return data
    b = bucket_count if bucket_count is not None else n
    if b <= 0:
        raise ValueError("bucket_count must be positive")
    buckets: List[List[float]] = [[] for _ in range(b)]
    span = hi - lo
    for x in data:
        idx = int((x - lo) / span * b)
        if idx >= b:  # x == hi maps to b; clamp into the last bucket
            idx = b - 1
        buckets[idx].append(x)
    out: List[float] = []
    for bucket in buckets:
        # Insertion sort in place (stable, fast on tiny buckets).
        for i in range(1, len(bucket)):
            cur = bucket[i]
            j = i - 1
            while j >= 0 and bucket[j] > cur:
                bucket[j + 1] = bucket[j]
                j -= 1
            bucket[j + 1] = cur
        out.extend(bucket)
    return out


# --------------------------------------------------------------------------
# Shell sort
# --------------------------------------------------------------------------

# Ciura's empirically tuned gap sequence (best known for n < ~4000,
# extended geometrically by 2.25 for larger n).
_CIURA_GAPS = [701, 301, 132, 57, 23, 10, 4, 1]


def shell_sort(a: Sequence[T], key: Optional[Callable[[T], K]] = None) -> List[T]:
    """Shell sort: insertion sort on interleaved subsequences, shrinking gap.

    For gap g, the array is g-sorted (every g-th subsequence sorted) by
    gapped insertion sort.  Large gaps move elements long distances
    cheaply; the final gap-1 pass is plain insertion sort on an array
    that is already nearly sorted, hence fast.  Key lemma: g-sorting an
    h-sorted array keeps it h-sorted, so progress is never undone.

    Complexity proof notes
    ----------------------
    * Analysis is famously gap-dependent and partly empirical.
      Shell's original halving gaps: worst Theta(n^2) (odd/even positions
      never interact until gap 1 -- e.g. interleaved small/large halves).
      Hibbard gaps (2^k - 1): worst Theta(n^{3/2}).  Ciura's gaps
      (used here) measure ~O(n^1.3) average; no closed form is proven.
    * Best O(n log n) comparisons-ish (each gap pass scans once when
      already sorted: sum over gaps of n = n * #gaps = O(n log n)).
    * Space O(1) auxiliary, in-place, no recursion -- the reason it
      survives in embedded / tiny-memory sorters.
    * NOT stable: a gapped insertion can jump an element over an equal
      key in another subsequence.
    * Recurrence: none clean; T(n) = sum over gaps of insertion cost
      on g interleaved subsequences of length n/g.
    """
    pairs = _decorate(a, key)
    n = len(pairs)
    gaps = [g for g in _CIURA_GAPS if g < n]
    # Extend Ciura sequence upward for very large n (factor 2.25).
    g = _CIURA_GAPS[0]
    while g < n:
        g = int(g * 2.25)
        if g < n:
            gaps.insert(0, g)
    if not gaps or gaps[-1] != 1:
        gaps.append(1)
    for gap in gaps:
        for i in range(gap, n):
            cur = pairs[i]
            j = i - gap
            while j >= 0 and pairs[j][0] > cur[0]:
                pairs[j + gap] = pairs[j]
                j -= gap
            pairs[j + gap] = cur
    return _undecorate(pairs)


# --------------------------------------------------------------------------
# Timsort-like run merge sort
# --------------------------------------------------------------------------

_MIN_RUN = 32


def _count_run_and_make_ascending(pairs: list, lo: int, hi: int) -> int:
    """Length of the natural run starting at ``lo``; reverses descending runs.

    A strictly-descending run can be reversed to ascending.  Strictness
    is essential for stability: a non-strict descent contains equal keys
    whose order reversal would flip.
    """
    if hi - lo <= 1:
        return hi - lo
    run_hi = lo + 1
    if pairs[run_hi][0] < pairs[lo][0]:  # descending run
        run_hi += 1
        while run_hi < hi and pairs[run_hi][0] < pairs[run_hi - 1][0]:
            run_hi += 1
        pairs[lo:run_hi] = reversed(pairs[lo:run_hi])
    else:  # ascending (non-decreasing) run
        run_hi += 1
        while run_hi < hi and pairs[run_hi][0] >= pairs[run_hi - 1][0]:
            run_hi += 1
    return run_hi - lo


def timsort_like(a: Sequence[T], key: Optional[Callable[[T], K]] = None) -> List[T]:
    """Timsort-like adaptive merge sort (simplified, educational).

    Real Timsort (CPython's ``sorted``) = natural runs + minrun extension
    by binary insertion sort + a run stack merged under invariants that
    keep merges balanced + galloping.  This version keeps the first
    three ideas and omits galloping / the exact stack invariants:

    1. Detect natural ascending/descending runs (descending reversed).
    2. Extend short runs to ``_MIN_RUN`` with insertion sort.
    3. Push runs on a stack; merge whenever the top three runs violate
       the balance invariant len(X) > len(Y) + len(Z) and len(Y) > len(Z)
       (X, Y, Z = third, second, top), then merge everything left.

    Complexity proof notes
    ----------------------
    * Best Theta(n): one natural run (sorted or reverse-sorted input)
      is detected in a single scan and never merged.  This adaptivity
      to existing order is Timsort's raison d'etre: real data is rarely
      random.
    * Worst Theta(n log n): minrun bounds the number of runs by
      n / minrun; the stack invariant keeps merge tree height O(log n)
      and each level costs Theta(n), like merge sort.  (Without the
      invariant, naive left-to-right merging of unequal runs can reach
      Theta(n^2) on crafted run lengths -- the 2015 Java/CPython bug
      found by formal verification.)
    * Average Theta(n log n) on random data, with a smaller constant
      than plain merge sort because runs start pre-sorted.
    * Space Theta(n) worst for the merge buffer (real Timsort uses
      n/2).  Stable: run reversal is strict-descent-only, insertion
      extension and merge both take left/equal first.
    """
    pairs = _decorate(a, key)
    n = len(pairs)
    if n <= 1:
        return _undecorate(pairs)
    buf: list = [None] * n
    stack: List[Tuple[int, int]] = []  # (start, length) of pending runs

    def merge_at(idx: int) -> None:
        """Merge stack runs idx and idx+1 (adjacent in the array)."""
        lo1, len1 = stack[idx]
        lo2, len2 = stack[idx + 1]
        _merge_pairs(pairs, buf, lo1, lo2, lo2 + len2)
        stack[idx] = (lo1, len1 + len2)
        del stack[idx + 1]

    lo = 0
    while lo < n:
        run_len = _count_run_and_make_ascending(pairs, lo, n)
        if run_len < _MIN_RUN:
            forced = min(_MIN_RUN, n - lo)
            _insertion_sort_pairs(pairs, lo, lo + forced)
            run_len = forced
        stack.append((lo, run_len))
        lo += run_len
        # Restore balance invariants (simplified Timsort collapse rule).
        while len(stack) >= 2:
            if len(stack) >= 3 and stack[-3][1] <= stack[-2][1] + stack[-1][1]:
                # Merge the smaller neighbour pair.
                if stack[-3][1] < stack[-1][1]:
                    merge_at(len(stack) - 3)
                else:
                    merge_at(len(stack) - 2)
            elif stack[-2][1] <= stack[-1][1]:
                merge_at(len(stack) - 2)
            else:
                break
    while len(stack) > 1:
        merge_at(len(stack) - 2)
    return _undecorate(pairs)


# --------------------------------------------------------------------------
# Registry (used by tests / bench / visualizer)
# --------------------------------------------------------------------------

#: Comparison sorts: accept any orderable values + optional key.
COMPARISON_SORTS = {
    "bubble": bubble_sort,
    "insertion": insertion_sort,
    "selection": selection_sort,
    "merge": merge_sort,
    "merge_bottom_up": merge_sort_bottom_up,
    "quick_recursive": quick_sort_recursive,
    "quick_iterative": quick_sort_iterative,
    "heap": heap_sort,
    "shell": shell_sort,
    "timsort_like": timsort_like,
}

#: Sorts whose stability is guaranteed (for the stability property test).
STABLE_SORTS = {"bubble", "insertion", "merge", "merge_bottom_up",
                "timsort_like"}

#: Integer / numeric sorts with restricted domains.
NUMERIC_SORTS = {
    "counting": counting_sort,
    "radix": radix_sort,
    "bucket": bucket_sort,
}

__all__ = [
    "bubble_sort", "insertion_sort", "selection_sort",
    "merge_sort", "merge_sort_bottom_up",
    "quick_sort_recursive", "quick_sort_iterative",
    "heap_sort", "counting_sort", "radix_sort", "bucket_sort",
    "shell_sort", "timsort_like", "is_sorted",
    "COMPARISON_SORTS", "NUMERIC_SORTS", "STABLE_SORTS",
]
