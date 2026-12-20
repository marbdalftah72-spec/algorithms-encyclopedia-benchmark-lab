"""
searching.py -- Searching algorithms from scratch (stdlib only).

Module 1/8 of ALGORITHMS ENCYCLOPEDIA + BENCHMARK LAB.

Conventions
-----------
* Exact-match searches return an index ``i`` with ``a[i] == target``,
  or ``-1`` when the target is absent.  With duplicates, ANY matching
  index may be returned unless the docstring says first/last.
* Bound searches (``lower_bound`` / ``upper_bound``) return an insertion
  point in ``[0, n]`` and never fail -- they are the primitives from
  which first/last/count/range queries are built, exactly like C++
  ``std::lower_bound`` / Python's :mod:`bisect`.
* All searches except ``linear_search`` require ``a`` sorted ascending.
  Behaviour on unsorted input is undefined (documented, not checked:
  checking would cost O(n) and defeat the purpose).
* An optional ``key`` extracts the comparison key from each element;
  ``target`` is then compared against keys.  (For bound searches the
  target is a key value.)

Complexity summary (n = len(a), m = position of target)
-------------------------------------------------------
algorithm            best    average    worst     space   needs sorted?
-------------------  ------  ---------  --------  ------  -------------
linear_search        O(1)    O(n)       O(n)      O(1)    no
binary_search        O(1)    O(log n)   O(log n)  O(1)    yes
lower/upper_bound    O(log n) O(log n)  O(log n)  O(1)    yes
exponential_search   O(1)    O(log m)   O(log n)  O(1)    yes
interpolation_search O(1)    O(log log n)* O(n)   O(1)    yes, uniform
ternary_search       O(1)    O(log_3 n) O(log_3 n) O(1)   yes
jump_search          O(1)    O(sqrt n)  O(sqrt n) O(1)    yes
fibonacci_search     O(1)    O(log n)   O(log n)  O(1)    yes

* expected, under uniformly distributed keys.

Lower bound: comparison searching needs Omega(log n) comparisons --
each comparison has <= 3 outcomes and there are n+1 possible answers
(found at i, or absent in one of n+1 gaps), so the decision tree has
height >= log_3(n+1).  Interpolation search beats it only by using
key *values*, like counting sort beats the sorting bound.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence, TypeVar

T = TypeVar("T")
K = TypeVar("K")


def _keyfn(key: Optional[Callable[[T], K]]) -> Callable:
    return key if key is not None else (lambda x: x)


# --------------------------------------------------------------------------
# Linear search
# --------------------------------------------------------------------------

def linear_search(a: Sequence[T], target, key: Optional[Callable] = None) -> int:
    """Linear (sequential) search: scan until match or exhaustion.

    Complexity proof notes
    ----------------------
    * Best O(1) (target first), worst Theta(n) (target last or absent --
      absence can only be proven by inspecting every element).
    * Average: if the target is present at a uniform random position,
      expected comparisons = (1 + 2 + ... + n)/n = (n+1)/2 = Theta(n).
      If absent with probability q, E = q*n + (1-q)*(n+1)/2.
    * Space O(1).  No sortedness requirement, works on any iterable
      order, streams, linked lists -- the only search that does.
    * Sentinel variant (overwrite last slot with target to drop the
      bounds check) saves a constant factor, not an order; omitted here
      because this API must not mutate the caller's sequence.
    * For tiny n (say <= 32) linear search often beats binary search in
      wall-clock time: sequential access, no branch mispredicts.
    """
    kf = _keyfn(key)
    for i, x in enumerate(a):
        if kf(x) == target:
            return i
    return -1


def linear_search_all(a: Sequence[T], target,
                      key: Optional[Callable] = None) -> list:
    """All indices where ``target`` occurs.  Theta(n) always (full scan)."""
    kf = _keyfn(key)
    return [i for i, x in enumerate(a) if kf(x) == target]


# --------------------------------------------------------------------------
# Binary search + bounds
# --------------------------------------------------------------------------

def binary_search(a: Sequence[T], target, key: Optional[Callable] = None) -> int:
    """Binary search on a sorted sequence; any matching index or -1.

    Invariant: if the target occurs, it occurs inside ``a[lo:hi]``.
    Each probe at ``mid`` discards at least half the interval: values
    left of mid are <= a[mid], values right are >= a[mid] (sortedness).

    Complexity proof notes
    ----------------------
    * Recurrence T(n) = T(n/2) + O(1) -> Theta(log n) worst AND average
      (average is log n - O(1)); best O(1) when the first probe hits.
    * At most floor(log2 n) + 1 comparisons -- optimal up to constants
      by the decision-tree lower bound in the module docstring.
    * Space O(1) iterative (a recursive form uses Theta(log n) stack
      for zero benefit).  ``mid = lo + (hi-lo)//2`` avoids the classic
      ``(lo+hi)//2`` overflow bug in fixed-width languages (Joshua
      Bloch, 2006); harmless but free in Python.
    * Duplicates: returns whichever copy a probe lands on.  Use
      :func:`find_first` / :func:`find_last` when the position matters.
    """
    kf = _keyfn(key)
    lo, hi = 0, len(a)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        v = kf(a[mid])
        if v < target:
            lo = mid + 1
        elif v > target:
            hi = mid
        else:
            return mid
    return -1


def lower_bound(a: Sequence[T], target, key: Optional[Callable] = None) -> int:
    """First index ``i`` with ``a[i] >= target``; ``n`` if none.

    Equivalent to :func:`bisect.bisect_left`.  Invariant: everything in
    ``a[:lo]`` is < target and everything in ``a[hi:]`` is >= target;
    the loop shrinks ``[lo, hi)`` to a point, which is the answer.
    Theta(log n) comparisons in all cases (no early exit: even on a hit
    we must keep searching left for an earlier equal element).
    Space O(1).
    """
    kf = _keyfn(key)
    lo, hi = 0, len(a)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if kf(a[mid]) < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def upper_bound(a: Sequence[T], target, key: Optional[Callable] = None) -> int:
    """First index ``i`` with ``a[i] > target``; ``n`` if none.

    Equivalent to :func:`bisect.bisect_right`.  Mirror of lower_bound
    with the invariant: ``a[:lo] <= target < a[hi:]``.  Theta(log n)
    time, O(1) space.  Together the bounds give, in O(log n):
    count(target) = upper - lower; the equal range is [lower, upper);
    inserting at upper_bound keeps a list sorted and stable.
    """
    kf = _keyfn(key)
    lo, hi = 0, len(a)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if kf(a[mid]) <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def find_first(a: Sequence[T], target, key: Optional[Callable] = None) -> int:
    """Index of the FIRST occurrence of ``target`` in sorted ``a``, or -1.

    Built on lower_bound: O(log n).  Correct because lower_bound lands
    on the first element >= target, which equals target iff present.
    """
    i = lower_bound(a, target, key=key)
    kf = _keyfn(key)
    if i < len(a) and kf(a[i]) == target:
        return i
    return -1


def find_last(a: Sequence[T], target, key: Optional[Callable] = None) -> int:
    """Index of the LAST occurrence of ``target`` in sorted ``a``, or -1.

    ``upper_bound - 1`` is the last element <= target; O(log n).
    """
    i = upper_bound(a, target, key=key) - 1
    kf = _keyfn(key)
    if i >= 0 and kf(a[i]) == target:
        return i
    return -1


def count_occurrences(a: Sequence[T], target,
                      key: Optional[Callable] = None) -> int:
    """How many times ``target`` occurs in sorted ``a``.  O(log n).

    Two bound searches; note this never touches the matching elements
    themselves, so counting a million duplicates is as fast as one.
    """
    return upper_bound(a, target, key=key) - lower_bound(a, target, key=key)


def range_query(a: Sequence[T], lo_val, hi_val,
                key: Optional[Callable] = None) -> tuple:
    """Half-open index range ``[i, j)`` of values in ``[lo_val, hi_val]``.

    O(log n) to locate; materialising ``a[i:j]`` afterwards is O(j-i),
    which is output size and therefore unavoidable.
    """
    return (lower_bound(a, lo_val, key=key),
            upper_bound(a, hi_val, key=key))


# --------------------------------------------------------------------------
# Exponential (galloping) search
# --------------------------------------------------------------------------

def exponential_search(a: Sequence[T], target,
                       key: Optional[Callable] = None) -> int:
    """Exponential / galloping search: bracket by doubling, then binary.

    Probe indices 1, 2, 4, 8, ... until overshooting the target, then
    binary-search the last bracket.  This is the search Timsort's
    galloping merge and unbounded/infinite-array search rely on.

    Complexity proof notes
    ----------------------
    * If the target sits at position m, bracketing takes
      ceil(log2(m+1)) probes and the bracket has size <= m, so the
      binary phase costs O(log m): total O(log m), NOT O(log n).
      Targets near the front are found exponentially faster than
      binary search over the whole array would manage.
    * Worst case m = n: O(log n), same as binary search, with a
      constant factor ~2 (two logarithmic phases).
    * Best O(1) (target at index 0).  Space O(1).
    * Unbounded variant: on a sequence of unknown length, the doubling
      probes discover a bound first -- binary search cannot even start.
    """
    kf = _keyfn(key)
    n = len(a)
    if n == 0:
        return -1
    if kf(a[0]) == target:
        return 0
    bound = 1
    while bound < n and kf(a[bound]) < target:
        bound *= 2
    lo = bound // 2
    hi = min(bound + 1, n)  # exclusive upper bound for the bracket
    # Binary search within a[lo:hi] (target, if present, is there:
    # a[lo] < target by construction unless lo == 0, and a[hi-1] either
    # >= target or hi == n).
    while lo < hi:
        mid = lo + (hi - lo) // 2
        v = kf(a[mid])
        if v < target:
            lo = mid + 1
        elif v > target:
            hi = mid
        else:
            return mid
    return -1


# --------------------------------------------------------------------------
# Interpolation search
# --------------------------------------------------------------------------

def interpolation_search(a: Sequence[float], target: float) -> int:
    """Interpolation search: guess the position from the value distribution.

    Like looking up a word in a dictionary: 'zebra' is probed near the
    end, not the middle.  Assuming keys are uniformly spread between
    ``a[lo]`` and ``a[hi]``, the expected position is
    ``lo + (target - a[lo]) * (hi - lo) / (a[hi] - a[lo])``.

    Complexity proof notes
    ----------------------
    * Expected O(log log n) probes for uniformly distributed keys
      (each probe shrinks the interval to roughly its square root:
      n -> sqrt(n) -> n^{1/4} -> ...; solving gives log log n).
      This beats the comparison lower bound by using key values.
    * Worst Theta(n): skewed distributions (exponential keys, one huge
      outlier) make the guess crawl one step at a time.  Production
      variants cap the damage by alternating with binary steps
      (interpolation-binary hybrid, worst O(log n)).
    * Best O(1).  Space O(1).  Numeric keys only; division by zero when
      a[lo] == a[hi] is guarded (then all remaining values are equal).
    """
    lo, hi = 0, len(a) - 1
    while lo <= hi and a[lo] <= target <= a[hi]:
        if a[lo] == a[hi]:
            return lo if a[lo] == target else -1
        # Interpolated probe position, clamped into [lo, hi].
        frac = (target - a[lo]) / (a[hi] - a[lo])
        pos = lo + int(frac * (hi - lo))
        pos = max(lo, min(pos, hi))
        if a[pos] == target:
            return pos
        if a[pos] < target:
            lo = pos + 1
        else:
            hi = pos - 1
    return -1


# --------------------------------------------------------------------------
# Ternary search (on a sorted array; also the unimodal optimiser pattern)
# --------------------------------------------------------------------------

def ternary_search(a: Sequence[T], target, key: Optional[Callable] = None) -> int:
    """Ternary search on a sorted sequence: two probes, discard 2/3.

    Complexity proof notes
    ----------------------
    * Recurrence T(n) = T(2n/3) + O(1) -> Theta(log_3 n) iterations,
      FEWER iterations than binary search -- but up to 2 comparisons
      per iteration, and 2 / log2(3) ~= 1.26 > 1, so total comparisons
      are ~26% MORE than binary search.  A textbook example of why
      iteration count is not cost.  For sorted-array lookup, binary
      search wins; ternary search's real home is maximising a unimodal
      (bitonic) function where no derivative exists.
    * Best O(1), worst/average Theta(log n).  Space O(1).
    """
    kf = _keyfn(key)
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        third = (hi - lo) // 3
        m1 = lo + third
        m2 = hi - third
        v1, v2 = kf(a[m1]), kf(a[m2])
        if v1 == target:
            return m1
        if v2 == target:
            return m2
        if target < v1:
            hi = m1 - 1
        elif target > v2:
            lo = m2 + 1
        else:
            lo, hi = m1 + 1, m2 - 1
    return -1


def ternary_search_max(f: Callable[[float], float],
                       lo: float, hi: float, iterations: int = 200) -> float:
    """Maximise a unimodal function ``f`` on ``[lo, hi]`` (float ternary).

    Each iteration evaluates f at the two trisection points and discards
    the outer third that cannot contain the peak (unimodality: f rises
    then falls).  Interval shrinks by 2/3 per iteration, so after k
    iterations the error is (2/3)^k * (hi-lo): 200 iterations is far
    beyond float precision for any sane interval.  Theta(iterations)
    evaluations, O(1) space.  This -- not sorted lookup -- is ternary
    search's genuine use case.
    """
    for _ in range(iterations):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if f(m1) < f(m2):
            lo = m1
        else:
            hi = m2
    return (lo + hi) / 2.0


# --------------------------------------------------------------------------
# Jump search
# --------------------------------------------------------------------------

def jump_search(a: Sequence[T], target, key: Optional[Callable] = None) -> int:
    """Jump search: hop in blocks of ~sqrt(n), then linear-scan the block.

    Complexity proof notes
    ----------------------
    * With block size B: at most n/B jumps + B linear steps.  Minimise
      f(B) = n/B + B -> f'(B) = -n/B^2 + 1 = 0 -> B = sqrt(n), giving
      Theta(sqrt n) worst/average, best O(1)... precisely O(B) when the
      target is in the first block.  Space O(1).
    * Worse than binary search asymptotically, but it only ever jumps
      FORWARD -- valuable when backward seeks are expensive (tape,
      some external-memory / streaming layouts) and as a stepping stone
      to exponential search (which removes the sqrt by doubling).
    * Requires random access for the jumps plus sortedness.
    """
    kf = _keyfn(key)
    n = len(a)
    if n == 0:
        return -1
    block = max(1, int(math.isqrt(n)))
    prev = 0
    step = block
    # Jump while the block's last element is still < target.
    while step < n and kf(a[step - 1]) < target:
        prev = step
        step += block
    # Linear scan inside the candidate block [prev, min(step, n)).
    for i in range(prev, min(step, n)):
        v = kf(a[i])
        if v == target:
            return i
        if v > target:
            return -1  # sorted: no later element can match
    return -1


# --------------------------------------------------------------------------
# Fibonacci search
# --------------------------------------------------------------------------

def fibonacci_search(a: Sequence[T], target, key: Optional[Callable] = None) -> int:
    """Fibonacci search: divide the interval by Fibonacci numbers.

    Maintain Fib numbers F(k-2), F(k-1), F(k) with F(k) >= n.  Probe at
    offset + F(k-2); on 'too big' drop to F(k-2) (interval shrinks by
    the golden ratio), on 'too small' drop to F(k-1) and advance the
    offset.  Historically motivated by machines where division was
    expensive and addition cheap: probe positions need only +/-.

    Complexity proof notes
    ----------------------
    * Interval shrinks by factor ~1/phi ~= 0.618 per step (vs 0.5 for
      binary), so Theta(log_phi n) = Theta(log n) comparisons, about
      44% more than binary search (log_phi n / log2 n = ln2/ln phi).
    * Best O(1), worst/average Theta(log n).  Space O(1) (three ints;
      no table needed if generated on the fly as here).
    * Cache story: probes cluster nearer the front than binary search,
      which once helped on tape/disk; on modern hardware binary search
      (or branchless / Eytzinger layout) wins.
    """
    kf = _keyfn(key)
    n = len(a)
    if n == 0:
        return -1
    # Smallest Fibonacci number >= n: fib_m2, fib_m1, fib_m = F(k-2..k).
    fib_m2, fib_m1 = 0, 1
    fib_m = fib_m2 + fib_m1
    while fib_m < n:
        fib_m2, fib_m1 = fib_m1, fib_m
        fib_m = fib_m2 + fib_m1
    offset = -1  # all indices <= offset are known < target
    while fib_m > 1:
        i = min(offset + fib_m2, n - 1)
        v = kf(a[i])
        if v < target:
            # Discard left part: new interval size F(k-1).
            fib_m, fib_m1, fib_m2 = fib_m1, fib_m2, fib_m1 - fib_m2
            offset = i
        elif v > target:
            # Discard right part: new interval size F(k-2).
            fib_m, fib_m1, fib_m2 = fib_m2, fib_m1 - fib_m2, fib_m2 - (fib_m1 - fib_m2)
        else:
            return i
    # One candidate may remain just right of offset.
    if fib_m1 and offset + 1 < n and kf(a[offset + 1]) == target:
        return offset + 1
    return -1


#: Exact-match searches usable on sorted numeric data (bench registry).
SORTED_SEARCHES = {
    "binary": binary_search,
    "exponential": exponential_search,
    "interpolation": interpolation_search,
    "ternary": ternary_search,
    "jump": jump_search,
    "fibonacci": fibonacci_search,
}

__all__ = [
    "linear_search", "linear_search_all",
    "binary_search", "lower_bound", "upper_bound",
    "find_first", "find_last", "count_occurrences", "range_query",
    "exponential_search", "interpolation_search",
    "ternary_search", "ternary_search_max",
    "jump_search", "fibonacci_search",
    "SORTED_SEARCHES",
]
