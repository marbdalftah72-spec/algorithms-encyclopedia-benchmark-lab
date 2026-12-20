"""Computational geometry from scratch (Python standard library only).

Module 6/8 of the Algorithms Encyclopedia.

Contents
--------
* Points / vectors and elementary predicates (orientation, on-segment).
* Segment intersection (including collinear overlap) and line intersection.
* Convex hulls: Andrew monotone chain, Graham scan, Jarvis march.
* Closest pair of points by divide and conquer (plus an O(n^2) oracle).
* Point-in-polygon (boundary-aware), polygon area / centroid / perimeter.
* Rotating calipers: diameter (antipodal pairs) and minimum width.
* Line-sweep segment-intersection reporting (x-interval sweep).
* KD-tree with nearest-neighbour, k-nearest and radius search.
* Delaunay triangulation by the Bowyer-Watson algorithm.
* Voronoi diagram edges / rays derived from Delaunay circumcentres.
* Circle-circle and line-circle intersections.
* Smallest enclosing circle: Welzl recursion + the equivalent incremental
  (expected-linear) formulation used for larger inputs.

Conventions
-----------
* Points may be passed as ``Point`` objects or plain ``(x, y)`` tuples;
  results are returned as ``Point`` objects (which compare equal to the
  matching tuple, because ``Point`` is a ``NamedTuple``).
* Polygons are sequences of vertices in order (either winding), without
  repeating the first vertex at the end.
* Hulls are returned counter-clockwise starting from the lexicographically
  smallest point, without repeating the first point.  Collinear points on
  hull edges are excluded unless ``include_collinear=True``.
* ``EPS`` tolerances are absolute; inputs are expected at a moderate scale.

Complexity summary (n = number of points / segments, h = hull size,
k = number of reported intersections)
------------------------------------------------------------------
* orientation / segment intersection ........ O(1)
* Andrew hull / Graham scan ................. O(n log n)
* Jarvis march .............................. O(n h)
* closest pair (divide and conquer) ......... O(n log n)
* point in polygon .......................... O(n)
* polygon area / centroid ................... O(n)
* diameter / width (rotating calipers) ...... O(n) after the hull
* sweep segment intersections ............... O(n log n + c) where c is the
  number of candidate pairs whose x-intervals overlap (c = O(n^2) in the
  worst case, e.g. all segments spanning the full width; a full
  Bentley-Ottmann sweep would give O((n + k) log n) -- see README)
* KD-tree build / average NN query .......... O(n log n) / O(log n) average,
  O(n) worst-case query
* Delaunay (Bowyer-Watson, naive cavity) ..... O(n^2) worst case,
  ~O(n) triangles expected for random points
* Voronoi from Delaunay ..................... O(n)
* smallest enclosing circle ................. expected O(n) (randomised
  incremental / Welzl), O(n^3) worst case for the triple loop
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from heapq import heappush, heapreplace
from typing import Iterable, List, NamedTuple, Optional, Sequence, Tuple

EPS = 1e-9


# ---------------------------------------------------------------------------
# Points and vectors
# ---------------------------------------------------------------------------

class Point(NamedTuple):
    """An immutable 2-D point / vector."""

    x: float
    y: float

    # -- vector arithmetic -------------------------------------------------
    def __add__(self, other: "Point") -> "Point":
        return Point(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Point") -> "Point":
        return Point(self.x - other.x, self.y - other.y)

    def __neg__(self) -> "Point":
        return Point(-self.x, -self.y)

    def __mul__(self, scalar: float) -> "Point":
        return Point(self.x * scalar, self.y * scalar)

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> "Point":
        return Point(self.x / scalar, self.y / scalar)

    # -- products and magnitudes -------------------------------------------
    def dot(self, other: "Point") -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: "Point") -> float:
        """Z-component of the 3-D cross product (signed parallelogram area)."""
        return self.x * other.y - self.y * other.x

    def norm2(self) -> float:
        return self.x * self.x + self.y * self.y

    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    def dist2(self, other: "Point") -> float:
        dx = self.x - other.x
        dy = self.y - other.y
        return dx * dx + dy * dy

    def dist(self, other: "Point") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def unit(self) -> "Point":
        n = self.norm()
        if n == 0.0:
            raise ValueError("cannot normalise the zero vector")
        return self / n

    def perp(self) -> "Point":
        """Rotate 90 degrees counter-clockwise."""
        return Point(-self.y, self.x)

    def angle(self) -> float:
        """Polar angle in (-pi, pi]."""
        return math.atan2(self.y, self.x)


def as_point(p) -> Point:
    """Coerce a tuple/list/Point into a Point."""
    if isinstance(p, Point):
        return p
    return Point(float(p[0]), float(p[1]))


def as_points(points: Iterable) -> List[Point]:
    return [as_point(p) for p in points]


def add(a: Point, b: Point) -> Point:
    return a + b


def sub(a: Point, b: Point) -> Point:
    return a - b


def scale(a: Point, s: float) -> Point:
    return a * s


def dot(a: Point, b: Point) -> float:
    return a.dot(b)


def cross(a: Point, b: Point) -> float:
    return a.cross(b)


def norm(a: Point) -> float:
    return a.norm()


def dist(a: Point, b: Point) -> float:
    return a.dist(b)


def dist2(a: Point, b: Point) -> float:
    return a.dist2(b)


def midpoint(a: Point, b: Point) -> Point:
    return Point((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)


def rotate(a: Point, theta: float) -> Point:
    """Rotate vector ``a`` by ``theta`` radians counter-clockwise."""
    c, s = math.cos(theta), math.sin(theta)
    return Point(a.x * c - a.y * s, a.x * s + a.y * c)


def bounding_box(points: Sequence) -> Tuple[Point, Point]:
    """Return (min_corner, max_corner).  O(n)."""
    pts = as_points(points)
    if not pts:
        raise ValueError("bounding_box of empty point set")
    return (Point(min(p.x for p in pts), min(p.y for p in pts)),
            Point(max(p.x for p in pts), max(p.y for p in pts)))


# ---------------------------------------------------------------------------
# Elementary predicates
# ---------------------------------------------------------------------------

def cross_value(o: Point, a: Point, b: Point) -> float:
    """(a - o) x (b - o): twice the signed area of triangle o-a-b."""
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)


def orientation(o, a, b) -> int:
    """+1 if o->a->b turns left (CCW), -1 if right (CW), 0 if collinear."""
    v = cross_value(as_point(o), as_point(a), as_point(b))
    if v > EPS:
        return 1
    if v < -EPS:
        return -1
    return 0


def on_segment(p, a, b) -> bool:
    """True if p lies on the closed segment a-b (within EPS)."""
    p, a, b = as_point(p), as_point(a), as_point(b)
    if abs(cross_value(a, b, p)) > EPS:
        return False
    return (min(a.x, b.x) - EPS <= p.x <= max(a.x, b.x) + EPS and
            min(a.y, b.y) - EPS <= p.y <= max(a.y, b.y) + EPS)


@dataclass(frozen=True)
class Segment:
    a: Point
    b: Point

    def length(self) -> float:
        return self.a.dist(self.b)

    def midpoint(self) -> Point:
        return midpoint(self.a, self.b)


def as_segment(s) -> Segment:
    if isinstance(s, Segment):
        return s
    return Segment(as_point(s[0]), as_point(s[1]))


def segments_intersect(s1, s2) -> bool:
    """True if the two closed segments share at least one point.  O(1)."""
    p1, p2 = as_segment(s1).a, as_segment(s1).b
    p3, p4 = as_segment(s2).a, as_segment(s2).b
    d1 = orientation(p3, p4, p1)
    d2 = orientation(p3, p4, p2)
    d3 = orientation(p1, p2, p3)
    d4 = orientation(p1, p2, p4)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return True
    # Degenerate / touching cases.
    return ((d1 == 0 and on_segment(p1, p3, p4)) or
            (d2 == 0 and on_segment(p2, p3, p4)) or
            (d3 == 0 and on_segment(p3, p1, p2)) or
            (d4 == 0 and on_segment(p4, p1, p2)))


def line_intersection(p1, p2, p3, p4) -> Optional[Point]:
    """Intersection of the infinite lines p1p2 and p3p4, or None if parallel."""
    p1, p2, p3, p4 = map(as_point, (p1, p2, p3, p4))
    r, s = p2 - p1, p4 - p3
    denom = r.cross(s)
    if abs(denom) <= EPS:
        return None
    t = (p3 - p1).cross(s) / denom
    return p1 + r * t


def segment_intersection_point(s1, s2) -> Optional[Point]:
    """A representative common point of two segments, or None.

    For a proper crossing / endpoint touch this is the unique point.
    For collinear overlapping segments it is the midpoint of the overlap.
    """
    seg1, seg2 = as_segment(s1), as_segment(s2)
    if not segments_intersect(seg1, seg2):
        return None
    p = line_intersection(seg1.a, seg1.b, seg2.a, seg2.b)
    if p is not None:
        return p
    # Collinear (or a degenerate point-segment): collect the endpoints of
    # each segment that lie on the other; their extremes bound the overlap.
    inside = [q for q in (seg1.a, seg1.b) if on_segment(q, seg2.a, seg2.b)]
    inside += [q for q in (seg2.a, seg2.b) if on_segment(q, seg1.a, seg1.b)]
    if not inside:  # pragma: no cover - segments_intersect said yes
        return None
    lo = min(inside)
    hi = max(inside)
    return midpoint(lo, hi)


def closest_point_on_segment(p, a, b) -> Point:
    p, a, b = as_point(p), as_point(a), as_point(b)
    ab = b - a
    denom = ab.norm2()
    if denom == 0.0:
        return a
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    return a + ab * t


def point_segment_distance(p, a, b) -> float:
    p = as_point(p)
    return p.dist(closest_point_on_segment(p, a, b))


def point_line_distance(p, a, b) -> float:
    """Distance from p to the infinite line through a and b."""
    p, a, b = as_point(p), as_point(a), as_point(b)
    ab = b - a
    if ab.norm2() == 0.0:
        return p.dist(a)
    return abs(ab.cross(p - a)) / ab.norm()


# ---------------------------------------------------------------------------
# Convex hulls
# ---------------------------------------------------------------------------

def _unique_sorted(points: Sequence) -> List[Point]:
    return sorted(set(as_points(points)))


def convex_hull_andrew(points: Sequence, include_collinear: bool = False) -> List[Point]:
    """Andrew's monotone chain.  O(n log n), dominated by the sort."""
    pts = _unique_sorted(points)
    if len(pts) <= 1:
        return pts
    if all(orientation(pts[0], pts[-1], p) == 0 for p in pts):
        return pts if include_collinear else [pts[0], pts[-1]]

    def bad_turn(o: Point, a: Point, b: Point) -> bool:
        c = cross_value(o, a, b)
        return c < -EPS if include_collinear else c <= EPS

    lower: List[Point] = []
    for p in pts:
        while len(lower) >= 2 and bad_turn(lower[-2], lower[-1], p):
            lower.pop()
        lower.append(p)
    upper: List[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and bad_turn(upper[-2], upper[-1], p):
            upper.pop()
        upper.append(p)
    # Each chain's last point repeats the other chain's first point.
    return lower[:-1] + upper[:-1]


def convex_hull_graham(points: Sequence, include_collinear: bool = False) -> List[Point]:
    """Graham scan: polar sort around the lowest point, then a stack sweep.

    O(n log n).  The polar sort key is (half-plane, cross product, distance)
    implemented via atan2 for clarity; the scan itself is O(n).
    """
    pts = _unique_sorted(points)
    if len(pts) <= 1:
        return pts
    pivot = min(pts, key=lambda p: (p.y, p.x))
    rest = [p for p in pts if p != pivot]
    rest.sort(key=lambda p: (math.atan2(p.y - pivot.y, p.x - pivot.x),
                             pivot.dist2(p)))
    if include_collinear and rest:
        # The farthest run (same polar angle as the last point) must be
        # processed far-to-near so collinear boundary points survive.
        last_angle = math.atan2(rest[-1].y - pivot.y, rest[-1].x - pivot.x)
        i = len(rest) - 1
        while i >= 0 and abs(math.atan2(rest[i].y - pivot.y,
                                        rest[i].x - pivot.x) - last_angle) <= EPS:
            i -= 1
        rest[i + 1:] = reversed(rest[i + 1:])

    def bad_turn(o: Point, a: Point, b: Point) -> bool:
        c = cross_value(o, a, b)
        return c < -EPS if include_collinear else c <= EPS

    stack: List[Point] = [pivot]
    for p in rest:
        while len(stack) >= 2 and bad_turn(stack[-2], stack[-1], p):
            stack.pop()
        stack.append(p)
    if len(stack) > 1 and not include_collinear:
        # Drop a final point collinear with pivot and its predecessor
        # (can only matter when every point is collinear).
        if orientation(stack[-2], stack[-1], pivot) == 0 and len(stack) > 2:
            stack.pop()
    # Rotate so the hull starts at the lexicographically smallest point,
    # matching the other implementations.
    start = min(range(len(stack)), key=lambda i: stack[i])
    return stack[start:] + stack[:start]


def convex_hull_jarvis(points: Sequence, include_collinear: bool = False) -> List[Point]:
    """Jarvis march (gift wrapping).  O(n h) -- output-sensitive.

    Repeatedly pick, from the current hull point, the candidate such that
    every other point lies to its left.  Ties (collinear candidates) are
    broken toward the farthest point, or the nearest when collinear
    boundary points are to be included.
    """
    pts = _unique_sorted(points)
    if len(pts) <= 1:
        return pts
    if all(orientation(pts[0], pts[-1], p) == 0 for p in pts):
        return pts if include_collinear else [pts[0], pts[-1]]

    start = pts[0]  # lexicographically smallest: on the hull
    hull: List[Point] = []
    current = start
    while True:
        hull.append(current)
        nxt = None
        for cand in pts:
            if cand == current:
                continue
            if nxt is None:
                nxt = cand
                continue
            c = cross_value(current, nxt, cand)
            if c < -EPS:
                nxt = cand
            elif abs(c) <= EPS:
                # Same ray or opposite ray?  Only same-ray ties matter.
                if (nxt - current).dot(cand - current) > 0:
                    if include_collinear and current.dist2(cand) < current.dist2(nxt):
                        nxt = cand
                    elif not include_collinear and current.dist2(cand) > current.dist2(nxt):
                        nxt = cand
        assert nxt is not None
        current = nxt
        if current == start:
            break
        if len(hull) > len(pts) + 1:  # pragma: no cover - safety net
            raise RuntimeError("Jarvis march failed to terminate")
    return hull


_HULL_ALGORITHMS = {
    "andrew": convex_hull_andrew,
    "monotone_chain": convex_hull_andrew,
    "graham": convex_hull_graham,
    "jarvis": convex_hull_jarvis,
    "gift_wrapping": convex_hull_jarvis,
}


def convex_hull(points: Sequence, algorithm: str = "andrew",
                include_collinear: bool = False) -> List[Point]:
    """Dispatch to one of the three hull implementations."""
    try:
        fn = _HULL_ALGORITHMS[algorithm.lower()]
    except KeyError:
        raise ValueError(f"unknown hull algorithm: {algorithm!r}") from None
    return fn(points, include_collinear=include_collinear)


# ---------------------------------------------------------------------------
# Closest pair of points
# ---------------------------------------------------------------------------

def closest_pair_bruteforce(points: Sequence) -> Tuple[float, Point, Point]:
    """O(n^2) oracle: (distance, p, q).  Used to verify the fast version."""
    pts = as_points(points)
    if len(pts) < 2:
        raise ValueError("closest pair needs at least two points")
    best_d2 = math.inf
    best = (pts[0], pts[1])
    for i in range(len(pts)):
        pi = pts[i]
        for j in range(i + 1, len(pts)):
            d2 = pi.dist2(pts[j])
            if d2 < best_d2:
                best_d2, best = d2, (pi, pts[j])
    return math.sqrt(best_d2), best[0], best[1]


def closest_pair(points: Sequence) -> Tuple[float, Point, Point]:
    """Closest pair by divide and conquer.  O(n log n).

    Split by x at the median, recurse, then examine the vertical strip of
    width 2d around the dividing line.  Inside the strip (sorted by y)
    each point need only be compared with the next few points whose
    y differs by less than d -- a packing argument bounds that number by
    a small constant, which is what makes the merge step linear.
    Duplicate points short-circuit to distance 0.
    """
    pts = as_points(points)
    if len(pts) < 2:
        raise ValueError("closest pair needs at least two points")
    seen = set()
    for p in pts:
        if p in seen:
            return 0.0, p, p
        seen.add(p)

    # Work on plain (x, y) tuples internally: measurably faster than
    # Point attribute access in the recursive hot loop.
    by_x = sorted((p.x, p.y) for p in pts)

    def rec(px):
        """Return (best_d2, p, q, points sorted by y); p/q are tuples."""
        n = len(px)
        if n <= 3:
            best_d2, bp, bq = math.inf, px[0], px[-1]
            for i in range(n):
                xi, yi = px[i]
                for j in range(i + 1, n):
                    dx = xi - px[j][0]
                    dy = yi - px[j][1]
                    d2 = dx * dx + dy * dy
                    if d2 < best_d2:
                        best_d2, bp, bq = d2, px[i], px[j]
            return best_d2, bp, bq, sorted(px, key=lambda p: p[1])
        mid = n // 2
        mid_x = px[mid][0]
        ld2, lp, lq, left_y = rec(px[:mid])
        rd2, rp, rq, right_y = rec(px[mid:])
        if ld2 <= rd2:
            best_d2, bp, bq = ld2, lp, lq
        else:
            best_d2, bp, bq = rd2, rp, rq
        # Merge the y-sorted halves (keeps the whole algorithm O(n log n)).
        merged_y = []
        i = j = 0
        while i < len(left_y) and j < len(right_y):
            if left_y[i][1] <= right_y[j][1]:
                merged_y.append(left_y[i])
                i += 1
            else:
                merged_y.append(right_y[j])
                j += 1
        merged_y.extend(left_y[i:])
        merged_y.extend(right_y[j:])
        # Strip scan: only points within sqrt(best_d2) of the dividing
        # line, each compared with the next few in y order.
        strip = [p for p in merged_y if (p[0] - mid_x) ** 2 < best_d2]
        for i in range(len(strip)):
            xi, yi = strip[i]
            for j in range(i + 1, len(strip)):
                dy = strip[j][1] - yi
                if dy * dy >= best_d2:
                    break
                dx = strip[j][0] - xi
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2, bp, bq = d2, strip[i], strip[j]
        return best_d2, bp, bq, merged_y

    d2, p, q, _ = rec(by_x)
    return math.sqrt(d2), Point(*p), Point(*q)


# ---------------------------------------------------------------------------
# Polygons
# ---------------------------------------------------------------------------

def polygon_signed_area(polygon: Sequence) -> float:
    """Shoelace formula; positive for CCW winding.  O(n)."""
    pts = as_points(polygon)
    total = 0.0
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        total += a.x * b.y - b.x * a.y
    return total / 2.0


def polygon_area(polygon: Sequence) -> float:
    return abs(polygon_signed_area(polygon))


def polygon_centroid(polygon: Sequence) -> Point:
    """Area centroid (centre of mass of the filled polygon).  O(n).

    Falls back to the vertex average for a degenerate (zero-area) polygon.
    """
    pts = as_points(polygon)
    if not pts:
        raise ValueError("centroid of empty polygon")
    cross_sum = 0.0
    cx = cy = 0.0
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        c = a.x * b.y - b.x * a.y
        cross_sum += c
        cx += (a.x + b.x) * c
        cy += (a.y + b.y) * c
    if abs(cross_sum) <= EPS:
        return Point(sum(p.x for p in pts) / len(pts),
                     sum(p.y for p in pts) / len(pts))
    factor = 1.0 / (3.0 * cross_sum)  # 6 * signed_area = 3 * cross_sum
    return Point(cx * factor, cy * factor)


def polygon_perimeter(polygon: Sequence) -> float:
    pts = as_points(polygon)
    return sum(pts[i].dist(pts[(i + 1) % len(pts)]) for i in range(len(pts)))


def polygon_is_convex(polygon: Sequence) -> bool:
    """True if every turn has the same sign (collinear turns allowed)."""
    pts = as_points(polygon)
    if len(pts) < 3:
        return False
    sign = 0
    for i in range(len(pts)):
        c = cross_value(pts[i], pts[(i + 1) % len(pts)],
                        pts[(i + 2) % len(pts)])
        if abs(c) > EPS:
            s = 1 if c > 0 else -1
            if sign == 0:
                sign = s
            elif s != sign:
                return False
    return True


def point_in_polygon_classify(point, polygon: Sequence) -> str:
    """Return 'inside', 'outside' or 'boundary'.  O(n), ray casting.

    A horizontal ray to +infinity is cast from the point; edges are
    counted with the half-open rule ((y1 > y) != (y2 > y)) so vertices
    on the ray are never double-counted.  Boundary membership is tested
    first with exact on-segment checks.
    """
    p = as_point(point)
    pts = as_points(polygon)
    if len(pts) < 3:
        raise ValueError("polygon needs at least three vertices")
    inside = False
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        if on_segment(p, a, b):
            return "boundary"
        if (a.y > p.y) != (b.y > p.y):
            x_cross = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y)
            if x_cross > p.x:
                inside = not inside
    return "inside" if inside else "outside"


def point_in_polygon(point, polygon: Sequence,
                     include_boundary: bool = True) -> bool:
    cls = point_in_polygon_classify(point, polygon)
    return cls == "inside" or (include_boundary and cls == "boundary")


# ---------------------------------------------------------------------------
# Rotating calipers: diameter and width
# ---------------------------------------------------------------------------

def _hull_ccw(points: Sequence) -> List[Point]:
    hull = convex_hull_andrew(points)
    if len(hull) >= 3 and polygon_signed_area(hull) < 0:
        hull.reverse()
    return hull


def antipodal_pairs(points: Sequence) -> List[Tuple[Point, Point]]:
    """All antipodal vertex pairs of the convex hull, by rotating calipers.

    O(n) after the O(n log n) hull.  An antipodal pair admits parallel
    supporting lines through both points; the diameter endpoints are
    always such a pair, which is why calipers beat the O(h^2) scan.
    """
    hull = _hull_ccw(points)
    m = len(hull)
    if m < 2:
        return []
    if m == 2:
        return [(hull[0], hull[1])]
    pairs: List[Tuple[Point, Point]] = []
    j = 1
    for i in range(m):
        ni = (i + 1) % m
        edge = hull[ni] - hull[i]
        # Advance j to the vertex farthest from the directed edge line.
        while edge.cross(hull[(j + 1) % m] - hull[i]) > \
                edge.cross(hull[j] - hull[i]) + EPS:
            j = (j + 1) % m
        pairs.append((hull[i], hull[j]))
        pairs.append((hull[ni], hull[j]))
    # Deduplicate as unordered pairs, preserving order.
    seen = set()
    out = []
    for a, b in pairs:
        key = (a, b) if a <= b else (b, a)
        if key not in seen and a != b:
            seen.add(key)
            out.append((a, b))
    return out


def diameter(points: Sequence) -> Tuple[float, Point, Point]:
    """Farthest pair (convex-hull diameter) via rotating calipers.

    O(n log n) overall (hull), O(h) calipers sweep.
    Returns (distance, p, q).
    """
    pts = as_points(points)
    if len(pts) < 2:
        raise ValueError("diameter needs at least two points")
    best_d2, bp, bq = -1.0, pts[0], pts[1]
    for a, b in antipodal_pairs(pts):
        d2 = a.dist2(b)
        if d2 > best_d2:
            best_d2, bp, bq = d2, a, b
    return math.sqrt(best_d2), bp, bq


def diameter_bruteforce(points: Sequence) -> Tuple[float, Point, Point]:
    pts = as_points(points)
    if len(pts) < 2:
        raise ValueError("diameter needs at least two points")
    best_d2, bp, bq = -1.0, pts[0], pts[1]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d2 = pts[i].dist2(pts[j])
            if d2 > best_d2:
                best_d2, bp, bq = d2, pts[i], pts[j]
    return math.sqrt(best_d2), bp, bq


def polygon_width(points: Sequence) -> Tuple[float, Point]:
    """Minimum width of the convex hull and a unit direction achieving it.

    The width in direction u is the extent of the projection onto the
    perpendicular; the minimum over all directions is attained with one
    hull edge flush against a supporting line, so it suffices to sweep
    edge normals while a caliper pointer tracks the farthest vertex.
    O(n log n) overall.  Returns (width, unit_normal_direction).
    """
    hull = _hull_ccw(points)
    m = len(hull)
    if m < 2:
        return 0.0, Point(1.0, 0.0)
    if m == 2:
        return 0.0, (hull[1] - hull[0]).unit().perp()
    best = math.inf
    best_dir = Point(1.0, 0.0)
    j = 1
    for i in range(m):
        ni = (i + 1) % m
        edge = hull[ni] - hull[i]
        length = edge.norm()
        if length == 0.0:
            continue
        while edge.cross(hull[(j + 1) % m] - hull[i]) > \
                edge.cross(hull[j] - hull[i]) + EPS:
            j = (j + 1) % m
        width = edge.cross(hull[j] - hull[i]) / length
        if width < best:
            best = width
            best_dir = edge.perp().unit()  # outward/inward normal (unit)
    return best, best_dir


def minimum_area_rectangle(points: Sequence) -> Tuple[float, List[Point]]:
    """Smallest-area enclosing rectangle (one side flush with a hull edge).

    O(h^2) reference implementation over hull edge directions -- simple
    and exact; a calipers version would be O(h).  Returns (area, corners).
    """
    hull = _hull_ccw(points)
    if len(hull) < 2:
        raise ValueError("need at least two points")
    if len(hull) == 2:
        return 0.0, [hull[0], hull[1], hull[1], hull[0]]
    best_area = math.inf
    best_corners: List[Point] = []
    m = len(hull)
    for i in range(m):
        edge = hull[(i + 1) % m] - hull[i]
        if edge.norm2() == 0.0:
            continue
        u = edge.unit()
        v = u.perp()
        us = [p.dot(u) for p in hull]
        vs = [p.dot(v) for p in hull]
        area = (max(us) - min(us)) * (max(vs) - min(vs))
        if area < best_area:
            best_area = area
            corners_uv = [(min(us), min(vs)), (max(us), min(vs)),
                          (max(us), max(vs)), (min(us), max(vs))]
            best_corners = [u * a + v * b for a, b in corners_uv]
    return best_area, best_corners


# ---------------------------------------------------------------------------
# Line sweep: all segment intersections
# ---------------------------------------------------------------------------

def segment_intersections_bruteforce(
        segments: Sequence) -> List[Tuple[int, int, Point]]:
    """O(n^2) oracle: sorted [(i, j, point)] with i < j for every
    intersecting pair."""
    segs = [as_segment(s) for s in segments]
    out: List[Tuple[int, int, Point]] = []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            p = segment_intersection_point(segs[i], segs[j])
            if p is not None:
                out.append((i, j, p))
    return out


def sweep_line_segment_intersections(
        segments: Sequence) -> List[Tuple[int, int, Point]]:
    """Report all intersecting segment pairs with a vertical line sweep.

    Events are segment left/right x-endpoints, processed left to right
    (starts before ends at equal x, so touching at a shared x is still
    detected).  The active set holds every segment whose x-interval
    contains the sweep line; a starting segment is tested only against
    active segments, because any segment it could meet must overlap it
    in x.  Pairs with disjoint x-intervals are never compared -- that
    pruning is the whole point of the sweep.

    Complexity: O(n log n + c) for sorting + c candidate tests, where c
    is the number of x-overlapping pairs.  c is small for short segments
    but O(n^2) when every segment spans the full width.  The classical
    Bentley-Ottmann sweep additionally orders the active set by y at the
    sweep line and only tests neighbours, achieving O((n + k) log n) for
    k intersections, at the cost of delicate degeneracy handling
    (vertical / collinear / concurrent segments), which this version
    handles exactly instead.  Output matches the brute-force oracle.
    """
    segs = [as_segment(s) for s in segments]
    # Event: (x, kind, index); kind 0 = start, 1 = end (starts first).
    events: List[Tuple[float, int, int]] = []
    for i, s in enumerate(segs):
        events.append((min(s.a.x, s.b.x), 0, i))
        events.append((max(s.a.x, s.b.x), 1, i))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    active: List[int] = []          # indices with x-interval covering sweep
    active_set = set()
    out: List[Tuple[int, int, Point]] = []
    for _x, kind, i in events:
        if kind == 0:
            for j in active:
                p = segment_intersection_point(segs[i], segs[j])
                if p is not None:
                    lo, hi = (j, i) if j < i else (i, j)
                    out.append((lo, hi, p))
            active.append(i)
            active_set.add(i)
        else:
            if i in active_set:
                active_set.discard(i)
                active.remove(i)
    out.sort(key=lambda t: (t[0], t[1]))
    return out


# ---------------------------------------------------------------------------
# KD-tree
# ---------------------------------------------------------------------------

class _KDNode(NamedTuple):
    point: Point
    index: int        # index in the original input sequence
    axis: int         # 0 = x, 1 = y
    left: Optional["_KDNode"]
    right: Optional["_KDNode"]


class KDTree:
    """Balanced 2-D KD-tree: median split, alternating axes.

    Build O(n log n); nearest-neighbour search prunes the far subtree
    whenever the splitting plane is farther than the best distance so
    far -- O(log n) average for well-spread data, O(n) worst case.
    """

    def __init__(self, points: Sequence):
        pts = as_points(points)
        self._points = pts
        items = [(p, i) for i, p in enumerate(pts)]
        self._root = self._build(items, depth=0)

    def __len__(self) -> int:
        return len(self._points)

    @staticmethod
    def _build(items: List[Tuple[Point, int]], depth: int) -> Optional[_KDNode]:
        if not items:
            return None
        axis = depth % 2
        items.sort(key=lambda it: it[0][axis])
        mid = len(items) // 2
        point, index = items[mid]
        return _KDNode(point, index, axis,
                       KDTree._build(items[:mid], depth + 1),
                       KDTree._build(items[mid + 1:], depth + 1))

    def nearest(self, query) -> Tuple[float, Point, int]:
        """(distance, point, original_index) of the nearest neighbour."""
        if self._root is None:
            raise ValueError("nearest neighbour in an empty KD-tree")
        q = as_point(query)
        best = [math.inf, None, -1]  # dist2, point, index

        def search(node: Optional[_KDNode]) -> None:
            if node is None:
                return
            d2 = q.dist2(node.point)
            if d2 < best[0]:
                best[0], best[1], best[2] = d2, node.point, node.index
            diff = q[node.axis] - node.point[node.axis]
            near, far = (node.left, node.right) if diff < 0 \
                else (node.right, node.left)
            search(near)
            if diff * diff < best[0]:
                search(far)

        search(self._root)
        return math.sqrt(best[0]), best[1], best[2]

    def k_nearest(self, query, k: int) -> List[Tuple[float, Point, int]]:
        """The k nearest neighbours, sorted by distance ascending."""
        if k <= 0:
            return []
        q = as_point(query)
        # Max-heap (via negated distance) of the k best so far.
        heap: List[Tuple[float, Point, int]] = []

        def search(node: Optional[_KDNode]) -> None:
            if node is None:
                return
            d2 = q.dist2(node.point)
            entry = (-d2, node.point, node.index)
            if len(heap) < k:
                heappush(heap, entry)
            elif d2 < -heap[0][0]:
                heapreplace(heap, entry)
            diff = q[node.axis] - node.point[node.axis]
            near, far = (node.left, node.right) if diff < 0 \
                else (node.right, node.left)
            search(near)
            if len(heap) < k or diff * diff < -heap[0][0]:
                search(far)

        search(self._root)
        result = [(math.sqrt(-neg_d2), p, i) for neg_d2, p, i in heap]
        result.sort(key=lambda t: (t[0], t[2]))
        return result

    def radius_search(self, query, radius: float) -> List[Tuple[float, Point, int]]:
        """All points within ``radius`` of the query, sorted by distance."""
        q = as_point(query)
        r2 = radius * radius
        out: List[Tuple[float, Point, int]] = []

        def search(node: Optional[_KDNode]) -> None:
            if node is None:
                return
            d2 = q.dist2(node.point)
            if d2 <= r2 + EPS:
                out.append((math.sqrt(d2), node.point, node.index))
            diff = q[node.axis] - node.point[node.axis]
            near, far = (node.left, node.right) if diff < 0 \
                else (node.right, node.left)
            search(near)
            if diff * diff <= r2 + EPS:
                search(far)

        search(self._root)
        out.sort(key=lambda t: (t[0], t[2]))
        return out


# ---------------------------------------------------------------------------
# Circles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Circle:
    center: Point
    radius: float

    def contains(self, p, eps: float = 1e-9) -> bool:
        return as_point(p).dist(self.center) <= self.radius + eps

    def area(self) -> float:
        return math.pi * self.radius * self.radius

    def circumference(self) -> float:
        return 2.0 * math.pi * self.radius


def circle_from_2_points(a, b) -> Circle:
    """Smallest circle with a and b on its boundary (diameter a-b)."""
    a, b = as_point(a), as_point(b)
    return Circle(midpoint(a, b), a.dist(b) / 2.0)


def circumcenter(a, b, c) -> Optional[Point]:
    """Centre of the circle through a, b, c; None if they are collinear."""
    a, b, c = as_point(a), as_point(b), as_point(c)
    d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y))
    if abs(d) <= EPS:
        return None
    a2, b2, c2 = a.norm2(), b.norm2(), c.norm2()
    ux = (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d
    uy = (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d
    return Point(ux, uy)


def circumcircle(a, b, c) -> Optional[Circle]:
    centre = circumcenter(a, b, c)
    if centre is None:
        return None
    return Circle(centre, centre.dist(as_point(a)))


def circle_from_3_points(a, b, c) -> Optional[Circle]:
    """Circumcircle of a, b, c (None when collinear)."""
    return circumcircle(a, b, c)


def circle_circle_intersections(c1: Circle, c2: Circle) -> List[Point]:
    """0, 1 (tangent) or 2 intersection points of two circles.  O(1).

    Coincident identical circles have infinitely many intersections;
    by convention an empty list is returned for that case.
    """
    d = c1.center.dist(c2.center)
    r1, r2 = c1.radius, c2.radius
    if d <= EPS:
        return []  # concentric (identical or disjoint)
    if d > r1 + r2 + EPS or d < abs(r1 - r2) - EPS:
        return []
    # Distance from c1.center to the chord line along the centre axis.
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h2 = r1 * r1 - a * a
    axis = (c2.center - c1.center) / d
    base = c1.center + axis * a
    if h2 <= EPS:
        return [base]
    h = math.sqrt(h2)
    offset = axis.perp() * h
    return [base + offset, base - offset]


def line_circle_intersections(a, b, circle: Circle) -> List[Point]:
    """Intersections of the infinite line through a, b with a circle."""
    a, b = as_point(a), as_point(b)
    direction = b - a
    if direction.norm2() == 0.0:
        return [a] if circle.contains(a) and \
            abs(a.dist(circle.center) - circle.radius) <= 1e-7 else []
    # Solve |a + t*direction - centre|^2 = r^2 (quadratic in t).
    f = a - circle.center
    qa = direction.dot(direction)
    qb = 2.0 * f.dot(direction)
    qc = f.dot(f) - circle.radius * circle.radius
    disc = qb * qb - 4.0 * qa * qc
    if disc < -EPS:
        return []
    if disc <= EPS:
        return [a + direction * (-qb / (2.0 * qa))]
    root = math.sqrt(disc)
    return [a + direction * ((-qb + root) / (2.0 * qa)),
            a + direction * ((-qb - root) / (2.0 * qa))]


def segment_circle_intersections(a, b, circle: Circle) -> List[Point]:
    """Intersections of the closed segment a-b with a circle."""
    a, b = as_point(a), as_point(b)
    return [p for p in line_circle_intersections(a, b, circle)
            if on_segment(p, a, b)]


# ---------------------------------------------------------------------------
# Delaunay triangulation (Bowyer-Watson) and Voronoi diagram
# ---------------------------------------------------------------------------

def _incircle(a: Point, b: Point, c: Point, d: Point) -> float:
    """Signed in-circle determinant.

    Positive iff d lies strictly inside the circumcircle of triangle
    a-b-c, assuming a-b-c is counter-clockwise (the sign flips for CW).
    """
    ax, ay = a.x - d.x, a.y - d.y
    bx, by = b.x - d.x, b.y - d.y
    cx, cy = c.x - d.x, c.y - d.y
    return ((ax * ax + ay * ay) * (bx * cy - cx * by)
            - (bx * bx + by * by) * (ax * cy - cx * ay)
            + (cx * cx + cy * cy) * (ax * by - bx * ay))


def _ccw_triangle(i: int, j: int, k: int,
                  pts: List[Point]) -> Tuple[int, int, int]:
    if cross_value(pts[i], pts[j], pts[k]) < 0:
        return (i, k, j)
    return (i, j, k)


def _triangulate_simple_polygon(poly: List[int],
                                pts: List[Point]) -> List[Tuple[int, int, int]]:
    """Ear-clipping triangulation of a simple polygon (vertex indices).

    O(m^2); only used to fill the small holes that a finite supertriangle
    can leave along the convex hull (see delaunay_triangulation).
    """
    idx = list(poly)
    if len(idx) < 3:
        return []
    signed = sum(cross_value(pts[0], pts[idx[i]], pts[idx[(i + 1) % len(idx)]])
                 for i in range(len(idx)))
    if signed < 0:
        idx.reverse()
    triangles: List[Tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3:
        guard += 1
        if guard > 100 * len(poly) * len(poly):  # pragma: no cover
            break
        clipped = False
        for pos in range(len(idx)):
            prev_i = idx[pos - 1]
            cur_i = idx[pos]
            next_i = idx[(pos + 1) % len(idx)]
            a, b, c = pts[prev_i], pts[cur_i], pts[next_i]
            if cross_value(a, b, c) <= EPS:
                continue  # reflex or collinear tip: not an ear
            # Ear must contain no other polygon vertex.
            contains = False
            for other in idx:
                if other in (prev_i, cur_i, next_i):
                    continue
                p = pts[other]
                if (cross_value(a, b, p) > EPS and
                        cross_value(b, c, p) > EPS and
                        cross_value(c, a, p) > EPS):
                    contains = True
                    break
            if contains:
                continue
            triangles.append((prev_i, cur_i, next_i))
            del idx[pos]
            clipped = True
            break
        if not clipped:
            # Only collinear tips remain: drop one and continue.
            for pos in range(len(idx)):
                a = pts[idx[pos - 1]]
                b = pts[idx[pos]]
                c = pts[idx[(pos + 1) % len(idx)]]
                if abs(cross_value(a, b, c)) <= EPS:
                    del idx[pos]
                    clipped = True
                    break
            if not clipped:  # pragma: no cover - non-simple polygon
                break
    if len(idx) == 3 and abs(cross_value(pts[idx[0]], pts[idx[1]],
                                         pts[idx[2]])) > EPS:
        triangles.append(_ccw_triangle(idx[0], idx[1], idx[2], pts))
    return triangles


def _lawson_flips(triangles: List[Tuple[int, int, int]],
                  pts: List[Point]) -> List[Tuple[int, int, int]]:
    """Flip interior edges until every edge is locally Delaunay.

    An edge shared by two triangles is illegal when the opposite vertex
    of one triangle lies inside the circumcircle of the other; flipping
    it (in a convex quadrilateral) strictly improves the triangulation,
    so the process terminates at the Delaunay triangulation.
    """
    tris = [_ccw_triangle(a, b, c, pts) for a, b, c in triangles]
    for _ in range(100000):
        edge_map = {}
        for ti, (a, b, c) in enumerate(tris):
            for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
                edge_map.setdefault((min(u, v), max(u, v)), []).append(
                    (ti, opp))
        flipped = False
        for (u, v), sharing in edge_map.items():
            if len(sharing) != 2:
                continue
            (t1, a), (t2, b) = sharing
            tri = tris[t1]
            # Is b inside the circumcircle of tri (stored CCW)?
            if _incircle(pts[tri[0]], pts[tri[1]], pts[tri[2]],
                         pts[b]) <= EPS:
                continue
            # Flip is only valid for a convex quadrilateral: u and v
            # must lie on opposite sides of the new diagonal a-b.
            if cross_value(pts[a], pts[b], pts[u]) * \
                    cross_value(pts[a], pts[b], pts[v]) >= -EPS:
                continue
            new_tris = [_ccw_triangle(a, b, u, pts),
                        _ccw_triangle(b, a, v, pts)]
            if any(abs(cross_value(pts[x], pts[y], pts[z])) <= EPS
                   for x, y, z in new_tris):
                continue
            tris = [t for i, t in enumerate(tris) if i not in (t1, t2)]
            tris.extend(new_tris)
            flipped = True
            break
        if not flipped:
            break
    return tris


def _fill_hull_holes(triangles: List[Tuple[int, int, int]],
                     pts: List[Point]) -> List[Tuple[int, int, int]]:
    """Fill gaps between the triangulation boundary and the convex hull.

    A finite supertriangle can swallow a skinny hull triangle whose
    circumcircle is huge enough to contain a supertriangle vertex.
    The missing region is a simple polygon bounded by a hull chain and
    a chain of the triangulation boundary; ear-clip it, then let
    Lawson flips restore the Delaunay property.
    """
    if not triangles:
        return triangles
    hull_pts = convex_hull_andrew(pts)
    if len(hull_pts) < 3:
        return triangles
    index_of = {p: i for i, p in enumerate(pts)}
    hull = [index_of[p] for p in hull_pts]

    directed = set()
    undirected_count = {}
    for a, b, c in triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            directed.add((u, v))
            key = (min(u, v), max(u, v))
            undirected_count[key] = undirected_count.get(key, 0) + 1
    boundary = [e for e in directed
                if undirected_count[(min(e), max(e))] == 1]
    boundary_set = set(boundary)
    adjacency = {}
    for u, v in boundary:
        adjacency.setdefault(u, []).append(v)

    def boundary_path(start: int, goal: int) -> Optional[List[int]]:
        # DFS along directed boundary edges.
        stack = [(start, [start])]
        seen = {start}
        while stack:
            node, path = stack.pop()
            if node == goal and len(path) > 1:
                return path
            for nxt in adjacency.get(node, []):
                if nxt not in seen or nxt == goal:
                    seen.add(nxt)
                    stack.append((nxt, path + [nxt]))
        return None

    m = len(hull)
    hull_edges = [(hull[i], hull[(i + 1) % m]) for i in range(m)]
    if all(e not in boundary_set for e in hull_edges):
        return triangles  # nothing to anchor to; caller retries bigger
    # Rotate so scanning starts just after a present hull edge.
    start_at = next(i for i, e in enumerate(hull_edges)
                    if e in boundary_set)
    order = [(start_at + 1 + t) % m for t in range(m)]
    result = list(triangles)
    chain: List[int] = []
    for pos in order:
        u, v = hull_edges[pos]
        if (u, v) in boundary_set:
            if chain:
                chain.append(u)
                path = boundary_path(chain[0], chain[-1])
                if path is not None and len(path) >= 2:
                    hole = chain + list(reversed(path[1:-1]))
                    result.extend(_triangulate_simple_polygon(hole, pts))
                chain = []
        else:
            if not chain:
                chain = [u]
    if chain:  # pragma: no cover - rotation prevents a trailing chain
        chain.append(hull_edges[order[-1]][1])
        path = boundary_path(chain[0], chain[-1])
        if path is not None and len(path) >= 2:
            hole = chain + list(reversed(path[1:-1]))
            result.extend(_triangulate_simple_polygon(hole, pts))
    return result


def _bowyer_watson(pts: List[Point],
                   delta_factor: float) -> List[Tuple[int, int, int]]:
    """One Bowyer-Watson pass with a supertriangle of the given scale."""
    lo, hi = bounding_box(pts)
    centre = midpoint(lo, hi)
    delta = max(hi.x - lo.x, hi.y - lo.y, 1.0) * delta_factor
    work = pts + [Point(centre.x - delta, centre.y - delta),
                  Point(centre.x, centre.y + delta),
                  Point(centre.x + delta, centre.y - delta)]
    n = len(pts)
    triangles: List[Tuple[int, int, int]] = [
        _ccw_triangle(n, n + 1, n + 2, work)]

    for pi in range(n):
        p = work[pi]
        bad = []
        for tri in triangles:
            a, b, c = work[tri[0]], work[tri[1]], work[tri[2]]
            if cross_value(a, b, c) < 0:
                a, b = b, a
            if _incircle(a, b, c, p) > EPS:
                bad.append(tri)
        # Cavity boundary = edges used by exactly one bad triangle.
        edge_count = {}
        for tri in bad:
            for e in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = (min(e), max(e))
                edge_count[key] = edge_count.get(key, 0) + 1
        bad_set = set(bad)
        triangles = [t for t in triangles if t not in bad_set]
        for (u, v), count in edge_count.items():
            if count == 1:
                triangles.append((u, v, pi))

    result: List[Tuple[int, int, int]] = []
    for tri in triangles:
        if any(v >= n for v in tri):
            continue
        a, b, c = work[tri[0]], work[tri[1]], work[tri[2]]
        if abs(cross_value(a, b, c)) <= EPS:
            continue  # degenerate sliver from a collinear insertion
        result.append(_ccw_triangle(tri[0], tri[1], tri[2], work))
    return result


def delaunay_triangulation(points: Sequence) -> List[Tuple[int, int, int]]:
    """Delaunay triangulation by Bowyer-Watson insertion.

    Returns triangles as triples of indices into the input sequence
    (duplicate input points keep only their first index).  Every
    triangle's circumcircle is empty of other input points -- the
    defining Delaunay property, checked directly in the tests.

    Algorithm: start from a supertriangle containing all points; insert
    points one at a time, deleting every triangle whose circumcircle
    contains the new point (the "cavity" is star-shaped around it) and
    re-triangulating the cavity boundary against the point.  Finally
    discard triangles touching supertriangle vertices.

    A finite supertriangle can swallow a very skinny hull triangle
    (huge circumcircle reaching a supertriangle vertex), leaving a
    hole along the hull.  Holes are detected against the convex hull,
    filled by ear clipping, and Lawson edge flips then restore the
    Delaunay property; if coverage still fails, the pass is retried
    with a larger supertriangle.

    Complexity: each insertion scans all current triangles, so O(n^2)
    worst case (there are O(n) triangles).  Cocircular degeneracies
    are resolved by a strict in-circle test, yielding some valid
    Delaunay triangulation.  Fewer than 3 distinct points, or
    all-collinear points, yield an empty list.
    """
    raw = as_points(points)
    first_index = {}
    pts: List[Point] = []
    for i, p in enumerate(raw):
        if p not in first_index:
            first_index[p] = i
            pts.append(p)
    if len(pts) < 3:
        return []
    if all(orientation(pts[0], pts[-1], p) == 0 for p in pts):
        return []

    hull_area = polygon_area(convex_hull_andrew(pts))
    best: List[Tuple[int, int, int]] = []
    for delta_factor in (100.0, 10000.0, 1000000.0):
        triangles = _bowyer_watson(pts, delta_factor)
        filled = _fill_hull_holes(triangles, pts)
        if len(filled) != len(triangles):
            # Only the ear-clipped fill can be non-Delaunay; the raw
            # Bowyer-Watson output already satisfies the empty-circle
            # property, so flips are needed only after a fill.
            filled = _lawson_flips(filled, pts)
        triangles = filled
        covered = sum(abs(polygon_signed_area([pts[a], pts[b], pts[c]]))
                      for a, b, c in triangles)
        if len(triangles) > len(best):
            best = triangles
        if hull_area == 0 or abs(covered - hull_area) <= 1e-7 * max(1.0, hull_area):
            best = triangles
            break
    return [tuple(first_index[pts[v]] for v in tri) for tri in best]


def voronoi_edges(points: Sequence,
                  triangles: Optional[Sequence] = None) -> dict:
    """Voronoi diagram derived from the Delaunay triangulation.

    Duality: each Delaunay triangle maps to a Voronoi vertex (its
    circumcentre); two triangles sharing an edge give a Voronoi edge
    between their circumcentres; a hull (boundary) Delaunay edge gives
    an unbounded Voronoi ray starting at the adjacent circumcentre,
    pointing perpendicular to the edge, away from the triangle.

    Returns a dict with:
      ``vertices`` -- circumcentre per triangle (same order as input),
      ``edges``    -- [(Point, Point)] finite Voronoi edges,
      ``rays``     -- [(origin Point, unit direction Point)].
    """
    pts = as_points(points)
    if triangles is None:
        triangles = delaunay_triangulation(pts)
    vertices: List[Point] = []
    for tri in triangles:
        centre = circumcenter(pts[tri[0]], pts[tri[1]], pts[tri[2]])
        vertices.append(centre if centre is not None else Point(0.0, 0.0))

    edge_to_tris = {}
    for ti, tri in enumerate(triangles):
        for e in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (min(e), max(e))
            edge_to_tris.setdefault(key, []).append(ti)

    edges: List[Tuple[Point, Point]] = []
    rays: List[Tuple[Point, Point]] = []
    for (u, v), tris in edge_to_tris.items():
        if len(tris) == 2:
            edges.append((vertices[tris[0]], vertices[tris[1]]))
        elif len(tris) == 1:
            ti = tris[0]
            third = next(w for w in triangles[ti] if w not in (u, v))
            edge_vec = pts[v] - pts[u]
            direction = edge_vec.perp().unit()
            # Point away from the triangle interior.
            if direction.dot(pts[third] - pts[u]) > 0:
                direction = -direction
            rays.append((vertices[ti], direction))
    return {"vertices": vertices, "edges": edges, "rays": rays}


# ---------------------------------------------------------------------------
# Smallest enclosing circle (Welzl)
# ---------------------------------------------------------------------------

def _trivial_circle(boundary: List[Point]) -> Circle:
    """Smallest circle with the (<= 3) boundary points on/inside it."""
    if not boundary:
        return Circle(Point(0.0, 0.0), -1.0)  # empty circle sentinel
    if len(boundary) == 1:
        return Circle(boundary[0], 0.0)
    if len(boundary) == 2:
        return circle_from_2_points(boundary[0], boundary[1])
    a, b, c = boundary
    # If the triangle is right/obtuse, the longest side's diameter
    # circle already contains the third point and is smaller.
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        circ = circle_from_2_points(p, q)
        if circ.contains(r, eps=1e-9):
            return circ
    circ = circumcircle(a, b, c)
    if circ is None:  # collinear: widest pair wins
        pairs = [circle_from_2_points(a, b), circle_from_2_points(b, c),
                 circle_from_2_points(a, c)]
        return max(pairs, key=lambda cc: cc.radius)
    return circ


def welzl_recursive(points: Sequence, seed: int = 0) -> Circle:
    """Welzl's randomised recursive smallest enclosing circle.

    Expected O(n) time after shuffling; recursion depth is O(n), so
    prefer :func:`smallest_enclosing_circle` for large inputs.  The
    recursion maintains the invariant that the answer is determined by
    at most 3 boundary points.
    """
    pts = as_points(points)
    if not pts:
        raise ValueError("smallest enclosing circle of empty set")
    random.Random(seed).shuffle(pts)

    def rec(remaining: List[Point], boundary: List[Point]) -> Circle:
        if not remaining or len(boundary) == 3:
            return _trivial_circle(boundary)
        p = remaining[-1]
        circle = rec(remaining[:-1], boundary)
        if circle.radius >= 0 and circle.contains(p, eps=1e-9):
            return circle
        return rec(remaining[:-1], boundary + [p])

    return rec(pts, [])


def smallest_enclosing_circle(points: Sequence, seed: int = 0) -> Circle:
    """Smallest enclosing circle, incremental (Welzl-equivalent) form.

    Points are shuffled (seeded) and inserted one by one.  Whenever a
    point falls outside the current circle it must lie on the boundary
    of the new optimum, which restarts a constrained subproblem with
    that point fixed -- the same boundary invariant as Welzl's
    recursion, unrolled into loops.  Expected O(n) time, O(n^3) worst
    case, O(n) extra space.  The result is uniquely determined by 2 or
    3 of the input points (checked against a brute-force candidate
    enumeration in the tests).
    """
    pts = as_points(points)
    if not pts:
        raise ValueError("smallest enclosing circle of empty set")
    random.Random(seed).shuffle(pts)
    circle = Circle(pts[0], 0.0)
    for i in range(1, len(pts)):
        if circle.contains(pts[i], eps=1e-9):
            continue
        circle = Circle(pts[i], 0.0)
        for j in range(i):
            if circle.contains(pts[j], eps=1e-9):
                continue
            circle = circle_from_2_points(pts[i], pts[j])
            for k in range(j):
                if circle.contains(pts[k], eps=1e-9):
                    continue
                circle = _trivial_circle([pts[i], pts[j], pts[k]])
    return circle
