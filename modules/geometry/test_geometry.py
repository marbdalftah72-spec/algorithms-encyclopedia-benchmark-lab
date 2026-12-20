"""Property tests for the geometry module, checked against brute force.

Run with either:
    python3 -m unittest test_geometry -v
    python3 test_geometry.py

Every randomised test uses fixed seeds, so failures are reproducible.
Oracles are deliberately naive O(n^2)/O(n^3) implementations written
independently of the fast algorithms where practical.
"""

import math
import random
import unittest

import geometry as g


def random_points(rng, n, scale=10.0):
    return [(rng.random() * scale, rng.random() * scale) for _ in range(n)]


def brute_hull_vertices(points):
    """O(n^3) oracle: p is a hull vertex iff some directed line through
    p and another point has every point on one side, and p is extreme."""
    pts = sorted(set(g.as_points(points)))
    if len(pts) <= 2:
        return set(pts)
    hull = set()
    for i, a in enumerate(pts):
        for j, b in enumerate(pts):
            if i == j:
                continue
            crosses = [g.cross_value(a, b, p) for p in pts]
            if all(c >= -1e-9 for c in crosses) or \
                    all(c <= 1e-9 for c in crosses):
                # Edge a-b is a supporting line; keep only its extreme
                # endpoints so collinear edge-interior points are excluded.
                on_line = [p for p, c in zip(pts, crosses) if abs(c) <= 1e-9]
                hull.add(min(on_line))
                hull.add(max(on_line))
    return hull


def brute_width(points):
    """Minimum width by trying every hull-edge normal, O(h^2)."""
    hull = g.convex_hull_andrew(points)
    if len(hull) < 3:
        return 0.0
    best = math.inf
    for i in range(len(hull)):
        edge = hull[(i + 1) % len(hull)] - hull[i]
        normal = edge.perp().unit()
        projections = [p.dot(normal) for p in hull]
        best = min(best, max(projections) - min(projections))
    return best


def brute_smallest_circle_radius(points):
    """Optimum is defined by 2 or 3 points: enumerate all candidates."""
    pts = g.as_points(points)
    candidates = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            candidates.append(g.circle_from_2_points(pts[i], pts[j]))
            for k in range(j + 1, len(pts)):
                c = g.circumcircle(pts[i], pts[j], pts[k])
                if c is not None:
                    candidates.append(c)
    valid = [c for c in candidates
             if all(c.contains(p, eps=1e-7) for p in pts)]
    return min(c.radius for c in valid)


def winding_point_in_polygon(point, polygon):
    """Independent oracle: winding-number algorithm."""
    p = g.as_point(point)
    pts = g.as_points(polygon)
    winding = 0
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        if a.y <= p.y:
            if b.y > p.y and g.cross_value(a, b, p) > 0:
                winding += 1
        else:
            if b.y <= p.y and g.cross_value(a, b, p) < 0:
                winding -= 1
    return winding != 0


class TestVectorsAndPredicates(unittest.TestCase):
    def test_point_arithmetic(self):
        a, b = g.Point(1, 2), g.Point(3, -1)
        self.assertEqual(a + b, g.Point(4, 1))
        self.assertEqual(a - b, g.Point(-2, 3))
        self.assertEqual(a * 2, g.Point(2, 4))
        self.assertEqual(2 * a, g.Point(2, 4))
        self.assertEqual(a.dot(b), 1)
        self.assertEqual(a.cross(b), -7)
        self.assertAlmostEqual(g.Point(3, 4).norm(), 5.0)
        self.assertEqual(g.Point(1, 0).perp(), g.Point(0, 1))

    def test_orientation(self):
        self.assertEqual(g.orientation((0, 0), (1, 0), (0, 1)), 1)
        self.assertEqual(g.orientation((0, 0), (0, 1), (1, 0)), -1)
        self.assertEqual(g.orientation((0, 0), (1, 1), (2, 2)), 0)

    def test_segment_intersection_cases(self):
        cases = [
            (((0, 0), (2, 2)), ((0, 2), (2, 0)), True),    # proper cross
            (((0, 0), (1, 1)), ((1, 1), (2, 0)), True),    # shared endpoint
            (((0, 0), (2, 0)), ((1, 0), (3, 0)), True),    # collinear overlap
            (((0, 0), (1, 0)), ((2, 0), (3, 0)), False),   # collinear disjoint
            (((0, 0), (2, 0)), ((0, 1), (2, 1)), False),   # parallel
            (((0, 0), (2, 0)), ((1, 0), (1, 2)), True),    # T touch
            (((0, 0), (1, 0)), ((2, 1), (2, 2)), False),   # clear miss
        ]
        for s1, s2, expected in cases:
            self.assertEqual(g.segments_intersect(s1, s2), expected, (s1, s2))
            point = g.segment_intersection_point(s1, s2)
            self.assertEqual(point is not None, expected, (s1, s2))
            if point is not None:
                self.assertTrue(g.on_segment(point, *s1))
                self.assertTrue(g.on_segment(point, *s2))

    def test_segment_intersection_point_exact(self):
        p = g.segment_intersection_point(((0, 0), (2, 2)), ((0, 2), (2, 0)))
        self.assertEqual(p, g.Point(1, 1))
        overlap_mid = g.segment_intersection_point(
            ((0, 0), (4, 0)), ((2, 0), (6, 0)))
        self.assertEqual(overlap_mid, g.Point(3, 0))

    def test_point_segment_distance(self):
        self.assertAlmostEqual(
            g.point_segment_distance((1, 1), (0, 0), (2, 0)), 1.0)
        self.assertAlmostEqual(
            g.point_segment_distance((3, 0), (0, 0), (2, 0)), 1.0)


class TestConvexHull(unittest.TestCase):
    def test_known_square_with_interior_point(self):
        pts = [(0, 0), (2, 0), (2, 2), (0, 2), (1, 1)]
        expected = {(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)}
        for algo in ("andrew", "graham", "jarvis"):
            self.assertEqual(set(g.convex_hull(pts, algo)), expected, algo)

    def test_degenerate_inputs(self):
        for algo in ("andrew", "graham", "jarvis"):
            self.assertEqual(g.convex_hull([], algo), [])
            self.assertEqual(g.convex_hull([(1, 1)], algo), [g.Point(1, 1)])
            self.assertEqual(len(g.convex_hull([(0, 0), (1, 0)], algo)), 2)
            collinear = [(0, 0), (1, 0), (2, 0), (3, 0)]
            self.assertEqual(set(g.convex_hull(collinear, algo)),
                             {(0.0, 0.0), (3.0, 0.0)}, algo)
            with_collinear = g.convex_hull(collinear, algo,
                                           include_collinear=True)
            self.assertEqual(len(with_collinear), 4, algo)

    def test_include_collinear_edge_points(self):
        pts = [(0, 0), (1, 0), (2, 0), (2, 1), (0, 1)]
        for algo in ("andrew", "graham", "jarvis"):
            hull = g.convex_hull(pts, algo, include_collinear=True)
            self.assertEqual(len(hull), 5, (algo, hull))
            self.assertIn(g.Point(1, 0), hull)

    def test_property_against_brute_force(self):
        rng = random.Random(42)
        for _ in range(120):
            pts = random_points(rng, rng.randint(0, 30))
            expected = brute_hull_vertices(pts)
            for algo in ("andrew", "graham", "jarvis"):
                hull = g.convex_hull(pts, algo)
                self.assertEqual(set(hull), expected, (algo, pts))
                if len(hull) >= 3:
                    # CCW winding and every input point inside/on hull.
                    self.assertGreater(g.polygon_signed_area(hull), 0)
                    for p in pts:
                        self.assertTrue(g.point_in_polygon(p, hull))

    def test_property_integer_grid(self):
        # Heavy collinearity / cocircularity stress.
        pts = [(i, j) for i in range(5) for j in range(5)]
        for algo in ("andrew", "graham", "jarvis"):
            self.assertEqual(set(g.convex_hull(pts, algo)),
                             {(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)})


class TestClosestPair(unittest.TestCase):
    def test_known(self):
        d, p, q = g.closest_pair([(0, 0), (3, 4), (1, 1), (10, 10)])
        self.assertAlmostEqual(d, math.sqrt(2))
        self.assertEqual({p, q}, {g.Point(0, 0), g.Point(1, 1)})

    def test_duplicates_give_zero(self):
        d, p, q = g.closest_pair([(1, 1), (5, 5), (1, 1)])
        self.assertEqual(d, 0.0)
        self.assertEqual(p, q)

    def test_property_against_brute_force(self):
        rng = random.Random(7)
        for _ in range(150):
            pts = random_points(rng, rng.randint(2, 60))
            fast = g.closest_pair(pts)
            slow = g.closest_pair_bruteforce(pts)
            self.assertAlmostEqual(fast[0], slow[0], places=9)
            self.assertAlmostEqual(fast[1].dist(fast[2]), fast[0], places=9)

    def test_property_clustered_and_grid(self):
        rng = random.Random(8)
        pts = [(rng.gauss(0, 0.01), rng.gauss(0, 0.01)) for _ in range(80)]
        pts += random_points(rng, 80, scale=100)
        self.assertAlmostEqual(g.closest_pair(pts)[0],
                               g.closest_pair_bruteforce(pts)[0], places=9)
        grid = [(i, j) for i in range(10) for j in range(10)]
        self.assertAlmostEqual(g.closest_pair(grid)[0], 1.0)


class TestPolygon(unittest.TestCase):
    SQUARE = [(0, 0), (4, 0), (4, 3), (0, 3)]

    def test_area_centroid_perimeter(self):
        self.assertAlmostEqual(g.polygon_area(self.SQUARE), 12.0)
        self.assertAlmostEqual(g.polygon_signed_area(self.SQUARE), 12.0)
        self.assertAlmostEqual(
            g.polygon_signed_area(list(reversed(self.SQUARE))), -12.0)
        self.assertEqual(g.polygon_centroid(self.SQUARE), g.Point(2, 1.5))
        self.assertAlmostEqual(g.polygon_perimeter(self.SQUARE), 14.0)
        triangle = [(0, 0), (6, 0), (0, 3)]
        self.assertAlmostEqual(g.polygon_area(triangle), 9.0)
        centroid = g.polygon_centroid(triangle)
        self.assertAlmostEqual(centroid.x, 2.0)
        self.assertAlmostEqual(centroid.y, 1.0)

    def test_point_in_polygon_classify(self):
        self.assertEqual(g.point_in_polygon_classify((2, 1), self.SQUARE),
                         "inside")
        self.assertEqual(g.point_in_polygon_classify((5, 1), self.SQUARE),
                         "outside")
        self.assertEqual(g.point_in_polygon_classify((4, 1), self.SQUARE),
                         "boundary")
        self.assertEqual(g.point_in_polygon_classify((0, 0), self.SQUARE),
                         "boundary")
        self.assertTrue(g.point_in_polygon((4, 1), self.SQUARE))
        self.assertFalse(g.point_in_polygon((4, 1), self.SQUARE,
                                            include_boundary=False))

    def test_property_against_winding_oracle(self):
        rng = random.Random(11)
        # Star-shaped random polygon: vertices sorted by polar angle.
        centre = g.Point(5, 5)
        raw = random_points(rng, 25)
        polygon = sorted(raw, key=lambda p: math.atan2(p[1] - 5, p[0] - 5))
        for _ in range(500):
            q = (rng.random() * 10, rng.random() * 10)
            if g.point_in_polygon_classify(q, polygon) == "boundary":
                continue
            self.assertEqual(g.point_in_polygon(q, polygon),
                             winding_point_in_polygon(q, polygon), q)
        self.assertIsNotNone(centre)

    def test_convexity(self):
        self.assertTrue(g.polygon_is_convex(self.SQUARE))
        arrow = [(0, 0), (3, 0), (3, 3), (1.5, 1), (0, 3)]
        self.assertFalse(g.polygon_is_convex(arrow))


class TestRotatingCalipers(unittest.TestCase):
    def test_diameter_known(self):
        d, p, q = g.diameter([(0, 0), (4, 0), (4, 3), (0, 3), (2, 1)])
        self.assertAlmostEqual(d, 5.0)
        self.assertAlmostEqual(p.dist(q), 5.0)

    def test_width_known(self):
        width, direction = g.polygon_width([(0, 0), (4, 0), (4, 3), (0, 3)])
        self.assertAlmostEqual(width, 3.0)
        self.assertAlmostEqual(direction.norm(), 1.0)
        # Equilateral triangle: width = altitude.
        tri = [(0, 0), (2, 0), (1, math.sqrt(3))]
        self.assertAlmostEqual(g.polygon_width(tri)[0], math.sqrt(3))

    def test_property_diameter_and_width(self):
        rng = random.Random(13)
        for _ in range(120):
            pts = random_points(rng, rng.randint(2, 50))
            self.assertAlmostEqual(g.diameter(pts)[0],
                                   g.diameter_bruteforce(pts)[0], places=9)
            if len(g.convex_hull_andrew(pts)) >= 3:
                self.assertAlmostEqual(g.polygon_width(pts)[0],
                                       brute_width(pts), places=9)

    def test_minimum_area_rectangle(self):
        area, corners = g.minimum_area_rectangle(
            [(0, 0), (4, 0), (4, 3), (0, 3), (2, 1)])
        self.assertAlmostEqual(area, 12.0)
        self.assertEqual(len(corners), 4)


class TestSweepLine(unittest.TestCase):
    def test_known_crossings(self):
        segs = [((0, 0), (2, 2)), ((0, 2), (2, 0)), ((5, 5), (6, 6))]
        result = g.sweep_line_segment_intersections(segs)
        self.assertEqual([(i, j) for i, j, _ in result], [(0, 1)])
        self.assertEqual(result[0][2], g.Point(1, 1))

    def test_property_against_brute_force(self):
        rng = random.Random(17)
        for _ in range(120):
            segs = [((rng.random() * 10, rng.random() * 10),
                     (rng.random() * 10, rng.random() * 10))
                    for _ in range(rng.randint(0, 25))]
            sweep = g.sweep_line_segment_intersections(segs)
            brute = g.segment_intersections_bruteforce(segs)
            self.assertEqual([(i, j) for i, j, _ in sweep],
                             [(i, j) for i, j, _ in brute])
            for (_, _, p), (_, _, q) in zip(sweep, brute):
                self.assertAlmostEqual(p.x, q.x, places=9)
                self.assertAlmostEqual(p.y, q.y, places=9)

    def test_property_axis_aligned_degeneracies(self):
        rng = random.Random(18)
        for _ in range(80):
            segs = []
            for _ in range(20):
                x1, y1 = rng.randint(0, 4), rng.randint(0, 4)
                x2, y2 = rng.randint(0, 4), rng.randint(0, 4)
                segs.append(((x1, y1), (x2, y2)))  # verticals/collinear galore
            sweep = [(i, j) for i, j, _ in
                     g.sweep_line_segment_intersections(segs)]
            brute = [(i, j) for i, j, _ in
                     g.segment_intersections_bruteforce(segs)]
            self.assertEqual(sweep, brute)


class TestKDTree(unittest.TestCase):
    def test_property_nearest_k_and_radius(self):
        rng = random.Random(19)
        for _ in range(60):
            pts = random_points(rng, rng.randint(1, 80))
            tree = g.KDTree(pts)
            self.assertEqual(len(tree), len(pts))
            for _ in range(10):
                q = (rng.random() * 10, rng.random() * 10)
                brute = sorted(
                    ((g.as_point(q).dist(g.as_point(p)), i)
                     for i, p in enumerate(pts)))
                d, p, idx = tree.nearest(q)
                self.assertAlmostEqual(d, brute[0][0], places=9)
                self.assertEqual(g.as_point(pts[idx]), p)
                k = min(5, len(pts))
                knn = tree.k_nearest(q, k)
                self.assertEqual(len(knn), k)
                for (kd, _, _), (bd, _) in zip(knn, brute):
                    self.assertAlmostEqual(kd, bd, places=9)
                radius = 2.5
                found = tree.radius_search(q, radius)
                expected = [bd for bd, _ in brute if bd <= radius + 1e-9]
                self.assertEqual(len(found), len(expected))
                for (fd, _, _), bd in zip(found, expected):
                    self.assertAlmostEqual(fd, bd, places=9)

    def test_empty_and_single(self):
        with self.assertRaises(ValueError):
            g.KDTree([]).nearest((0, 0))
        d, p, idx = g.KDTree([(3, 4)]).nearest((0, 0))
        self.assertEqual((d, p, idx), (5.0, g.Point(3, 4), 0))


class TestDelaunayVoronoi(unittest.TestCase):
    def test_single_triangle(self):
        tris = g.delaunay_triangulation([(0, 0), (4, 0), (0, 3)])
        self.assertEqual(len(tris), 1)
        self.assertEqual(set(tris[0]), {0, 1, 2})

    def test_degenerate_inputs(self):
        self.assertEqual(g.delaunay_triangulation([]), [])
        self.assertEqual(g.delaunay_triangulation([(0, 0), (1, 1)]), [])
        self.assertEqual(
            g.delaunay_triangulation([(0, 0), (1, 0), (2, 0), (3, 0)]), [])

    def test_property_empty_circumcircle_and_coverage(self):
        rng = random.Random(23)
        for _ in range(60):
            pts = random_points(rng, rng.randint(3, 40))
            P = g.as_points(pts)
            tris = g.delaunay_triangulation(pts)
            hull = g.convex_hull_andrew(pts)
            # Triangle areas tile the convex hull exactly.
            tri_area = sum(
                abs(g.polygon_signed_area([P[a], P[b], P[c]]))
                for a, b, c in tris)
            self.assertAlmostEqual(tri_area, g.polygon_area(hull), places=6)
            # Euler relation: T = 2n - 2 - h for a triangulation.
            if len(hull) >= 3:
                self.assertEqual(len(tris),
                                 2 * len(set(P)) - 2 - len(hull))
            # Defining property: no point strictly inside a circumcircle.
            for a, b, c in tris:
                circle = g.circumcircle(P[a], P[b], P[c])
                for i, p in enumerate(P):
                    if i not in (a, b, c):
                        self.assertGreaterEqual(
                            p.dist(circle.center), circle.radius - 1e-6)

    def test_grid_triangulation_count(self):
        grid = [(i, j) for i in range(4) for j in range(4)]
        self.assertEqual(len(g.delaunay_triangulation(grid)), 18)

    def test_voronoi_structure(self):
        rng = random.Random(29)
        pts = random_points(rng, 30)
        tris = g.delaunay_triangulation(pts)
        vor = g.voronoi_edges(pts, tris)
        self.assertEqual(len(vor["vertices"]), len(tris))
        hull = g.convex_hull_andrew(pts)
        # One unbounded ray per hull edge.
        self.assertEqual(len(vor["rays"]), len(hull))
        for origin, direction in vor["rays"]:
            self.assertAlmostEqual(direction.norm(), 1.0, places=9)
        # Each Voronoi vertex is equidistant from its triangle's points.
        P = g.as_points(pts)
        for (a, b, c), centre in zip(tris, vor["vertices"]):
            da, db, dc = (centre.dist(P[a]), centre.dist(P[b]),
                          centre.dist(P[c]))
            self.assertAlmostEqual(da, db, places=7)
            self.assertAlmostEqual(db, dc, places=7)
        # Finite edges join circumcentres of adjacent triangles.
        self.assertGreater(len(vor["edges"]), 0)


class TestCircles(unittest.TestCase):
    def test_circle_circle(self):
        c1 = g.Circle(g.Point(0, 0), 5)
        two = g.circle_circle_intersections(c1, g.Circle(g.Point(8, 0), 5))
        self.assertEqual(len(two), 2)
        for p in two:
            self.assertAlmostEqual(p.dist(g.Point(0, 0)), 5.0)
            self.assertAlmostEqual(p.dist(g.Point(8, 0)), 5.0)
        tangent = g.circle_circle_intersections(
            c1, g.Circle(g.Point(10, 0), 5))
        self.assertEqual(tangent, [g.Point(5, 0)])
        self.assertEqual(g.circle_circle_intersections(
            c1, g.Circle(g.Point(20, 0), 5)), [])
        self.assertEqual(g.circle_circle_intersections(
            c1, g.Circle(g.Point(1, 0), 1)), [])  # one inside the other

    def test_line_and_segment_circle(self):
        circle = g.Circle(g.Point(0, 0), 5)
        pts = g.line_circle_intersections((-10, 3), (10, 3), circle)
        self.assertEqual(sorted(p.x for p in pts), [-4.0, 4.0])
        self.assertEqual(
            g.line_circle_intersections((-10, 6), (10, 6), circle), [])
        seg = g.segment_circle_intersections((0, 3), (10, 3), circle)
        self.assertEqual([p.x for p in seg], [4.0])

    def test_circumcircle(self):
        circle = g.circumcircle((0, 0), (4, 0), (0, 3))
        self.assertEqual(circle.center, g.Point(2, 1.5))
        self.assertAlmostEqual(circle.radius, 2.5)
        self.assertIsNone(g.circumcircle((0, 0), (1, 0), (2, 0)))


class TestSmallestEnclosingCircle(unittest.TestCase):
    def test_known_cases(self):
        c = g.smallest_enclosing_circle([(0, 0), (4, 0)])
        self.assertEqual((c.center, c.radius), (g.Point(2, 0), 2.0))
        c = g.smallest_enclosing_circle([(1, 1)])
        self.assertEqual(c.radius, 0.0)
        # Right triangle: hypotenuse is the diameter.
        c = g.smallest_enclosing_circle([(0, 0), (4, 0), (0, 3)])
        self.assertAlmostEqual(c.radius, 2.5)
        self.assertEqual(c.center, g.Point(2, 1.5))
        # Acute (equilateral) triangle: circumcircle.
        tri = [(0, 0), (2, 0), (1, math.sqrt(3))]
        c = g.smallest_enclosing_circle(tri)
        self.assertAlmostEqual(c.radius, 2 / math.sqrt(3), places=9)

    def test_property_against_candidate_enumeration(self):
        rng = random.Random(31)
        for _ in range(80):
            pts = random_points(rng, rng.randint(2, 14))
            circle = g.smallest_enclosing_circle(pts)
            for p in pts:
                self.assertTrue(circle.contains(p, eps=1e-7))
            self.assertAlmostEqual(
                circle.radius, brute_smallest_circle_radius(pts), places=7)
            recursive = g.welzl_recursive(pts)
            self.assertAlmostEqual(recursive.radius, circle.radius, places=7)

    def test_property_larger_sets_contained(self):
        rng = random.Random(37)
        for _ in range(30):
            pts = random_points(rng, 200, scale=100)
            circle = g.smallest_enclosing_circle(pts)
            self.assertTrue(all(circle.contains(p, eps=1e-7) for p in pts))
            # No smaller circle centred at the centroid-style guesses:
            # radius must be at least half the diameter (lower bound).
            self.assertGreaterEqual(
                circle.radius + 1e-9, g.diameter(pts)[0] / 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
