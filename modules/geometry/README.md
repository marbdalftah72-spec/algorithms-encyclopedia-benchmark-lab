# Computational Geometry (Algorithms Encyclopedia — Module 6/8)

Pure Python 3, standard library only, everything implemented from scratch.

## Files

| File | What it is |
|---|---|
| `geometry.py` | The library: all algorithms below. |
| `__init__.py` | Public re-exports. |
| `test_geometry.py` | Property tests vs brute-force oracles (38 tests, fixed seeds). |
| `bench.py` | 50,000-point hull / closest-pair benchmark vs naive baselines → `results.json`. |
| `visualizer.py` | Renders hull + Delaunay + Voronoi + closest pair → `visualizer.html` / `visualizer.svg`. |
| `results.json` | Output of the last `bench.py` run. |
| `visualizer.html`, `visualizer.svg` | Output of the last `visualizer.py` run. |

## Run

```bash
python3 -m unittest test_geometry -v   # property tests
python3 bench.py                       # writes results.json
python3 visualizer.py                  # writes visualizer.html/.svg
```

## Contents and complexity

`n` = points/segments, `h` = hull vertices, `k` = reported intersections.

| Topic | API | Complexity |
|---|---|---|
| Points / vectors | `Point`, `dot`, `cross`, `norm`, `dist`, `rotate`, `bounding_box` | O(1) / O(n) |
| Orientation predicate | `orientation`, `cross_value`, `on_segment` | O(1) |
| Segment intersection | `segments_intersect`, `segment_intersection_point`, `line_intersection` | O(1), incl. collinear overlap |
| Convex hull — Andrew monotone chain | `convex_hull_andrew` | O(n log n) |
| Convex hull — Graham scan | `convex_hull_graham` | O(n log n) |
| Convex hull — Jarvis march | `convex_hull_jarvis` | O(n·h), output-sensitive |
| Closest pair | `closest_pair` (divide & conquer) | O(n log n); oracle `closest_pair_bruteforce` O(n²) |
| Point in polygon | `point_in_polygon`, `point_in_polygon_classify` | O(n), boundary-aware ray casting |
| Polygon measures | `polygon_signed_area`, `polygon_area`, `polygon_centroid`, `polygon_perimeter`, `polygon_is_convex` | O(n) |
| Rotating calipers | `antipodal_pairs`, `diameter`, `polygon_width` | O(h) after hull |
| Minimum-area rectangle | `minimum_area_rectangle` | O(h²) reference version |
| Line sweep intersections | `sweep_line_segment_intersections` | O(n log n + c), see note below |
| KD-tree | `KDTree.nearest`, `.k_nearest`, `.radius_search` | build O(n log n); query O(log n) avg, O(n) worst |
| Delaunay triangulation | `delaunay_triangulation` (Bowyer–Watson) | O(n²) worst (naive cavity scan), O(n) triangles |
| Voronoi diagram | `voronoi_edges` | O(n) from Delaunay circumcentres |
| Circle intersections | `circle_circle_intersections`, `line_circle_intersections`, `segment_circle_intersections`, `circumcircle` | O(1) |
| Smallest enclosing circle | `smallest_enclosing_circle`, `welzl_recursive` | expected O(n) randomised (Welzl) |

## Design notes

- **Conventions.** Points may be `Point` or `(x, y)` tuples. Hulls are CCW
  from the lexicographically smallest point, first point not repeated;
  collinear edge points are excluded unless `include_collinear=True`.
  Polygons are vertex sequences without a repeated closing vertex.
- **Sweep line.** The sweep prunes segment pairs whose x-intervals are
  disjoint, so only `c` candidate pairs are ever tested. `c` is small for
  short segments but O(n²) when every segment spans the full width. A full
  Bentley–Ottmann sweep (active set ordered by y, neighbour tests only,
  intersection events) achieves O((n + k) log n) but needs delicate
  handling of vertical/collinear/concurrent degeneracies; this version
  handles those exactly and is verified pair-for-pair against brute force,
  including axis-aligned integer-grid stress tests.
- **Delaunay robustness.** A finite supertriangle can swallow a very skinny
  hull triangle whose circumcircle is huge enough to contain a
  supertriangle vertex, leaving a hole along the hull. Holes are detected
  against the convex hull, filled by ear clipping, and Lawson edge flips
  restore the Delaunay property; coverage is verified by area and the pass
  retries with a larger supertriangle if needed. (This bug was caught by
  the property tests: triangle areas must tile the hull and satisfy the
  Euler relation `T = 2n − 2 − h`.)
- **Voronoi duality.** Each Delaunay triangle maps to a Voronoi vertex (its
  circumcentre); shared Delaunay edges give finite Voronoi edges; hull
  edges give unbounded rays pointing away from the adjacent triangle.
- **Smallest enclosing circle.** Both Welzl's recursion and the equivalent
  incremental unrolling are provided; the optimum is always determined by
  2 or 3 boundary points, which the tests verify by enumerating all
  candidate circles from pairs/triples on small inputs.
- **Benchmark honesty.** Naive closest-pair / hull oracles are quadratic /
  cubic and cannot run on 50k points in pure Python, so `bench.py` measures
  them on subsets (2,000 / 200 points), verifies the fast algorithms agree
  with them there, and labels the 50k naive figures as extrapolations.

## Verification

Property tests compare against independent brute-force oracles:
hull vertex sets (O(n³) supporting-line oracle, all three algorithms),
closest pair and diameter (O(n²)), width (all edge normals), point-in-polygon
(winding-number oracle), sweep intersections (all pairs, incl. degeneracies),
KD-tree nearest/k-NN/radius (linear scan), Delaunay (empty-circumcircle
property + area tiling + Euler relation), Voronoi structure (ray count =
hull size, equidistance), and smallest enclosing circle (candidate
enumeration + Welzl recursion agreement).
