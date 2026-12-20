"""Visualizer: convex hull + Delaunay triangulation + Voronoi edges
+ closest pair, rendered as a self-contained SVG inside an HTML page.

Run:  python3 visualizer.py
Writes visualizer.html and visualizer.svg next to this file.
No external assets; open the HTML in any browser.
"""

import math
import os
import random

import geometry as g

WIDTH, HEIGHT = 960, 720
MARGIN = 50
SEED = 20261218
N_POINTS = 60


def build_scene(seed=SEED, n=N_POINTS):
    """Compute everything the picture shows, from the geometry module."""
    rng = random.Random(seed)
    points = [(rng.random(), rng.random()) for _ in range(n)]
    hull = g.convex_hull_andrew(points)
    triangles = g.delaunay_triangulation(points)
    voronoi = g.voronoi_edges(points, triangles)
    distance, cp, cq = g.closest_pair(points)
    diameter, dp, dq = g.diameter(points)
    circle = g.smallest_enclosing_circle(points)
    return {
        "points": [g.as_point(p) for p in points],
        "hull": hull,
        "triangles": triangles,
        "voronoi": voronoi,
        "closest": (distance, cp, cq),
        "diameter": (diameter, dp, dq),
        "enclosing_circle": circle,
    }


def _projector(points):
    """Map data coordinates to SVG pixels (y flipped), uniform scale."""
    lo, hi = g.bounding_box(points)
    span_x = max(hi.x - lo.x, 1e-9)
    span_y = max(hi.y - lo.y, 1e-9)
    scale = min((WIDTH - 2 * MARGIN) / span_x,
                (HEIGHT - 2 * MARGIN) / span_y)

    def project(p):
        x = MARGIN + (p.x - lo.x) * scale
        y = HEIGHT - MARGIN - (p.y - lo.y) * scale
        return x, y

    return project, scale


def render_svg(scene):
    points = scene["points"]
    project, scale = _projector(points)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
        f'height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'role="img" aria-label="Convex hull, Delaunay triangulation, '
        f'Voronoi edges and closest pair">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#0f172a"/>',
    ]

    def line(a, b, stroke, width, opacity=1.0, dash=None):
        x1, y1 = project(a)
        x2, y2 = project(b)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" '
            f'y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}" '
            f'opacity="{opacity}"{dash_attr}/>')

    def dot(p, r, fill, stroke="none"):
        x, y = project(p)
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" '
                     f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')

    # Smallest enclosing circle (Welzl), behind everything.
    circle = scene["enclosing_circle"]
    cx, cy = project(circle.center)
    parts.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" '
        f'r="{circle.radius * scale:.1f}" fill="none" stroke="#475569" '
        f'stroke-width="1.5" stroke-dasharray="6 5"/>')

    # Delaunay triangles.
    for a, b, c in scene["triangles"]:
        for u, v in ((a, b), (b, c), (c, a)):
            line(points[u], points[v], "#38bdf8", 1, opacity=0.55)

    # Voronoi finite edges and clipped rays.
    vor = scene["voronoi"]
    clip = 1.5  # ray length in data units (scene spans ~1)
    for a, b in vor["edges"]:
        line(a, b, "#f472b6", 1, opacity=0.5)
    for origin, direction in vor["rays"]:
        line(origin, origin + direction * clip, "#f472b6", 1,
             opacity=0.35, dash="4 4")

    # Convex hull polygon.
    hull = scene["hull"]
    hull_points = " ".join(
        f"{project(p)[0]:.1f},{project(p)[1]:.1f}" for p in hull)
    parts.append(
        f'<polygon points="{hull_points}" fill="#facc15" '
        f'fill-opacity="0.07" stroke="#facc15" stroke-width="2.5"/>')

    # Diameter (rotating calipers) and closest pair highlights.
    _, dp, dq = scene["diameter"]
    line(dp, dq, "#a78bfa", 2, opacity=0.9, dash="8 4")
    _, cp, cq = scene["closest"]
    line(cp, cq, "#4ade80", 3.5)

    # Points on top; hull vertices and closest pair emphasised.
    hull_set = set(hull)
    for p in points:
        if p in hull_set:
            dot(p, 5, "#facc15", stroke="#0f172a")
        else:
            dot(p, 3.5, "#e2e8f0")
    dot(cp, 7, "none", stroke="#4ade80")
    dot(cq, 7, "none", stroke="#4ade80")

    parts.append("</svg>")
    return "\n".join(parts)


def render_html(scene, svg):
    distance, _, _ = scene["closest"]
    diameter, _, _ = scene["diameter"]
    circle = scene["enclosing_circle"]
    legend = [
        ("#38bdf8", "Delaunay triangulation (Bowyer-Watson)"),
        ("#f472b6", "Voronoi edges / rays (Delaunay circumcentres)"),
        ("#facc15", "Convex hull (Andrew monotone chain)"),
        ("#4ade80", f"Closest pair (divide &amp; conquer), "
                    f"d = {distance:.4f}"),
        ("#a78bfa", f"Diameter (rotating calipers), d = {diameter:.4f}"),
        ("#475569", f"Smallest enclosing circle (Welzl), "
                    f"r = {circle.radius:.4f}"),
    ]
    items = "\n".join(
        f'<li><span class="swatch" style="background:{colour}"></span>'
        f"{label}</li>" for colour, label in legend)
    stats = (f"{len(scene['points'])} points &middot; "
             f"{len(scene['hull'])} hull vertices &middot; "
             f"{len(scene['triangles'])} Delaunay triangles &middot; "
             f"{len(scene['voronoi']['edges'])} Voronoi edges, "
             f"{len(scene['voronoi']['rays'])} rays &middot; seed {SEED}")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Computational Geometry Visualizer</title>
<style>
  body {{ margin: 0; background: #020617; color: #e2e8f0;
         font-family: system-ui, sans-serif; }}
  main {{ max-width: {WIDTH}px; margin: 0 auto; padding: 24px 16px; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  .stats {{ color: #94a3b8; margin: 0 0 16px; font-size: 14px; }}
  svg {{ width: 100%; height: auto; border-radius: 12px; display: block; }}
  ul {{ list-style: none; padding: 0; display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 8px 20px; font-size: 14px; }}
  .swatch {{ display: inline-block; width: 14px; height: 14px;
             border-radius: 3px; margin-right: 8px; vertical-align: -2px; }}
</style>
</head>
<body>
<main>
<h1>Computational Geometry Visualizer</h1>
<p class="stats">{stats}</p>
{svg}
<ul>
{items}
</ul>
</main>
</body>
</html>
"""


def main():
    scene = build_scene()
    svg = render_svg(scene)
    html = render_html(scene, svg)
    here = os.path.dirname(os.path.abspath(__file__))
    svg_path = os.path.join(here, "visualizer.svg")
    html_path = os.path.join(here, "visualizer.html")
    with open(svg_path, "w", encoding="utf-8") as fh:
        fh.write(svg + "\n")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"points={len(scene['points'])} hull={len(scene['hull'])} "
          f"triangles={len(scene['triangles'])} "
          f"closest_d={scene['closest'][0]:.4f}")
    print(f"wrote {html_path}")
    print(f"wrote {svg_path}")


if __name__ == "__main__":
    main()
