"""SVG/HTML visualizer: Dijkstra vs A* exploration on a grid.

Generates a standalone HTML page (inline SVG, no external assets, no
JavaScript required) with two side-by-side panels showing, for the same
grid with the same obstacles:

* every cell *settled* (popped from the priority queue) by Dijkstra,
  shaded by settlement order (early = pale, late = deep);
* the same for A* with the Manhattan heuristic;
* the final path in both, obstacles in dark grey, start/goal marked.

The pedagogical point is visible at a glance: Dijkstra settles cells in
expanding rings of equal distance (it explores in every direction),
while A*'s f = g + h ordering concentrates settlement toward the goal.
Both return the same optimal cost -- the page prints both costs and
both settled-cell counts so the claim is checkable, not decorative.

Usage: ``python -m graphs.visualizer [output.html]`` from the parent
directory, or ``python visualizer.py`` inside this directory (the
fallback import below handles both).  Also writes a standalone
``visualizer.svg`` next to the HTML when run as a script.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import List, Optional, Set, Tuple

try:  # package import (python -m graphs.visualizer)
    from .graph import grid_graph
    from .shortest import astar, dijkstra, manhattan, reconstruct_path
except ImportError:  # direct script run inside the directory
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from graphs.graph import grid_graph  # type: ignore
    from graphs.shortest import astar, dijkstra, manhattan, reconstruct_path  # type: ignore

Cell = Tuple[int, int]


def make_scenario(
    rows: int = 28,
    cols: int = 42,
    obstacle_fraction: float = 0.22,
    seed: int = 7,
) -> Tuple[Set[Cell], Cell, Cell]:
    """Deterministic obstacle field with a guaranteed-open start/goal.

    Obstacles are scattered with a seeded RNG and a wall with one gap
    forces a detour.  Reachability is BFS-checked; on the rare seed
    where random obstacles seal the goal off, a monotone route through
    the gap is carved so a path provably exists -- a visualizer that
    shows "no path" teaches nothing.
    """
    rng = random.Random(seed)
    start: Cell = (rows // 2, 1)
    goal: Cell = (rows // 2, cols - 2)
    obstacles: Set[Cell] = set()
    for r in range(rows):
        for c in range(cols):
            if rng.random() < obstacle_fraction:
                obstacles.add((r, c))
    # A wall with a gap, so exploration has to route around it.
    wall_col = cols // 2
    gap_row = rows // 4
    for r in range(rows):
        if abs(r - gap_row) > 1:
            obstacles.add((r, wall_col))
    obstacles.discard(start)
    obstacles.discard(goal)
    # Guarantee a path exists: BFS-check, and only if unreachable
    # (rare seeds) carve a monotone route through the wall gap.
    seen = {start}
    stack = [start]
    while stack:
        r, c = stack.pop()
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if (0 <= nr < rows and 0 <= nc < cols
                    and (nr, nc) not in obstacles and (nr, nc) not in seen):
                seen.add((nr, nc))
                stack.append((nr, nc))
    if goal not in seen:
        r, c = start
        while r != gap_row:
            obstacles.discard((r, c))
            r += 1 if gap_row > r else -1
        while c != goal[1]:
            obstacles.discard((r, c))
            c += 1 if goal[1] > c else -1
        while r != goal[0]:
            obstacles.discard((r, c))
            r += 1 if goal[0] > r else -1
        obstacles.discard(goal)
    return obstacles, start, goal


def _shade(fraction: float, hue: str) -> str:
    """Interpolate pale -> saturated for settlement-order shading."""
    # fraction 0 (settled first) -> lightness 88%, 1 -> 42%.
    lightness = 88 - 46 * max(0.0, min(1.0, fraction))
    return f"hsl({hue}, 75%, {lightness:.0f}%)"


def _panel_svg(
    title: str,
    rows: int,
    cols: int,
    obstacles: Set[Cell],
    settled: List[Cell],
    path: Optional[List[Cell]],
    start: Cell,
    goal: Cell,
    hue: str,
    cell: int = 14,
    x_offset: int = 0,
    y_offset: int = 34,
) -> str:
    """One SVG panel (as a <g> group) for a single algorithm run."""
    settle_rank = {cell_pos: i for i, cell_pos in enumerate(settled)}
    path_set = set(path or [])
    parts: List[str] = [
        f'<g transform="translate({x_offset},{y_offset})">',
        f'<text x="{cols * cell // 2}" y="-12" text-anchor="middle" '
        f'font-family="sans-serif" font-size="15" font-weight="bold">{title}</text>',
        f'<rect x="0" y="0" width="{cols * cell}" height="{rows * cell}" '
        f'fill="#f7f7f7" stroke="#999"/>',
    ]
    total = max(1, len(settled) - 1)
    for r in range(rows):
        for c in range(cols):
            pos = (r, c)
            if pos in obstacles:
                fill = "#333a45"
            elif pos in settle_rank:
                fill = _shade(settle_rank[pos] / total, hue)
            else:
                continue  # background already painted
            parts.append(
                f'<rect x="{c * cell}" y="{r * cell}" width="{cell}" '
                f'height="{cell}" fill="{fill}"/>'
            )
    if path:
        points = " ".join(
            f"{c * cell + cell // 2},{r * cell + cell // 2}" for r, c in path
        )
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="#d62728" '
            f'stroke-width="3" stroke-linejoin="round"/>'
        )
    for (r, c), label, fill in ((start, "S", "#1a9850"), (goal, "G", "#d62728")):
        parts.append(
            f'<circle cx="{c * cell + cell // 2}" cy="{r * cell + cell // 2}" '
            f'r="{cell // 2}" fill="{fill}"/>'
            f'<text x="{c * cell + cell // 2}" y="{r * cell + cell // 2 + 4}" '
            f'text-anchor="middle" font-family="sans-serif" font-size="10" '
            f'font-weight="bold" fill="white">{label}</text>'
        )
    parts.append("</g>")
    return "\n".join(parts)


def render_svg(rows: int = 28, cols: int = 42, seed: int = 7) -> Tuple[str, dict]:
    """Build the two-panel SVG string; also return run statistics."""
    obstacles, start, goal = make_scenario(rows, cols, seed=seed)
    graph = grid_graph(rows, cols, obstacles=obstacles)

    dist, parent, d_settled = dijkstra(graph, start, target=goal)
    d_path = reconstruct_path(parent, start, goal)
    a_path, a_cost, a_settled = astar(graph, start, goal, manhattan)

    cell = 14
    panel_w = cols * cell
    panel_h = rows * cell
    width = panel_w * 2 + 30
    height = panel_h + 90
    stats = {
        "rows": rows,
        "cols": cols,
        "obstacles": len(obstacles),
        "dijkstra_settled": len(d_settled),
        "astar_settled": len(a_settled),
        "dijkstra_cost": dist[goal],
        "astar_cost": a_cost,
        "path_length": len(d_path or []),
    }
    svg = "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect width="{width}" height="{height}" fill="white"/>',
            '<text x="{}" y="24" text-anchor="middle" font-family="sans-serif" '
            'font-size="18" font-weight="bold">Dijkstra vs A* on a '
            "{}x{} grid (seed {})</text>".format(width // 2, rows, cols, seed),
            _panel_svg(
                f"Dijkstra — settled {len(d_settled)} cells, cost {dist[goal]:.0f}",
                rows, cols, obstacles, d_settled, d_path, start, goal,
                hue="210", cell=cell, x_offset=10, y_offset=58,
            ),
            _panel_svg(
                f"A* (Manhattan) — settled {len(a_settled)} cells, cost {a_cost:.0f}",
                rows, cols, obstacles, a_settled, a_path, start, goal,
                hue="28", cell=cell, x_offset=panel_w + 20, y_offset=58,
            ),
            f'<text x="{width // 2}" y="{height - 10}" text-anchor="middle" '
            'font-family="sans-serif" font-size="12" fill="#555">'
            "Shading = settlement order (pale first, deep last). "
            "Red line = optimal path (identical cost). Dark = obstacle."
            "</text>",
            "</svg>",
        ]
    )
    return svg, stats


def render_html(rows: int = 28, cols: int = 42, seed: int = 7) -> Tuple[str, dict]:
    """Standalone HTML page embedding the SVG plus an explanation."""
    svg, stats = render_svg(rows, cols, seed)
    saved = stats["dijkstra_settled"] - stats["astar_settled"]
    pct = 100.0 * saved / max(1, stats["dijkstra_settled"])
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Dijkstra vs A* — exploration visualizer</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 1280px;
         padding: 0 1rem; color: #1c2330; }}
  table {{ border-collapse: collapse; margin: 1rem 0; }}
  td, th {{ border: 1px solid #ccd; padding: 0.35rem 0.8rem; text-align: left; }}
  .note {{ background: #f2f5fa; border-left: 4px solid #3b6ea5; padding: 0.8rem 1rem; }}
</style>
</head>
<body>
<h1>Dijkstra vs A*: exploration on a grid</h1>
<p>Same {rows}&times;{cols} grid, same obstacles, same start (S) and goal (G).
Dijkstra settles cells in order of distance from the start, so it expands in
all directions. A* orders by <em>f = g + h</em> with the Manhattan heuristic,
concentrating settlement toward the goal. Both are optimal here because the
heuristic is admissible and consistent on a 4-connected unit grid.</p>
{svg}
<table>
<tr><th>Algorithm</th><th>Cells settled</th><th>Path cost</th></tr>
<tr><td>Dijkstra</td><td>{stats['dijkstra_settled']}</td><td>{stats['dijkstra_cost']:.0f}</td></tr>
<tr><td>A* (Manhattan)</td><td>{stats['astar_settled']}</td><td>{stats['astar_cost']:.0f}</td></tr>
</table>
<p class="note">A* settled {saved} fewer cells ({pct:.1f}% less exploration)
for the identical optimal cost of {stats['astar_cost']:.0f}.
With h = 0, A* degenerates exactly to Dijkstra — the heuristic is the only
difference. Path length: {stats['path_length']} cells.
Obstacles: {stats['obstacles']}.</p>
</body>
</html>
"""
    return html, stats


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    here = Path(__file__).resolve().parent
    html_path = Path(argv[0]) if argv else here / "visualizer.html"
    svg_path = html_path.with_suffix(".svg")
    html, stats = render_html()
    svg, _ = render_svg()
    html_path.write_text(html, encoding="utf-8")
    svg_path.write_text(svg, encoding="utf-8")
    print(f"wrote {html_path} ({len(html)} bytes)")
    print(f"wrote {svg_path} ({len(svg)} bytes)")
    print(
        "Dijkstra settled {dijkstra_settled}, A* settled {astar_settled}, "
        "cost {astar_cost:.0f}".format(**stats)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
