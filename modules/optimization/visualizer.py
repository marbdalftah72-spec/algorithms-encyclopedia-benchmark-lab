"""Visualizer for Module 8/8 Optimization -- SVG / standalone HTML.

Generates (no external assets, works offline):
  * convergence.svg  -- log-scale f(x) vs iteration for GD variants,
                        Adam, Newton, Nelder-Mead on Rosenbrock, plus
                        PSO vs Adam on Rastrigin
  * tsp_evolution.svg -- grid of TSP tour snapshots as simulated
                        annealing improves the tour, with lengths
  * visualizer.html  -- both figures + explanation, self-contained

Run:  python3 visualizer.py
"""
import html
import math
import os

import optimization as o

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed",
          "#0891b2", "#db2777", "#65a30d"]


def _downsample(seq, max_points=300):
    if len(seq) <= max_points:
        return list(enumerate(seq))
    step = len(seq) / max_points
    return [(int(i * step), seq[int(i * step)]) for i in range(max_points)]


def convergence_svg(series, title, width=860, height=460):
    """series: list of (label, history).  Log10 y-axis (f can span 1e2..1e-26)."""
    pad_l, pad_r, pad_t, pad_b = 70, 170, 44, 48
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    max_x = max(len(h) for _, h in series)
    logs = [math.log10(max(v, 1e-30)) for _, h in series for v in h if v > 0]
    y_hi = math.ceil(max(logs)) if logs else 2
    y_lo = math.floor(min(logs)) if logs else -10
    y_lo = max(y_lo, y_hi - 30)

    def px(i):
        return pad_l + plot_w * i / max(1, max_x - 1)

    def py(v):
        lv = max(y_lo, min(y_hi, math.log10(max(v, 1e-30))))
        return pad_t + plot_h * (y_hi - lv) / max(1, y_hi - y_lo)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" viewBox="0 0 {width} {height}" '
             f'font-family="sans-serif" font-size="12">',
             f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
             f'<text x="{width/2}" y="24" text-anchor="middle" '
             f'font-size="16" font-weight="bold">{html.escape(title)}</text>']
    for exp in range(y_lo, y_hi + 1, 5):
        y = pad_t + plot_h * (y_hi - exp) / max(1, y_hi - y_lo)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+plot_w}" '
                     f'y2="{y:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end">'
                     f'1e{exp}</text>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" '
                 f'y2="{pad_t+plot_h}" stroke="#9ca3af"/>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t+plot_h}" '
                 f'x2="{pad_l+plot_w}" y2="{pad_t+plot_h}" stroke="#9ca3af"/>')
    parts.append(f'<text x="{pad_l+plot_w/2}" y="{height-10}" '
                 f'text-anchor="middle">iteration</text>')
    parts.append(f'<text x="18" y="{pad_t+plot_h/2}" text-anchor="middle" '
                 f'transform="rotate(-90 18 {pad_t+plot_h/2})">f(x) (log)</text>')
    for idx, (label, history) in enumerate(series):
        color = COLORS[idx % len(COLORS)]
        pts = " ".join(f"{px(i):.1f},{py(v):.1f}"
                       for i, v in _downsample(history))
        parts.append(f'<polyline points="{pts}" fill="none" '
                     f'stroke="{color}" stroke-width="2"/>')
        ly = pad_t + 14 + idx * 20
        lx = pad_l + plot_w + 14
        parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+22}" y2="{ly-4}" '
                     f'stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{lx+28}" y="{ly}">{html.escape(label)}'
                     f'</text>')
        parts.append(f'<text x="{lx+28}" y="{ly+13}" fill="#6b7280">'
                     f'final {history[-1]:.2e}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def tsp_evolution_svg(points, snapshots, dist, title, cols=4,
                      cell=230, pad=16):
    """Grid of tour snapshots (early -> late), each labelled with length."""
    # de-duplicate consecutive identical snapshots, keep first + last
    uniq = []
    for snap in snapshots:
        if not uniq or snap != uniq[-1]:
            uniq.append(snap)
    if len(uniq) > 12:
        idx = [round(i * (len(uniq) - 1) / 11) for i in range(12)]
        uniq = [uniq[i] for i in idx]
    rows = math.ceil(len(uniq) / cols)
    width = cols * cell + pad * 2
    height = rows * (cell + 26) + pad * 2 + 34
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1e-9)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" viewBox="0 0 {width} {height}" '
             f'font-family="sans-serif" font-size="12">',
             f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
             f'<text x="{width/2}" y="24" text-anchor="middle" '
             f'font-size="16" font-weight="bold">{html.escape(title)}</text>']
    for k, tour in enumerate(uniq):
        ox = pad + (k % cols) * cell
        oy = pad + 34 + (k // cols) * (cell + 26)
        inner = cell - 24
        scale = inner / span

        def proj(p, ox=ox, oy=oy):
            return (ox + 12 + (p[0] - min_x) * scale,
                    oy + 12 + inner - (p[1] - min_y) * scale)

        length = o.tour_length(tour, dist)
        frac = k / max(1, len(uniq) - 1)
        color = COLORS[1] if k == 0 else COLORS[2] if k == len(uniq) - 1 \
            else "#2563eb"
        parts.append(f'<rect x="{ox+4}" y="{oy+4}" width="{cell-8}" '
                     f'height="{cell-8}" fill="#f9fafb" stroke="#e5e7eb"/>')
        pts = [proj(points[c]) for c in tour] + [proj(points[tour[0]])]
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        parts.append(f'<polyline points="{pts_str}" fill="none" '
                     f'stroke="{color}" stroke-width="{1.2 + frac:.1f}" '
                     f'opacity="{0.55 + 0.45 * frac:.2f}"/>')
        for c in tour:
            x, y = proj(points[c])
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" '
                         f'fill="#111827"/>')
        label = ("start" if k == 0 else
                 "final" if k == len(uniq) - 1 else f"stage {k}")
        parts.append(f'<text x="{ox+cell/2}" y="{oy+cell+14}" '
                     f'text-anchor="middle">{label}: length '
                     f'{length:.1f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build():
    # --- convergence: Rosenbrock from (-1, 1), optimum f=0 at (1,1) ---
    series = [
        ("vanilla GD", o.gradient_descent(
            o.rosenbrock, o.rosenbrock_grad, [-1, 1],
            lr=0.001, max_iter=5000).history),
        ("momentum", o.momentum_gd(
            o.rosenbrock, o.rosenbrock_grad, [-1, 1],
            lr=0.001, max_iter=5000).history),
        ("Adam", o.adam(o.rosenbrock, o.rosenbrock_grad, [-1, 1],
                        lr=0.1, max_iter=3000).history),
        ("Newton", o.newton(o.rosenbrock, o.rosenbrock_grad,
                            [-1, 1]).history),
        ("Nelder-Mead", o.nelder_mead(o.rosenbrock, [-1, 1],
                                      max_iter=2000).history),
    ]
    conv = convergence_svg(series, "Rosenbrock convergence from (-1, 1) "
                                   "— optimum f=0 at (1, 1)")
    # --- TSP evolution under simulated annealing ---
    points = o.random_points(30, seed=11)
    dist = o.distance_matrix(points)
    sa = o.simulated_annealing_tsp(dist, seed=2, max_iter=80000)
    tsp = tsp_evolution_svg(points, sa.snapshots, dist,
                            "TSP tour evolution — simulated annealing, "
                            "30 cities (seed 11)")
    with open(os.path.join(HERE, "convergence.svg"), "w",
              encoding="utf-8") as fh:
        fh.write(conv)
    with open(os.path.join(HERE, "tsp_evolution.svg"), "w",
              encoding="utf-8") as fh:
        fh.write(tsp)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Module 8/8 — Optimization visualizer</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:2em auto;
padding:0 1em;color:#111827}}figure{{margin:2em 0}}figcaption{{color:#4b5563}}
</style></head><body>
<h1>Module 8/8 — Optimization</h1>
<p>Seeded, reproducible runs (pure Python stdlib). Newton converges
quadratically once near the optimum; Adam's per-coordinate scaling
traverses Rosenbrock's curved valley far faster than vanilla GD;
Nelder-Mead needs no gradient at all.</p>
<figure>{conv}<figcaption>Log-scale convergence on Rosenbrock.
Final values are printed in the legend.</figcaption></figure>
<p>Simulated annealing accepts worse 2-opt moves early (high
temperature) to escape local optima, then freezes into a short tour.
Final length {sa.length:.1f} vs nearest-neighbour
{o.nearest_neighbour_tsp(dist).length:.1f} on the same instance.</p>
<figure>{tsp}<figcaption>TSP snapshots from the annealing run,
early (red) to final (green).</figcaption></figure>
</body></html>"""
    with open(os.path.join(HERE, "visualizer.html"), "w",
              encoding="utf-8") as fh:
        fh.write(page)
    print(f"convergence.svg  ({len(conv)} bytes)")
    print(f"tsp_evolution.svg ({len(tsp)} bytes)")
    print(f"visualizer.html  ({len(page)} bytes)")
    print(f"SA final tour length: {sa.length:.2f}")


if __name__ == "__main__":
    build()
