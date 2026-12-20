"""
DP table visualizer: SVG heatmaps (+ a combined HTML page) for the
0/1-knapsack and edit-distance tables, with the optimal traceback path
highlighted.  Pure standard library; no JavaScript needed to view.

Run:  python3 visualizer.py
Writes next to this file:  knapsack.svg, edit_distance.svg, visualizer.html

How to read a heatmap
---------------------
Cell (i, j) shows the DP state value; darker = larger.  Orange cells are
the traceback: the chain of predecessor states that produced the optimum
(bottom-right corner).  For knapsack, a diagonal step in the traceback
means "item taken", a vertical step means "item skipped".  For edit
distance, diagonal = keep/substitute, vertical = delete,
horizontal = insert.
"""

import html
from pathlib import Path

import dp

# colour ramp: near-white -> teal -> deep blue (perceptually ordered)
_RAMP = [(247, 251, 255), (198, 219, 239), (107, 174, 214),
         (33, 113, 181), (8, 48, 107)]


def _lerp_colour(t: float) -> str:
    """Interpolate the ramp at t in [0, 1]; return an rgb() string."""
    t = max(0.0, min(1.0, t))
    pos = t * (len(_RAMP) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(_RAMP) - 1)
    frac = pos - lo
    rgb = tuple(round(_RAMP[lo][k] + frac * (_RAMP[hi][k] - _RAMP[lo][k]))
                for k in range(3))
    return f"rgb{rgb}"


def svg_heatmap(table, row_labels, col_labels, highlight=(),
                title="", cell=34, caption=""):
    """Render a 2-D numeric table as an SVG heatmap string.

    ``highlight`` is an iterable of (row, col) cells drawn orange with a
    dark outline (the traceback path).  Labels are XML-escaped.
    """
    rows = len(table)
    cols = len(table[0]) if rows else 0
    flat = [v for row in table for v in row]
    vmin, vmax = (min(flat), max(flat)) if flat else (0, 1)
    span = (vmax - vmin) or 1
    highlighted = set(highlight)
    label_w, label_h, title_h = 92, 30, 44 if title else 8
    width = label_w + cols * cell + 12
    height = title_h + label_h + rows * cell + (30 if caption else 12)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
           f'height="{height}" font-family="monospace" font-size="12">',
           f'<rect width="{width}" height="{height}" fill="white"/>']
    if title:
        out.append(f'<text x="{width / 2}" y="26" text-anchor="middle" '
                   f'font-size="16" font-weight="bold">'
                   f'{html.escape(title)}</text>')
    # column labels
    for j, lab in enumerate(col_labels):
        x = label_w + j * cell + cell / 2
        out.append(f'<text x="{x}" y="{title_h + label_h - 8}" '
                   f'text-anchor="middle">{html.escape(str(lab))}</text>')
    for i, row in enumerate(table):
        y = title_h + label_h + i * cell
        out.append(f'<text x="{label_w - 8}" y="{y + cell / 2 + 4}" '
                   f'text-anchor="end">{html.escape(str(row_labels[i]))}</text>')
        for j, value in enumerate(row):
            x = label_w + j * cell
            t = (value - vmin) / span
            if (i, j) in highlighted:
                fill, stroke, sw = "#fdae61", "#7f2704", 2
                text_fill = "#000"
            else:
                fill, stroke, sw = _lerp_colour(t), "#ffffff", 1
                text_fill = "#fff" if t > 0.62 else "#08306b"
            out.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
                f'<text x="{x + cell / 2}" y="{y + cell / 2 + 4}" '
                f'text-anchor="middle" fill="{text_fill}">{value}</text>')
    if caption:
        out.append(f'<text x="{width / 2}" y="{height - 8}" '
                   f'text-anchor="middle" font-size="12">'
                   f'{html.escape(caption)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def knapsack_svg(weights, values, capacity):
    """Heatmap of the 0/1-knapsack table with traceback highlighted.
    Returns (svg_string, best_value, chosen_indices)."""
    table = dp.knapsack_01_table(weights, values, capacity)
    best, chosen = dp.knapsack_01(weights, values, capacity)
    # traceback cells: walk from (n, capacity) exactly as reconstruction does
    path, c = [], capacity
    for i in range(len(weights), 0, -1):
        path.append((i, c))
        if table[i][c] != table[i - 1][c]:
            c -= weights[i - 1]
    path.append((0, c))
    row_labels = ["(no items)"] + [
        f"item{i} w={weights[i]} v={values[i]}" for i in range(len(weights))]
    col_labels = [str(c) for c in range(capacity + 1)]
    svg = svg_heatmap(
        table, row_labels, col_labels, highlight=path,
        title=f"0/1 knapsack DP table (capacity {capacity})",
        caption=f"best value {best}, chosen items {chosen} -- "
                f"orange = traceback (diagonal step = item taken)")
    return svg, best, chosen


def edit_distance_svg(a: str, b: str):
    """Heatmap of the Levenshtein table with traceback highlighted.
    Returns (svg_string, distance, ops)."""
    table = dp.edit_distance_table(a, b)
    dist, ops = dp.edit_distance(a, b)
    # rebuild traceback cells by replaying ops backwards from (len(a), len(b))
    path = [(len(a), len(b))]
    i, j = len(a), len(b)
    for op, _x, _y in reversed(ops):
        if op in ("keep", "sub"):
            i -= 1; j -= 1
        elif op == "del":
            i -= 1
        else:                                   # ins
            j -= 1
        path.append((i, j))
    row_labels = ["(empty)"] + [f"{ch} ({k})" for k, ch in enumerate(a)]
    col_labels = ["-"] + list(b)
    script = " ".join(op for op, _, _ in ops)
    svg = svg_heatmap(
        table, row_labels, col_labels, highlight=path, cell=36,
        title=f"Edit distance: {a!r} -> {b!r}",
        caption=f"distance {dist}; ops: {script} -- orange = traceback")
    return svg, dist, ops


def build_html(knapsack_part: str, edit_part: str) -> str:
    """One self-contained HTML page embedding both SVG heatmaps."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8">
<title>DP table visualizer -- knapsack &amp; edit distance</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 2rem auto;
        max-width: 980px; padding: 0 1rem; line-height: 1.5; }}
 figure {{ margin: 2rem 0; overflow-x: auto; }}
 figcaption {{ color: #444; margin-top: .5rem; }}
 code {{ background: #eef2f7; padding: .1em .3em; border-radius: 4px; }}
</style></head>
<body>
<h1>Dynamic programming tables</h1>
<p>Each cell is one DP state; darker means a larger value. The orange
cells are the <strong>traceback</strong> -- the chain of predecessor
states that produced the optimum in the bottom-right corner. Reading a
table this way shows <em>why</em> DP works: every cell is computed from
already-filled neighbours (above, left, diagonal), so filling row by row
never needs a value that is not ready yet.</p>

<h2>0/1 knapsack</h2>
<p><code>table[i][c]</code> = best value using some of the first
<code>i</code> items within capacity <code>c</code>:
<code>max(table[i-1][c], table[i-1][c-w] + v)</code>. In the traceback a
diagonal step means the item was taken, a vertical step means skipped.</p>
<figure>{knapsack_part}</figure>

<h2>Edit distance (Levenshtein)</h2>
<p><code>table[i][j]</code> = min edits turning <code>a[:i]</code> into
<code>b[:j]</code>, from delete (above), insert (left) and
keep/substitute (diagonal). The traceback spells out one optimal edit
script.</p>
<figure>{edit_part}</figure>

<p>Generated by <code>visualizer.py</code> (standard library only) from
the tables in <code>dp.py</code>.</p>
</body></html>
"""


def main(out_dir=None):
    out = Path(out_dir) if out_dir else Path(__file__).parent
    k_svg, best, chosen = knapsack_svg(
        weights=[2, 3, 4, 5, 3, 6], values=[3, 4, 5, 8, 4, 9], capacity=12)
    e_svg, dist, _ops = edit_distance_svg("kitten", "sitting")
    (out / "knapsack.svg").write_text(k_svg + "\n")
    (out / "edit_distance.svg").write_text(e_svg + "\n")
    (out / "visualizer.html").write_text(build_html(k_svg, e_svg))
    print(f"knapsack: best={best} chosen={chosen}")
    print(f"edit distance kitten->sitting: {dist}")
    print(f"wrote {out / 'knapsack.svg'}, {out / 'edit_distance.svg'}, "
          f"{out / 'visualizer.html'}")


if __name__ == "__main__":
    main()
