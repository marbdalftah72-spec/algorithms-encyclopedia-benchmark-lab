"""
visualizer.py -- Generate visualizer.html: SVG bar-chart traces of
quicksort and mergesort, step by step (stdlib only, fully static).

The traces are REAL executions: instrumented copies of the algorithms
record a snapshot of the array after every meaningful step (each
partition for quicksort, each merge for mergesort), together with the
active range and pivot/merge boundaries.  The HTML renders every
snapshot as an inline SVG bar chart -- no JavaScript, no external
assets, opens offline in any browser / on a phone.

Usage:  python3 visualizer.py [n] [seed]
        (defaults: n=24 bars, seed=20261218; writes visualizer.html
         next to this file)
"""

from __future__ import annotations

import html
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# Instrumented traces
# --------------------------------------------------------------------------

def quicksort_trace(data: list) -> list:
    """Snapshots of quicksort (median-of-three, Hoare partition).

    Each snapshot: dict(values, lo, hi, pivot_index_range, label).
    The algorithm mirrors sorting.quick_sort_recursive, with the
    insertion-sort finish for tiny partitions shown as one step.
    """
    a = list(data)
    steps = [{"values": list(a), "lo": 0, "hi": len(a),
              "highlight": None, "label": "initial array"}]

    def median_of_three(lo, hi):
        mid = (lo + hi - 1) // 2
        last = hi - 1
        x, y, z = a[lo], a[mid], a[last]
        if x < y:
            return mid if y < z else (last if x < z else lo)
        return lo if x < z else (last if y < z else mid)

    def sort(lo, hi):
        if hi - lo <= 1:
            return
        if hi - lo <= 4:  # insertion finish, one snapshot
            for i in range(lo + 1, hi):
                cur, j = a[i], i - 1
                while j >= lo and a[j] > cur:
                    a[j + 1] = a[j]
                    j -= 1
                a[j + 1] = cur
            steps.append({"values": list(a), "lo": lo, "hi": hi,
                          "highlight": None,
                          "label": f"insertion finish [{lo}:{hi}]"})
            return
        med = median_of_three(lo, hi)
        a[lo], a[med] = a[med], a[lo]
        pivot = a[lo]
        i, j = lo - 1, hi
        while True:
            j -= 1
            while a[j] > pivot:
                j -= 1
            i += 1
            while a[i] < pivot:
                i += 1
            if i < j:
                a[i], a[j] = a[j], a[i]
            else:
                split = j + 1
                break
        steps.append({"values": list(a), "lo": lo, "hi": hi,
                      "highlight": (lo, split),
                      "label": f"Hoare partition [{lo}:{hi}] around pivot "
                               f"{pivot}: left <= pivot <= right "
                               f"(split at {split})"})
        sort(lo, split)
        sort(split, hi)

    sort(0, len(a))
    steps.append({"values": list(a), "lo": 0, "hi": len(a),
                  "highlight": None, "label": "sorted"})
    return steps


def mergesort_trace(data: list) -> list:
    """Snapshots of top-down mergesort, one per completed merge."""
    a = list(data)
    buf = [None] * len(a)
    steps = [{"values": list(a), "lo": 0, "hi": len(a),
              "highlight": None, "label": "initial array"}]

    def sort(lo, hi):
        if hi - lo <= 1:
            return
        mid = (lo + hi) // 2
        sort(lo, mid)
        sort(mid, hi)
        i, j, k = lo, mid, lo
        while i < mid and j < hi:
            if a[i] <= a[j]:
                buf[k] = a[i]
                i += 1
            else:
                buf[k] = a[j]
                j += 1
            k += 1
        while i < mid:
            buf[k] = a[i]
            i += 1
            k += 1
        while j < hi:
            buf[k] = a[j]
            j += 1
            k += 1
        a[lo:hi] = buf[lo:hi]
        steps.append({"values": list(a), "lo": lo, "hi": hi,
                      "highlight": (lo, mid),
                      "label": f"merged [{lo}:{mid}] + [{mid}:{hi}]"})

    sort(0, len(a))
    steps.append({"values": list(a), "lo": 0, "hi": len(a),
                  "highlight": None, "label": "sorted"})
    return steps


# --------------------------------------------------------------------------
# SVG / HTML rendering
# --------------------------------------------------------------------------

def _bar_color(idx: int, step: dict) -> str:
    """Colour code: grey = outside active range, orange = highlight
    (pivot block / left merge half), steel blue = active."""
    lo, hi = step["lo"], step["hi"]
    hl = step["highlight"]
    if not (lo <= idx < hi):
        return "#c9ced6"
    if hl and hl[0] <= idx < hl[1]:
        return "#e67e22"
    return "#2e6fb7"


def step_svg(step: dict, max_val: int, width: int = 720,
             height: int = 180) -> str:
    """One snapshot as an inline SVG bar chart."""
    values = step["values"]
    n = len(values)
    bar_w = width / max(n, 1)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{html.escape(step["label"])}">'
    ]
    for i, v in enumerate(values):
        h = max(2.0, (v / max_val) * (height - 24)) if max_val else 2.0
        x = i * bar_w
        y = height - h
        parts.append(
            f'<rect x="{x + 1:.1f}" y="{y:.1f}" '
            f'width="{max(bar_w - 2, 1):.1f}" height="{h:.1f}" '
            f'fill="{_bar_color(i, step)}">'
            f"<title>index {i}: {v}</title></rect>"
        )
        if n <= 32:
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{height - h - 4:.1f}" '
                f'font-size="10" text-anchor="middle" '
                f'fill="#333">{v}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def render_section(title: str, blurb: str, steps: list,
                   max_val: int) -> str:
    blocks = [f"<h2>{html.escape(title)}</h2><p>{html.escape(blurb)}</p>"]
    for idx, step in enumerate(steps):
        blocks.append(
            '<figure class="step">'
            + step_svg(step, max_val)
            + f"<figcaption>Step {idx}: "
              f"{html.escape(step['label'])}</figcaption></figure>"
        )
    return "\n".join(blocks)


def build_html(data: list) -> str:
    """Full static HTML page with both traces."""
    max_val = max(data) if data else 1
    quick_steps = quicksort_trace(data)
    merge_steps = mergesort_trace(data)
    assert quick_steps[-1]["values"] == sorted(data)
    assert merge_steps[-1]["values"] == sorted(data)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sorting visualizer -- quicksort &amp; mergesort traces</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem auto;
         max-width: 780px; padding: 0 1rem; color: #1c2430;
         background: #fbfcfe; }}
  h1 {{ font-size: 1.5rem; }} h2 {{ margin-top: 2.5rem; }}
  .step {{ margin: 1rem 0; padding: .6rem .8rem; background: #fff;
          border: 1px solid #dde3ec; border-radius: 8px; }}
  figcaption {{ font-size: .85rem; color: #445; margin-top: .3rem; }}
  .legend span {{ display: inline-block; width: .8em; height: .8em;
                 margin: 0 .3em 0 1em; border-radius: 2px; }}
</style>
</head>
<body>
<h1>Sorting visualizer</h1>
<p>Static SVG traces generated by <code>visualizer.py</code> from a real
execution on the array <code>{html.escape(repr(data))}</code>
(n = {len(data)}). No JavaScript; every bar is an inline SVG rect.</p>
<p class="legend">Legend:
<span style="background:#2e6fb7"></span>active range
<span style="background:#e67e22"></span>pivot block / left merge half
<span style="background:#c9ced6"></span>outside active range</p>
{render_section(
    "Quicksort (median-of-three, Hoare partition)",
    "Each step is one Hoare partition: the orange left part holds "
    "elements <= pivot, the right part elements >= pivot. Tiny "
    "partitions finish with insertion sort. "
    f"{len(quick_steps)} snapshots.",
    quick_steps, max_val)}
{render_section(
    "Mergesort (top-down)",
    "Each step is one completed merge of two already-sorted halves "
    "(orange = left half). Merges happen bottom-up in effect: small "
    "runs first, the full-array merge last. "
    f"{len(merge_steps)} snapshots.",
    merge_steps, max_val)}
</body>
</html>
"""


def main(argv: list) -> int:
    n = int(argv[1]) if len(argv) > 1 else 24
    seed = int(argv[2]) if len(argv) > 2 else 20261218
    rng = random.Random(seed)
    data = [rng.randrange(5, 100) for _ in range(n)]
    out_path = os.path.join(HERE, "visualizer.html")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(build_html(data))
    print(f"Wrote {out_path} (n={n}, seed={seed}, "
          f"{os.path.getsize(out_path):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
