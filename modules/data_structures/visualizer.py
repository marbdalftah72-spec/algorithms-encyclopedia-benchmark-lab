"""SVG/HTML visualizer: segment tree, treap, B-tree.

Layout is computed from the real structures (segment-tree nodes with
sums/lazy tags, treap inorder x-position + depth, B-tree levels), so
the picture is a faithful rendering, not a mock-up.  Writes
visualizer.html plus segment_tree.svg / treap.svg / btree.svg next to
this file.  Pure stdlib string building; no external assets.
"""
from __future__ import annotations

import html
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segment_tree import LazySegmentTree  # noqa: E402
from treap import Treap  # noqa: E402
from btree import BTree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _svg(width, height, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" '
            f'font-family="monospace" font-size="13">'
            f'<rect width="100%" height="100%" fill="#0f172a"/>'
            f'<text x="16" y="26" fill="#e2e8f0" font-size="16">{html.escape(title)}</text>'
            + "".join(body) + "</svg>")


def segment_tree_svg(data=None, adds=((1, 5, 10), (0, 3, -2))):
    data = data or [5, 2, 8, 1, 9, 3, 7, 4]
    tree = LazySegmentTree(data)
    for l, r, d in adds:
        tree.range_add(l, r, d)
    nodes = tree.snapshot_nodes()
    n, depth_max = len(data), max(1, len(data).bit_length())
    width, row_h = max(760, n * 96), 78
    pos = {}
    for node, lo, hi, total, lazy in nodes:
        depth = node.bit_length() - 1
        x = (lo + hi + 1) / (2 * n) * width
        pos[node] = (x, 56 + depth * row_h)
    body = []
    for node, lo, hi, total, lazy in nodes:
        if node > 1:
            x1, y1 = pos[node // 2]
            x2, y2 = pos[node]
            body.append(f'<line x1="{x1:.0f}" y1="{y1 + 16}" x2="{x2:.0f}" '
                        f'y2="{y2 - 16}" stroke="#475569"/>')
    for node, lo, hi, total, lazy in nodes:
        x, y = pos[node]
        fill = "#b45309" if lazy else "#1d4ed8"
        label = f"[{lo},{hi}] sum={total}" + (f" lazy={lazy:+d}" if lazy else "")
        body.append(f'<rect x="{x - 52:.0f}" y="{y - 16}" width="104" height="32" '
                    f'rx="8" fill="{fill}"/>'
                    f'<text x="{x:.0f}" y="{y + 4}" fill="#fff" '
                    f'text-anchor="middle">{html.escape(label)}</text>')
    height = 56 + depth_max * row_h + 30
    body.append(f'<text x="16" y="{height - 10}" fill="#94a3b8">'
                f'data after adds {list(adds)}: {tree.to_list()} '
                f'(amber = pending lazy tag)</text>')
    return _svg(width, height, body, "Lazy segment tree (range add, range sum)")


def treap_svg(keys=None):
    keys = keys or [50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 55, 65, 75, 90]
    treap = Treap(keys, seed=42)
    order = {k: i for i, k in enumerate(treap.inorder())}
    width = max(760, len(keys) * 56)
    pos, body = {}, []

    def walk(node, depth):
        if not node:
            return
        x = (order[node.key] + 0.5) / len(keys) * width
        y = 64 + depth * 64
        pos[node.key] = (x, y)
        for child in (node.left, node.right):
            if child:
                walk(child, depth + 1)

    walk(treap._root, 0)

    def edges(node):
        if not node:
            return
        for child in (node.left, node.right):
            if child:
                x1, y1 = pos[node.key]
                x2, y2 = pos[child.key]
                body.append(f'<line x1="{x1:.0f}" y1="{y1 + 15}" x2="{x2:.0f}" '
                            f'y2="{y2 - 15}" stroke="#475569"/>')
                edges(child)

    edges(treap._root)

    def circles(node):
        if not node:
            return
        x, y = pos[node.key]
        body.append(f'<circle cx="{x:.0f}" cy="{y}" r="17" fill="#047857"/>'
                    f'<text x="{x:.0f}" y="{y + 4}" fill="#fff" '
                    f'text-anchor="middle">{node.key}</text>'
                    f'<text x="{x:.0f}" y="{y + 30}" fill="#94a3b8" '
                    f'text-anchor="middle" font-size="10">p={node.prio:.2f} '
                    f'sz={node.size}</text>')
        circles(node.left)
        circles(node.right)

    circles(treap._root)
    height = 64 + treap.height() * 64 + 24
    return _svg(width, height, body,
                f"Treap (BST by key, heap by priority) height={treap.height()}")


def btree_svg(keys=None, t=3):
    keys = keys or list(range(10, 210, 10))
    tree = BTree(t=t, keys=keys)
    levels = tree.levels()
    width = 980
    body = []
    for depth, level in enumerate(levels):
        y = 56 + depth * 84
        slot = width / len(level)
        for i, node_keys in enumerate(level):
            cx = slot * (i + 0.5)
            label = " | ".join(str(k) for k in node_keys)
            w = max(64, len(label) * 9 + 18)
            body.append(f'<rect x="{cx - w / 2:.0f}" y="{y}" width="{w}" '
                        f'height="34" rx="6" fill="#6d28d9"/>'
                        f'<text x="{cx:.0f}" y="{y + 21}" fill="#fff" '
                        f'text-anchor="middle">{html.escape(label)}</text>')
            if depth:
                parent_slot = width / len(levels[depth - 1])
                px = parent_slot * (i // max(1, len(level) // len(levels[depth - 1])) + 0.5)
                body.append(f'<line x1="{px:.0f}" y1="{y - 50}" x2="{cx:.0f}" '
                            f'y2="{y}" stroke="#475569"/>')
    height = 56 + len(levels) * 84 + 16
    return _svg(width, height, body,
                f"B-tree t={t} ({len(keys)} keys, height={tree.height()})")


def main():
    parts = {"segment_tree.svg": segment_tree_svg(),
             "treap.svg": treap_svg(),
             "btree.svg": btree_svg()}
    for name, svg in parts.items():
        with open(os.path.join(HERE, name), "w") as f:
            f.write(svg)
    page = ["<!doctype html><meta charset=utf-8>",
            "<title>Data Structures Visualizer</title>",
            "<body style='background:#020617;color:#e2e8f0;"
            "font-family:system-ui;margin:24px'>",
            "<h1>Data Structures Visualizer</h1>",
            "<p>Rendered from the live structures in this module.</p>"]
    for name, svg in parts.items():
        page.append(f"<h2>{name}</h2>{svg}")
    page.append("</body>")
    out = os.path.join(HERE, "visualizer.html")
    with open(out, "w") as f:
        f.write("\n".join(page))
    print(f"wrote {out} and {', '.join(parts)}")
    return out


if __name__ == "__main__":
    main()
