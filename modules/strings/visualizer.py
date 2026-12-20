"""SVG / HTML visualizer for the KMP automaton and Aho-Corasick trie.

Pure string generation (stdlib only, no plotting library): functions
return standalone SVG markup, and :func:`write_visualizer` assembles a
single self-contained HTML page embedding both diagrams plus the KMP
transition table and failure-link listings.  All labels are XML-escaped
so arbitrary pattern characters cannot break the markup.
"""

from __future__ import annotations

import html
import math
from pathlib import Path

try:  # package import (python -m strings.visualizer)
    from .aho_corasick import AhoCorasick
    from .kmp import build_automaton, failure_links, prefix_function
except ImportError:  # direct script run inside this directory
    from aho_corasick import AhoCorasick  # type: ignore[no-redef]
    from kmp import build_automaton, failure_links, prefix_function  # type: ignore[no-redef]

_CSS = """
body { font-family: system-ui, sans-serif; margin: 2rem; color: #1a1a2e;
       background: #fafafa; }
h1 { font-size: 1.4rem; } h2 { font-size: 1.1rem; margin-top: 2rem; }
svg { background: white; border: 1px solid #ddd; border-radius: 8px;
      max-width: 100%; height: auto; }
table { border-collapse: collapse; margin: 1rem 0; background: white; }
th, td { border: 1px solid #ccc; padding: 0.3rem 0.7rem; text-align: center; }
th { background: #eef; }
code { background: #eee; padding: 0 0.3rem; border-radius: 3px; }
.legend { color: #555; font-size: 0.9rem; }
"""


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def kmp_automaton_svg(pattern: str) -> str:
    """SVG of the KMP automaton: states 0..m, match edges, failure links.

    Solid arrows labelled with pattern characters are the "advance"
    transitions; dashed red arcs below are failure links (the fallback
    taken on mismatch).  The accepting state m is double-circled.
    """
    m = len(pattern)
    pi = prefix_function(pattern)
    fails = failure_links(pattern)
    spacing = 110
    margin = 70
    width = margin * 2 + spacing * max(m, 1)
    height = 300
    cy = 120
    radius = 30

    def x(state: int) -> float:
        return margin + spacing * state

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="KMP automaton for pattern {_esc(pattern)}">',
        "<defs>",
        '<marker id="kmp-arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#225"/></marker>',
        '<marker id="kmp-fail-arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#c0392b"/></marker>',
        "</defs>",
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-size="16" '
        f'font-weight="bold">KMP automaton for pattern '
        f'&quot;{_esc(pattern)}&quot; (pi = {_esc(pi)})</text>',
    ]
    # Advance transitions (straight arrows between neighbours).
    for state in range(m):
        x1, x2 = x(state) + radius, x(state + 1) - radius
        parts.append(
            f'<line x1="{x1}" y1="{cy}" x2="{x2}" y2="{cy}" stroke="#225" '
            f'stroke-width="2" marker-end="url(#kmp-arrow)"/>'
        )
        parts.append(
            f'<text x="{(x1 + x2) / 2}" y="{cy - 12}" text-anchor="middle" '
            f'font-size="15" fill="#225">{_esc(pattern[state])}</text>'
        )
    # Failure links (dashed arcs below), skipping trivial self/root ones
    # only when they would be invisible; state>0 -> fail is always drawn.
    for state in range(1, m + 1):
        target = fails[state]
        x1, x2 = x(state), x(target)
        depth = 55 + 22 * (state - target)
        mid_x = (x1 + x2) / 2
        parts.append(
            f'<path d="M{x1},{cy + radius} Q{mid_x},{cy + radius + depth} '
            f'{x2},{cy + radius}" fill="none" stroke="#c0392b" '
            f'stroke-width="1.6" stroke-dasharray="5,4" '
            f'marker-end="url(#kmp-fail-arrow)"/>'
        )
        parts.append(
            f'<text x="{mid_x}" y="{cy + radius + depth / 2 + 16}" '
            f'text-anchor="middle" font-size="11" fill="#c0392b">'
            f"fail</text>"
        )
    # States on top of the edges.
    for state in range(m + 1):
        fill = "#d5f5e3" if state == m else "#eaf2f8"
        parts.append(
            f'<circle cx="{x(state)}" cy="{cy}" r="{radius}" fill="{fill}" '
            f'stroke="#225" stroke-width="2"/>'
        )
        if state == m:
            parts.append(
                f'<circle cx="{x(state)}" cy="{cy}" r="{radius - 6}" '
                f'fill="none" stroke="#225" stroke-width="1.5"/>'
            )
        label = str(state)
        parts.append(
            f'<text x="{x(state)}" y="{cy + 6}" text-anchor="middle" '
            f'font-size="17" font-weight="bold">{label}</text>'
        )
        prefix = pattern[:state] or "ε"
        parts.append(
            f'<text x="{x(state)}" y="{cy - radius - 26}" '
            f'text-anchor="middle" font-size="12" fill="#555">'
            f'"{_esc(prefix)}"</text>'
        )
    parts.append(
        f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle" '
        f'font-size="12" fill="#555">solid: consume matching character; '
        f"dashed red: failure link on mismatch</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def aho_corasick_svg(patterns: list[str]) -> str:
    """SVG of the Aho-Corasick trie with failure links.

    Tree layout: leaves get consecutive x slots (DFS order), internal
    nodes sit above the midpoint of their children, y grows with depth.
    Terminal nodes (a pattern ends there) are green and labelled with
    the pattern; dashed red curves are failure links.
    """
    ac = AhoCorasick(patterns)
    nodes = ac.nodes
    strings = ac.node_strings()

    # Assign x by DFS leaf order.
    x_slot: dict[int, float] = {}
    counter = [0]

    def layout(state: int) -> float:
        children = [nodes[state].next[ch] for ch in sorted(nodes[state].next)]
        if not children:
            x_slot[state] = counter[0]
            counter[0] += 1
        else:
            child_xs = [layout(child) for child in children]
            x_slot[state] = (child_xs[0] + child_xs[-1]) / 2
        return x_slot[state]

    layout(0)
    max_depth = max(node.depth for node in nodes)
    x_spacing, y_spacing, margin = 92, 96, 64
    width = int(margin * 2 + x_spacing * max(counter[0] - 1, 0)) + 40
    height = int(margin * 2 + y_spacing * max_depth) + 50
    radius = 24

    def pos(state: int) -> tuple[float, float]:
        return (
            margin + x_slot[state] * x_spacing,
            margin + nodes[state].depth * y_spacing,
        )

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Aho-Corasick trie for {_esc(patterns)}">',
        "<defs>",
        '<marker id="ac-arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#225"/></marker>',
        '<marker id="ac-fail-arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#c0392b"/></marker>',
        "</defs>",
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-size="16" '
        f'font-weight="bold">Aho-Corasick trie for '
        f"{_esc(', '.join(repr(p) for p in patterns))}</text>",
    ]
    # Failure links first (under the tree edges).
    for state, node in enumerate(nodes):
        if state == 0 or node.fail == 0 and node.depth <= 1:
            continue  # root links of depth-1 nodes are clutter
        x1, y1 = pos(state)
        x2, y2 = pos(node.fail)
        bend = 34 + 14 * abs(x1 - x2) / x_spacing
        mid_x, mid_y = (x1 + x2) / 2 - bend, (y1 + y2) / 2
        parts.append(
            f'<path d="M{x1},{y1} Q{mid_x},{mid_y} {x2},{y2}" fill="none" '
            f'stroke="#c0392b" stroke-width="1.4" stroke-dasharray="5,4" '
            f'opacity="0.75" marker-end="url(#ac-fail-arrow)"/>'
        )
    # Trie edges with character labels.
    for state, node in enumerate(nodes):
        x1, y1 = pos(state)
        for ch, child in sorted(node.next.items()):
            x2, y2 = pos(child)
            dx, dy = x2 - x1, y2 - y1
            dist = math.hypot(dx, dy) or 1.0
            ux, uy = dx / dist, dy / dist
            parts.append(
                f'<line x1="{x1 + ux * radius}" y1="{y1 + uy * radius}" '
                f'x2="{x2 - ux * radius}" y2="{y2 - uy * radius}" '
                f'stroke="#225" stroke-width="2" marker-end="url(#ac-arrow)"/>'
            )
            parts.append(
                f'<text x="{(x1 + x2) / 2 + 8}" y="{(y1 + y2) / 2}" '
                f'font-size="14" fill="#225">{_esc(ch)}</text>'
            )
    # Nodes.
    for state, node in enumerate(nodes):
        cx, cy = pos(state)
        terminal = bool(node.output)
        fill = "#d5f5e3" if terminal else "#eaf2f8"
        parts.append(
            f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="{fill}" '
            f'stroke="#225" stroke-width="2"/>'
        )
        if terminal:
            parts.append(
                f'<circle cx="{cx}" cy="{cy}" r="{radius - 5}" fill="none" '
                f'stroke="#225" stroke-width="1.4"/>'
            )
        label = strings[state] or "ε"
        parts.append(
            f'<text x="{cx}" y="{cy + 5}" text-anchor="middle" '
            f'font-size="13" font-weight="bold">{_esc(label)}</text>'
        )
        if terminal:
            names = ", ".join(repr(patterns[i]) for i in node.output)
            parts.append(
                f'<text x="{cx}" y="{cy + radius + 16}" text-anchor="middle" '
                f'font-size="11" fill="#1e8449">output {_esc(names)}</text>'
            )
    parts.append(
        f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle" '
        f'font-size="12" fill="#555">green double circle: pattern ends '
        f"here; dashed red: failure link (depth-1 root links omitted)</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def kmp_transition_table_html(pattern: str) -> str:
    """HTML table of the full KMP automaton transition function."""
    alphabet = sorted(set(pattern))
    trans = build_automaton(pattern, alphabet)
    fails = failure_links(pattern)
    header = "".join(f"<th>on {_esc(ch)!r}</th>" for ch in alphabet)
    rows = []
    for state, row in enumerate(trans):
        cells = "".join(f"<td>{row[ch]}</td>" for ch in alphabet)
        rows.append(
            f"<tr><td>{state}</td><td>{_esc(pattern[:state] or 'ε')}</td>"
            f"<td>{fails[state]}</td>{cells}</tr>"
        )
    return (
        "<table><tr><th>state</th><th>matched prefix</th>"
        f"<th>failure link</th>{header}</tr>" + "".join(rows) + "</table>"
    )


def render_html(
    kmp_pattern: str = "ababaca",
    ac_patterns: list[str] | None = None,
) -> str:
    """A complete standalone HTML page with both visualizers."""
    if ac_patterns is None:
        ac_patterns = ["he", "she", "his", "hers"]
    ac = AhoCorasick(ac_patterns)
    strings = ac.node_strings()
    fail_rows = "".join(
        f"<tr><td>{i}</td><td>{_esc(s or 'ε')}</td><td>{f}</td>"
        f"<td>{_esc(strings[f] or 'ε')}</td></tr>"
        for i, (s, f) in enumerate(zip(strings, ac.failure_links()))
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8">
<title>String algorithms visualizer</title><style>{_CSS}</style></head>
<body>
<h1>String algorithms visualizer</h1>
<h2>KMP automaton and failure links</h2>
<p class="legend">Pattern <code>{_esc(kmp_pattern)}</code>; prefix function
<code>{_esc(prefix_function(kmp_pattern))}</code>.</p>
{kmp_automaton_svg(kmp_pattern)}
{kmp_transition_table_html(kmp_pattern)}
<h2>Aho-Corasick trie and failure links</h2>
<p class="legend">Patterns <code>{_esc(ac_patterns)}</code>.</p>
{aho_corasick_svg(ac_patterns)}
<table><tr><th>node</th><th>string</th><th>failure link</th>
<th>failure string</th></tr>{fail_rows}</table>
</body>
</html>
"""


def write_visualizer(
    path: str | Path,
    kmp_pattern: str = "ababaca",
    ac_patterns: list[str] | None = None,
) -> Path:
    """Write the HTML visualizer to ``path``; returns the path."""
    out = Path(path)
    out.write_text(render_html(kmp_pattern, ac_patterns), encoding="utf-8")
    return out


if __name__ == "__main__":
    here = Path(__file__).parent
    written = write_visualizer(here / "visualizer.html")
    (here / "kmp_automaton.svg").write_text(
        kmp_automaton_svg("ababaca"), encoding="utf-8"
    )
    (here / "aho_corasick.svg").write_text(
        aho_corasick_svg(["he", "she", "his", "hers"]), encoding="utf-8"
    )
    print(f"wrote {written}, kmp_automaton.svg, aho_corasick.svg")
