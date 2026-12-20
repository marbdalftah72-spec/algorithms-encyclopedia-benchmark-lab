"""Visualizer: sieve grid + FFT butterfly as standalone SVG / HTML.

Generates (no external assets, works offline):
  sieve_grid.svg    1..100 grid, primes highlighted, composites faded,
                    colour = smallest prime factor (the sieve's "killer")
  fft_butterfly.svg radix-2 decimation-in-time butterfly for N=16,
                    stages left->right, twiddle labels on the cross wires
  visualizer.html   both SVGs embedded with explanations + complexity table

Run:  python3 visualizer.py [output_dir]
"""

from __future__ import annotations

import math
import os
import sys

from number_theory import sieve_linear

# Colour per smallest prime factor (2,3,5,7, then "larger prime factor").
_SPF_COLOURS = {2: "#f4a261", 3: "#e9c46a", 5: "#2a9d8f", 7: "#457b9d"}
_PRIME_COLOUR = "#1d3557"
_ONE_COLOUR = "#adb5bd"


def sieve_grid_svg(limit: int = 100, cols: int = 10, cell: int = 52) -> str:
    """SVG grid of 1..limit coloured by primality / smallest prime factor."""
    data = sieve_linear(limit)
    spf, primes = data["spf"], set(data["primes"])
    rows = math.ceil(limit / cols)
    width, height = cols * cell + 20, rows * cell + 90
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="19" '
        f'font-weight="bold" fill="#1d3557">Sieve of Eratosthenes — 1..{limit}</text>',
        f'<text x="{width/2}" y="48" text-anchor="middle" font-size="12" '
        f'fill="#555">dark = prime (survives) · colour = smallest prime '
        f'factor that crossed it out</text>',
    ]
    for n in range(1, limit + 1):
        idx = n - 1
        x = 10 + (idx % cols) * cell
        y = 60 + (idx // cols) * cell
        if n == 1:
            fill, text_fill = _ONE_COLOUR, "#ffffff"
        elif n in primes:
            fill, text_fill = _PRIME_COLOUR, "#ffffff"
        else:
            fill = _SPF_COLOURS.get(spf[n], "#cdb4db")
            text_fill = "#1d3557"
        parts.append(
            f'<rect x="{x+2}" y="{y+2}" width="{cell-4}" height="{cell-4}" '
            f'rx="7" fill="{fill}"/>'
            f'<text x="{x+cell/2}" y="{y+cell/2+5}" text-anchor="middle" '
            f'font-size="15" font-weight="{"bold" if n in primes else "normal"}" '
            f'fill="{text_fill}">{n}</text>')
    legend_y = 60 + rows * cell + 22
    legend = [(_PRIME_COLOUR, "prime"), ("#f4a261", "spf 2"),
              ("#e9c46a", "spf 3"), ("#2a9d8f", "spf 5"),
              ("#457b9d", "spf 7"), ("#cdb4db", "spf ≥ 11")]
    x = 10
    for colour, label in legend:
        parts.append(f'<rect x="{x}" y="{legend_y-11}" width="14" '
                     f'height="14" rx="3" fill="{colour}"/>'
                     f'<text x="{x+18}" y="{legend_y+1}" font-size="12" '
                     f'fill="#333">{label}</text>')
        x += 18 + 8 * len(label) + 22
    parts.append("</svg>")
    return "\n".join(parts)


def _bit_reverse(i: int, bits: int) -> int:
    return int(format(i, f"0{bits}b")[::-1], 2)


def fft_butterfly_svg(n: int = 16) -> str:
    """SVG butterfly diagram for an N-point radix-2 DIT FFT.

    Inputs are shown in bit-reversed order (as after the permutation in
    ``fft``), each stage combines pairs distance 1, 2, 4, ... apart, and
    cross wires carry twiddle factors W = exp(-2πi·k/length).
    """
    if n == 0 or n & (n - 1):
        raise ValueError("N must be a power of two")
    stages = int(math.log2(n))
    dx, dy = 150, 44
    left, top = 90, 80
    width = left + stages * dx + 110
    height = top + n * dy + 40
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-size="19" '
        f'font-weight="bold" fill="#1d3557">FFT butterfly — N = {n} '
        f'(radix-2, decimation in time)</text>',
        f'<text x="{width/2}" y="52" text-anchor="middle" font-size="12" '
        f'fill="#555">each stage: (u, v) → (u + W·v, u − W·v) · '
        f'{stages} stages × {n//2} butterflies = O(N log N)</text>',
    ]

    def node_x(stage: int) -> int:
        return left + stage * dx

    def node_y(row: int) -> int:
        return top + row * dy

    # wires first (so nodes draw on top)
    for stage in range(stages):
        length = 2 ** (stage + 1)
        half = length // 2
        for base in range(0, n, length):
            for k in range(half):
                top_row, bot_row = base + k, base + k + half
                x1, x2 = node_x(stage), node_x(stage + 1)
                # straight wires
                for row in (top_row, bot_row):
                    parts.append(
                        f'<line x1="{x1}" y1="{node_y(row)}" x2="{x2}" '
                        f'y2="{node_y(row)}" stroke="#8ecae6" '
                        f'stroke-width="1.6"/>')
                # cross wires
                parts.append(
                    f'<line x1="{x1}" y1="{node_y(top_row)}" x2="{x2}" '
                    f'y2="{node_y(bot_row)}" stroke="#e76f51" '
                    f'stroke-width="1.6"/>')
                parts.append(
                    f'<line x1="{x1}" y1="{node_y(bot_row)}" x2="{x2}" '
                    f'y2="{node_y(top_row)}" stroke="#e76f51" '
                    f'stroke-width="1.6"/>')
                if k:  # twiddle label (W^0 = 1 needs no label)
                    parts.append(
                        f'<text x="{(x1+x2)/2}" '
                        f'y="{(node_y(top_row)+node_y(bot_row))/2 - 4}" '
                        f'text-anchor="middle" font-size="10" fill="#c1440e">'
                        f'W<tspan baseline-shift="super" font-size="8">'
                        f'{k}</tspan><tspan baseline-shift="sub" '
                        f'font-size="8">{length}</tspan></text>')
    # stage captions
    for stage in range(stages + 1):
        label = ("input\n(bit-reversed)" if stage == 0 else
                 "output X[k]" if stage == stages else f"stage {stage}")
        for i, line in enumerate(label.split("\n")):
            parts.append(
                f'<text x="{node_x(stage)}" y="{top - 22 + i*13}" '
                f'text-anchor="middle" font-size="11" fill="#555">'
                f'{line}</text>')
    # nodes + input/output labels
    for stage in range(stages + 1):
        for row in range(n):
            parts.append(
                f'<circle cx="{node_x(stage)}" cy="{node_y(row)}" r="5" '
                f'fill="#1d3557"/>')
            if stage == 0:
                src = _bit_reverse(row, stages)
                parts.append(
                    f'<text x="{node_x(stage)-12}" y="{node_y(row)+4}" '
                    f'text-anchor="end" font-size="12" fill="#333">'
                    f'x[{src}]</text>')
            if stage == stages:
                parts.append(
                    f'<text x="{node_x(stage)+12}" y="{node_y(row)+4}" '
                    f'font-size="12" fill="#333">X[{row}]</text>')
    parts.append("</svg>")
    return "\n".join(parts)


_COMPLEXITY_ROWS = [
    ("Sieve of Eratosthenes", "O(N log log N)", "O(N)"),
    ("Linear sieve (+phi/mu/spf)", "O(N)", "O(N)"),
    ("Segmented sieve [L,R]", "O((R−L) log log R)", "O(R−L+√R)"),
    ("Miller-Rabin (deterministic &lt;2⁶⁴)", "O(k³)", "O(k)"),
    ("Pollard Rho factorisation", "O(n<sup>1/4</sup>) expected", "O(1)"),
    ("Extended Euclid / inverse / CRT", "O(k) steps", "O(k)"),
    ("Fast powmod", "O(log e) mults", "O(k)"),
    ("Lehmer π(x)", "≈O(x<sup>2/3</sup>/log x)", "O(√x)"),
    ("Baby-step giant-step dlog", "O(√p)", "O(√p)"),
    ("FFT / NTT convolution", "O(N log N)", "O(N)"),
    ("Karatsuba", "O(N<sup>1.585</sup>)", "O(N)"),
    ("Lucas nCr mod p", "O(p + log<sub>p</sub> n)", "O(p)"),
]


def visualizer_html() -> str:
    """Self-contained HTML page embedding both SVGs (no external assets)."""
    rows = "\n".join(
        f"<tr><td>{name}</td><td>{time}</td><td>{mem}</td></tr>"
        for name, time, mem in _COMPLEXITY_ROWS)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Number Theory Visualizer</title>
<style>
 body{{font-family:system-ui,sans-serif;margin:2rem auto;max-width:1100px;
      padding:0 1rem;color:#1d3557;background:#f8f9fa}}
 h1{{font-size:1.6rem}} section{{background:#fff;border-radius:12px;
      padding:1.2rem;margin:1.2rem 0;box-shadow:0 1px 4px #0002;overflow-x:auto}}
 table{{border-collapse:collapse;width:100%}}
 td,th{{border-bottom:1px solid #dee2e6;padding:.45rem .6rem;text-align:left}}
 .warn{{background:#fff3cd;border:1px solid #ffe69c;border-radius:8px;
      padding:.8rem 1rem}}
</style></head><body>
<h1>Number Theory — Visualizer</h1>
<p>Algorithms Encyclopedia, module 7/8. Pure Python stdlib, from scratch.</p>
<section><h2>Sieve grid</h2>{sieve_grid_svg()}
<p>Every composite is crossed out by its smallest prime factor; the dark
cells that survive are exactly the primes. The linear sieve records that
factor (spf) for every number in O(N) total, which also yields φ and μ.</p>
</section>
<section><h2>FFT butterfly</h2>{fft_butterfly_svg()}
<p>Cooley–Tukey: split even/odd, recurse, recombine with twiddle factors
W. log₂N stages of N/2 butterflies each give O(N log N) instead of the
O(N²) DFT. The NTT runs the identical butterfly over GF(998244353).</p>
</section>
<section><h2>Complexity summary</h2>
<table><tr><th>Algorithm</th><th>Time</th><th>Memory</th></tr>{rows}</table>
</section>
<p class="warn"><strong>Educational cryptography:</strong> the RSA,
Diffie–Hellman and Shamir code in this module demonstrates the maths.
It is not production cryptography — no side-channel protection, demo
parameter sizes, OAEP-<em>like</em> padding. Use a vetted library for
real systems.</p>
</body></html>
"""


def main(out_dir: str = ".") -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    files = {
        "sieve_grid.svg": sieve_grid_svg(),
        "fft_butterfly.svg": fft_butterfly_svg(),
        "visualizer.html": visualizer_html(),
    }
    written = []
    for name, content in files.items():
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        written.append(path)
        print(f"wrote {path} ({len(content)} bytes)")
    return written


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.dirname(os.path.abspath(__file__)))
