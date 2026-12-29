"""svgkit: a tiny, dependency-free SVG writer for README figures.

Copy this file next to a repo's figure script (docs/figures/). Standard library only,
so figures rebuild anywhere Python 3.8+ runs, with no matplotlib.

House style (see STYLE.md):
- a solid light card, so the figure reads the same on GitHub light and dark themes;
- text in text inks only, never in a series colour;
- categorical colours in fixed slot order (validated palette, first three safe for any chart);
- 2px lines, >= 8px markers, recessive grid, one y-axis, direct labels where they fit.
"""

from __future__ import annotations

import html
import math

# Validated reference palette (dataviz skill, light mode).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
       "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
SURFACE = "#ffffff"
PANEL = "#f6f7f9"
INK = "#191919"
INK2 = "#666666"
GRID = "#e4e7eb"
AXIS = "#b8bec6"
GOOD, WARN, SERIOUS, CRITICAL = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
FONT = "ui-sans-serif, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', Menlo, Consolas, monospace"


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def seq(t: float) -> str:
    """Sequential blue for t in [0, 1] (0 = faint, 1 = dark)."""
    t = min(1.0, max(0.0, t))
    return SEQ[round(t * (len(SEQ) - 1))]


class Svg:
    def __init__(self, w: int, h: int, title: str, desc: str = ""):
        self.w, self.h = w, h
        self.parts: list[str] = []
        self.title, self.desc = title, desc
        self.defs: list[str] = []

    # --- primitives -------------------------------------------------------
    def add(self, s: str) -> None:
        self.parts.append(s)

    def rect(self, x, y, w, h, fill=PANEL, stroke="none", rx=8, sw=1, extra=""):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')

    def line(self, x1, y1, x2, y2, stroke=AXIS, sw=1, dash=None, extra=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{d} stroke-linecap="round" {extra}/>')

    def poly(self, pts, stroke=SERIES[0], sw=2, fill="none", closed=False, extra=""):
        tag = "polygon" if closed else "polyline"
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.add(f'<{tag} points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
                 f'stroke-linejoin="round" stroke-linecap="round" {extra}/>')

    def circle(self, x, y, r=4, fill=SERIES[0], stroke=SURFACE, sw=2, extra=""):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw}" {extra}/>')

    def text(self, x, y, s, size=13, fill=INK, anchor="start", weight=400, mono=False, extra=""):
        fam = MONO if mono else FONT
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
                 f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{esc(s)}</text>')

    def arrow(self, x1, y1, x2, y2, stroke=INK2, sw=1.5, curve=0.0):
        """Straight or gently curved arrow (curve = sideways bulge in px)."""
        self._marker(stroke)
        mid = f"url(#ah-{stroke.strip('#')})"
        if curve:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            dx, dy = x2 - x1, y2 - y1
            L = math.hypot(dx, dy) or 1
            cx, cy = mx - dy / L * curve, my + dx / L * curve
            self.add(f'<path d="M{x1:.1f},{y1:.1f} Q{cx:.1f},{cy:.1f} {x2:.1f},{y2:.1f}" fill="none" '
                     f'stroke="{stroke}" stroke-width="{sw}" marker-end="{mid}"/>')
        else:
            self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                     f'stroke-width="{sw}" marker-end="{mid}"/>')

    def _marker(self, color):
        mid = f"ah-{color.strip('#')}"
        if any(mid in d for d in self.defs):
            return
        self.defs.append(f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                         f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
                         f'fill="{color}"/></marker>')

    def box(self, x, y, w, h, head, lines=(), fill=PANEL, stroke=AXIS, accent=None, mono_lines=False):
        """A labelled node: bold heading plus a few short lines."""
        self.rect(x, y, w, h, fill=fill, stroke=stroke)
        if accent:
            self.rect(x, y, 5, h, fill=accent, rx=2)
        self.text(x + 14, y + 22, head, size=14, weight=600)
        for i, ln in enumerate(lines):
            self.text(x + 14, y + 42 + i * 18, ln, size=12, fill=INK2, mono=mono_lines)

    # --- charts -----------------------------------------------------------
    def frame(self, x0, y0, x1, y1, xr, yr, xticks, yticks, xlabel="", ylabel="", xfmt=str, yfmt=str):
        """Draw grid and axes; return a mapping function (x, y) -> pixels."""
        (xa, xb), (ya, yb) = xr, yr

        def m(x, y):
            return (x0 + (x - xa) / (xb - xa) * (x1 - x0), y1 - (y - ya) / (yb - ya) * (y1 - y0))

        for t in yticks:
            _, py = m(xa, t)
            self.line(x0, py, x1, py, stroke=GRID)
            self.text(x0 - 8, py + 4, yfmt(t), size=11, fill=INK2, anchor="end")
        for t in xticks:
            px, _ = m(t, ya)
            self.line(px, y1, px, y1 + 4, stroke=AXIS)
            self.text(px, y1 + 18, xfmt(t), size=11, fill=INK2, anchor="middle")
        self.line(x0, y1, x1, y1, stroke=AXIS)
        if xlabel:
            self.text((x0 + x1) / 2, y1 + 36, xlabel, size=12, fill=INK2, anchor="middle")
        if ylabel:
            self.text(x0 - 44, (y0 + y1) / 2, ylabel, size=12, fill=INK2, anchor="middle",
                      extra=f'transform="rotate(-90 {x0 - 44:.1f} {(y0 + y1) / 2:.1f})"')
        return m

    # --- output -----------------------------------------------------------
    def render(self) -> str:
        d = f"<defs>{''.join(self.defs)}</defs>" if self.defs else ""
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                f'width="{self.w}" height="{self.h}" role="img" aria-labelledby="t d">'
                f'<title id="t">{esc(self.title)}</title><desc id="d">{esc(self.desc)}</desc>{d}'
                f'<rect width="{self.w}" height="{self.h}" rx="12" fill="{SURFACE}" stroke="{GRID}"/>'
                + "".join(self.parts) + "</svg>\n")

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.render())


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo or 1.0
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out
