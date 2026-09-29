"""Small SVG helper for the report figures (px user units; text widths measured with the real font files).

Design rules baked in: every text is >= MIN_FONT px (7 pt when the 1600 px canvas is printed at 0.95 text width),
arrowheads are polygons (no <marker>), subscripts are separate <text> elements (no <tspan>) so that the file also
survives renderers with partial SVG support.
"""
from __future__ import annotations

import sys
from xml.sax.saxutils import escape

from PIL import ImageFont

FONT_FAMILY = "Arial, 'Liberation Sans', Helvetica, sans-serif"
FONT_FILES = {"normal": "/usr/share/fonts/msttcore/arial.ttf", "bold": "/usr/share/fonts/msttcore/arialbd.ttf",
              "italic": "/usr/share/fonts/msttcore/ariali.ttf", "bolditalic": "/usr/share/fonts/msttcore/arialbi.ttf"}
FALLBACK_FILES = {"normal": "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
                  "bold": "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
                  "italic": "/usr/share/fonts/liberation-sans/LiberationSans-Italic.ttf",
                  "bolditalic": "/usr/share/fonts/liberation-sans/LiberationSans-BoldItalic.ttf"}
MIN_FONT = 25.0
SUB_RATIO = 0.72
SUB_DY = 0.28
_fonts: dict[str, ImageFont.FreeTypeFont] = {}


def _font(weight: str, italic: bool) -> ImageFont.FreeTypeFont:
    key = ("bold" if weight == "bold" else "normal") + ("italic" if italic else "")
    key = {"normalitalic": "italic"}.get(key, key)
    if key not in _fonts:
        try:
            _fonts[key] = ImageFont.truetype(FONT_FILES[key], 100)
        except OSError:
            _fonts[key] = ImageFont.truetype(FALLBACK_FILES[key], 100)
    return _fonts[key]


def text_width(s: str, size: float, weight: str = "normal", italic: bool = False) -> float:
    return _font(weight, italic).getlength(s) / 100.0 * size


def rich_width(segments: list[tuple[str, str]], size: float) -> float:
    w = 0.0
    for s, kind in segments:
        sz = size * (SUB_RATIO if kind in ("sub", "sup", "isub") else 1.0)
        w += text_width(s, sz, "bold" if kind == "b" else "normal", italic=kind in ("i", "isub"))
    return w


class Canvas:
    def __init__(self, width: float, height: float, comment: str = ""):
        self.w, self.h = width, height
        self.parts: list[str] = []
        self.comment = comment
        self.warnings: list[str] = []

    # ---- primitives -------------------------------------------------------------------------------------------
    def add(self, s: str) -> None:
        self.parts.append(s)

    def _check(self, s: str, size: float, width: float, x: float, anchor: str, maxw: float | None) -> None:
        if size < MIN_FONT - 1e-6:
            self.warnings.append(f"font {size} < {MIN_FONT}: {s!r}")
        left = {"start": x, "middle": x - width / 2, "end": x - width}[anchor]
        if left < 0 or left + width > self.w:
            self.warnings.append(f"text outside canvas ({left:.0f}..{left + width:.0f}): {s!r}")
        if maxw is not None and width > maxw:
            self.warnings.append(f"text {width:.0f}px > box {maxw:.0f}px: {s!r}")

    def text(self, x: float, y: float, s: str, size: float = 25, anchor: str = "start", weight: str = "normal",
             fill: str = "#000", italic: bool = False, maxw: float | None = None) -> float:
        width = text_width(s, size, weight, italic)
        self._check(s, size, width, x, anchor, maxw)
        style = f"font-family:{FONT_FAMILY};font-size:{size:g}px;font-weight:{weight};" + ("font-style:italic;" if italic else "")
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{fill}" xml:space="preserve" style="{style}">{escape(s)}</text>')
        return width

    def rich(self, x: float, y: float, segments: list[tuple[str, str]], size: float = 25, anchor: str = "start",
             fill: str = "#000", maxw: float | None = None) -> float:
        """segments: [(text, kind)] with kind in '' | 'b' | 'i' | 'sub' | 'isub' | 'sup'. Laid out as separate <text>."""
        total = rich_width(segments, size)
        self._check("".join(s for s, _ in segments), size, total, x, anchor, maxw)
        cx = {"start": x, "middle": x - total / 2, "end": x - total}[anchor]
        for s, kind in segments:
            small = kind in ("sub", "sup", "isub")
            sz = size * (SUB_RATIO if small else 1.0)
            weight = "bold" if kind == "b" else "normal"
            italic = kind in ("i", "isub")
            dy = size * SUB_DY if kind in ("sub", "isub") else (-size * 0.4 if kind == "sup" else 0.0)
            style = f"font-family:{FONT_FAMILY};font-size:{sz:g}px;font-weight:{weight};" + ("font-style:italic;" if italic else "")
            self.add(f'<text x="{cx:.1f}" y="{y + dy:.1f}" fill="{fill}" xml:space="preserve" style="{style}">{escape(s)}</text>')
            cx += text_width(s, sz, weight, italic)
        return total

    def rect(self, x: float, y: float, w: float, h: float, fill: str = "#fff", stroke: str = "#000", sw: float = 2.5,
             dash: str | None = None, rx: float = 8) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def line(self, x1, y1, x2, y2, sw: float = 2.5, stroke: str = "#000", dash: str | None = None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def polyline(self, pts: list[tuple[float, float]], sw: float = 2.5, stroke: str = "#000", dash: str | None = None,
                 head: bool = True, head_len: float = 14, fill: str = "none") -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.add(f'<polyline points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d} stroke-linejoin="round"/>')
        if head:
            self.head(pts[-2], pts[-1], stroke, head_len)

    def head(self, a: tuple[float, float], b: tuple[float, float], fill: str = "#000", length: float = 14) -> None:
        """Arrowhead polygon at b, pointing from a to b."""
        import math
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        w = length * 0.45
        p1 = (b[0] - length * math.cos(ang) + w * math.sin(ang), b[1] - length * math.sin(ang) - w * math.cos(ang))
        p2 = (b[0] - length * math.cos(ang) - w * math.sin(ang), b[1] - length * math.sin(ang) + w * math.cos(ang))
        self.add(f'<polygon points="{b[0]:.1f},{b[1]:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="{fill}"/>')

    def arrow(self, x1, y1, x2, y2, sw: float = 2.5, stroke: str = "#000", dash: str | None = None, head_len: float = 14) -> None:
        self.polyline([(x1, y1), (x2, y2)], sw=sw, stroke=stroke, dash=dash, head=True, head_len=head_len)

    def circle_op(self, cx: float, cy: float, r: float, op: str = "+", sw: float = 2.5) -> None:
        """Circle with a drawn '+' or 'x' (no Unicode operator glyphs)."""
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#fff" stroke="#000" stroke-width="{sw}"/>')
        k = r * 0.55
        if op == "+":
            self.line(cx - k, cy, cx + k, cy, sw)
            self.line(cx, cy - k, cx, cy + k, sw)
        else:
            k *= 0.8
            self.line(cx - k, cy - k, cx + k, cy + k, sw)
            self.line(cx - k, cy + k, cx + k, cy - k, sw)

    def tag(self, x: float, y: float, letter: str, r: float = 17.5, size: float = 25) -> None:
        """Ablation marker: black disc, white bold letter."""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="#000"/>')
        self.text(x, y + size * 0.36, letter, size=size, anchor="middle", weight="bold", fill="#fff")

    def box(self, x: float, y: float, w: float, h: float, title, sub: list | None = None, fill: str = "#fff",
            stroke: str = "#000", sw: float = 2.5, dash: str | None = None, tsize: float = 27, ssize: float = 25, rx: float = 8) -> None:
        """Block with a bold title (str or rich segments) and optional sub lines, vertically centred."""
        self.rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, dash=dash, rx=rx)
        sub = sub or []
        total = tsize + sum(ssize * 1.25 for _ in sub)
        cy = y + (h - total) / 2 + tsize * 0.8
        maxw = w - 14
        if isinstance(title, str):
            self.text(x + w / 2, cy, title, size=tsize, anchor="middle", weight="bold", maxw=maxw)
        else:
            self.rich(x + w / 2, cy, title, size=tsize, anchor="middle", maxw=maxw)
        for s in sub:
            cy += ssize * 1.25
            if isinstance(s, str):
                self.text(x + w / 2, cy, s, size=ssize, anchor="middle", maxw=maxw)
            else:
                self.rich(x + w / 2, cy, s, size=ssize, anchor="middle", maxw=maxw)

    def render(self) -> str:
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w:g}" height="{self.h:g}" viewBox="0 0 {self.w:g} {self.h:g}">\n'
                + (f"<!--\n{escape(self.comment).replace(chr(45) * 2, chr(45) + chr(8203) + chr(45))}\n-->\n" if self.comment else "")
                + f'<rect x="0" y="0" width="{self.w:g}" height="{self.h:g}" fill="#fff"/>\n')
        return head + "\n".join(self.parts) + "\n</svg>\n"

    def report(self) -> int:
        for w in self.warnings:
            print("[WARN]", w, file=sys.stderr)
        return len(self.warnings)
