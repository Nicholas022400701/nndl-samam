#!/usr/bin/env python3
"""SVG -> vector PDF with headless Chromium (fallback when rsvg-convert / inkscape are absent).
usage: python3 svg2pdf_chromium.py in.svg out.pdf"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def size_px(svg: str) -> tuple[float, float]:
    def one(name: str) -> float | None:
        m = re.search(rf'<svg[^>]*\s{name}="([\d.]+)(px|mm|cm|in|pt)?"', svg)
        if not m:
            return None
        v, u = float(m.group(1)), m.group(2) or "px"
        return v * {"px": 1, "mm": 96 / 25.4, "cm": 96 / 2.54, "in": 96, "pt": 96 / 72}[u]
    w, h = one("width"), one("height")
    if w is None or h is None:
        vb = re.search(r'viewBox="([\d.\s-]+)"', svg)
        _, _, vw, vh = (float(x) for x in vb.group(1).split())
        w, h = w or vw, h or vh
    return w, h


def main(src: str, dst: str) -> None:
    svg = Path(src).read_text(encoding="utf-8")
    w, h = size_px(svg)
    body = svg[svg.index("<svg"):]
    html = (f'<!doctype html><html><head><meta charset="utf-8"><style>@page{{size:{w:.2f}px {h:.2f}px;margin:0}}'
            f'html,body{{margin:0;padding:0;width:{w:.2f}px;height:{h:.2f}px;overflow:hidden}}svg{{display:block;width:{w:.2f}px;height:{h:.2f}px}}'
            f'</style></head><body>{body}</body></html>')
    with tempfile.TemporaryDirectory() as td:
        page = Path(td) / "page.html"
        page.write_text(html, encoding="utf-8")
        out = Path(dst).resolve()
        cmd = ["chromium", "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
               f"--print-to-pdf={out}", page.resolve().as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    print(f"{src} -> {dst} ({w:.0f} x {h:.0f} px)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
