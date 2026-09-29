#!/usr/bin/env python3
"""mech/figs/r1_attribution_chain_compact.svg — compact R1 gap-attribution figure for the final report (fig:attrib).

Coordinator spec (2026-09-29 03:3xZ): the full chain figure (r1_attribution_chain.svg) can only be set at 0.6 text
width in the final report, which prints at about 5 pt; this compact version is designed for 0.75 text width
(17 cm text width -> 12.7 cm figure width). Canvas 1000 px wide, so 1 px = 0.127 mm = 0.36 pt: body 20 px = 7.2 pt,
titles 24 px = 8.6 pt, chip labels 20 px bold = 7.2 pt. Height / width <= 0.6. Visible words <= 70, English only,
no job slugs or platform names, at most two readings per box. Content: observation + four candidate boxes (title,
one test line of <= 8 words, status chip ruled out / holds, limited / undecided) + main-conclusion bar, same reading as
r1_attribution_chain.svg and results/r1/gap_attribution.md §6:
  (2) reference pool  -> ruled out   (pool_scan_512.json: x8 FID order unchanged at 40 / 200 / 1000 references)
  (4) copied rows     -> ruled out   (paper_facts.md §11: SaMam Table 1 StyleID row differs from StyleID's own table)
  (3) image set / protocol -> holds, limited (protocol_set_512 / variant_set_256: 512² protocols not close, 256² output
      variant fits the x8 row only; post hoc, needs the authors' confirmation)
  (1) released weights vs paper config -> undecided (lab_summary checkpoint_metadata: 6 of 8 compared fields differ;
      not required once the 256² variant explains the three columns)
  main conclusion unchanged: paired LPIPS of x8 below StyTR² and AdaIN at 512² and at the 256² variant; FID / ArtFID
      never ahead (baselines_512 / styleid_set_512 / variant_set_256 paired blocks).
Colours and chip styles follow r1_attribution_chain.svg (black and white + #c0392b). Text stays as <text> so that
paper/figs/svg2pdf_chromium.py converts it to a PDF with embedded fonts.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import svgkit  # noqa: E402

svgkit.MIN_FONT = 19.0   # 19 px = 6.8 pt at 12.7 cm; the coordinator's floor for this figure
from svgkit import Canvas, text_width  # noqa: E402

RED = "#c0392b"
W, M = 1000, 20
B, T, LEAD = 20, 24, 26          # body px, title px, body line spacing

SRC = __doc__


def wrap(s: str, size: float, maxw: float, weight: str = "normal", first_maxw: float | None = None) -> list[str]:
    words, lines, cur = s.split(" "), [], ""
    limit = first_maxw if first_maxw is not None else maxw
    for w in words:
        trial = (cur + " " + w).strip()
        if text_width(trial, size, weight) <= limit or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur, limit = w, maxw
    if cur:
        lines.append(cur)
    return lines


def chip(c: Canvas, x_right: float, y: float, kind: str) -> float:
    label = {"out": "ruled out", "holds": "holds, limited", "undet": "undecided"}[kind]
    w = text_width(label, B, "bold") + 24
    x = x_right - w
    if kind == "out":
        c.rect(x, y, w, 32, fill="#000", stroke="#000", sw=2, rx=16)
        c.text(x + w / 2, y + 23, label, size=B, anchor="middle", weight="bold", fill="#fff")
    elif kind == "holds":
        c.rect(x, y, w, 32, fill="#fff", stroke=RED, sw=2.5, rx=16)
        c.text(x + w / 2, y + 23, label, size=B, anchor="middle", weight="bold", fill=RED)
    else:
        c.rect(x, y, w, 32, fill="#fff", stroke="#000", sw=2, dash="6,4", rx=16)
        c.text(x + w / 2, y + 23, label, size=B, anchor="middle", weight="bold")
    return w


def cell(c: Canvas, x: float, y: float, w: float, h: float, title: str, test: str, status: str,
         note: str | None = None) -> None:
    c.rect(x, y, w, h, fill="#fff", sw=2, rx=8)
    cw = chip(c, x + w - 10, y + 10, status)
    c.text(x + 12, y + 36, title, size=T, weight="bold", maxw=w - 24 - cw - 10)
    c.text(x + 12, y + 66, test, size=B, maxw=w - 24)
    if note:
        c.text(x + 12, y + 92, note, size=B, fill=RED, maxw=w - 24)


CELLS = [
    ("(2) Reference pool", "x8 FID rank stable, 40–1000 refs", "out", None),
    ("(4) Copied rows?", "StyleID row ≠ its own paper", "out", None),
    ("(3) Image set/protocol", "512² misses · 256² variant fits", "holds", "post hoc, needs authors' confirmation"),
    ("(1) Released weights", "6/8 fields ≠ paper; not required at 256²", "undet", None),
]
OBS = "Released x8 at 512² misses the paper's row"
CONCL_HEAD = "Main conclusion unchanged: "
CONCL_BODY = "LPIPS below StyTR²/AdaIN at both resolutions; FID/ArtFID not ahead"


def main(out: str) -> None:
    full = W - 2 * M
    obs_h, gap_arrow = 56, 28
    row1_h, row2_h, grid_gap, frame_pad = 80, 106, 16, 12
    oy = M
    fy = oy + obs_h + gap_arrow                       # frame top
    gy1 = fy + frame_pad
    gy2 = gy1 + row1_h + grid_gap
    fh = frame_pad + row1_h + grid_gap + row2_h + frame_pad
    by = fy + fh + gap_arrow                          # conclusion top
    # conclusion height from wrapped text
    hw = text_width(CONCL_HEAD, T, "bold")
    lines = wrap(CONCL_BODY, B, full - 24, first_maxw=full - 24 - hw)
    if len(lines) > 1 and "; " in CONCL_BODY:          # prefer the natural break at the semicolon
        a, b_ = CONCL_BODY.split("; ", 1)
        lines = [a + ";", b_]
    concl_h = 36 + LEAD * (len(lines) - 1) + 14
    Htot = by + concl_h + M
    c = Canvas(W, Htot, SRC)
    # observation
    c.rect(M, oy, full, obs_h, fill="#f3f3f3", sw=2, rx=8)
    c.text(M + 12, oy + 37, OBS, size=T, weight="bold", maxw=full - 24)
    c.arrow(W / 2, oy + obs_h, W / 2, fy, sw=2, head_len=10)
    # candidate frame + 2x2 grid
    c.rect(M, fy, full, fh, fill="#fff", stroke="#999", sw=1.5, dash="8,6", rx=12)
    cw_ = (full - 2 * frame_pad - grid_gap) / 2
    cx = [M + frame_pad, M + frame_pad + cw_ + grid_gap]
    cell(c, cx[0], gy1, cw_, row1_h, *CELLS[0])
    cell(c, cx[1], gy1, cw_, row1_h, *CELLS[1])
    cell(c, cx[0], gy2, cw_, row2_h, *CELLS[2])
    cell(c, cx[1], gy2, cw_, row2_h, *CELLS[3])
    c.arrow(W / 2, fy + fh, W / 2, by, sw=2, head_len=10)
    # conclusion
    c.rect(M, by, full, concl_h, fill="#fff", stroke="#000", sw=2.5, rx=8)
    c.text(M + 12, by + 36, CONCL_HEAD, size=T, weight="bold")
    c.text(M + 12 + hw, by + 36, lines[0], size=B)
    for i, line in enumerate(lines[1:], 1):
        c.text(M + 12, by + 36 + LEAD * i, line, size=B)
    n = c.report()
    svg = c.render()
    Path(out).write_text(svg, encoding="utf-8")
    # ---- self-checks: words, readings, CJK, aspect
    texts = re.findall(r"<text[^>]*>([^<]*)</text>", svg)
    tokens = " ".join(texts).split()
    words = [t for t in tokens if re.search(r"[A-Za-z]", t)]
    cjk = re.findall(r"[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]", svg)
    print(f"wrote {out} ({W}x{Htot}, ratio {Htot / W:.3f}, {len(svg)} chars, {n} warnings)")
    print(f"visible tokens {len(tokens)} (words with letters {len(words)}, numeric/symbol tokens {len(tokens) - len(words)}); CJK {len(cjk)}")
    sizes = sorted({float(s) for s in re.findall(r"font-size:([0-9.]+)px", svg)})
    print("font sizes px:", sizes, "-> pt at 12.7 cm:", [round(s * 0.36, 2) for s in sizes])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mech/figs/r1_attribution_chain_compact.svg")
