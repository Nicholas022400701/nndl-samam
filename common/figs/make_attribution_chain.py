#!/usr/bin/env python3
"""mech/figs/r1_attribution_chain.svg — R1 gap-attribution chain (final appendix + deck).

Coordinator spec (2026-09-29 03:0xZ): black-and-white plus the one red used in the method figure; a chain from the
observation (released x8 at 512² is not near the paper row) through one box per candidate (1)-(4)/(3b), each with a
status (ruled out / holds, limited / undetermined), the kernel(s) it rests on and key numbers restricted to the three
columns fixed in war-room §8 (LPIPS / FID / ArtFID); bottom bar "main conclusion unchanged". Wording follows
results/r1/gap_attribution.md §6 (and §3 for the candidate verdicts); the 256² box says "post-hoc variant, needs author
confirmation". Every text >= 25 px (7 pt when the 1600 px canvas is printed at 0.95 text width). Box heights are
measured from the wrapped text (two passes), so the script must end with 0 warnings.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svgkit import Canvas, text_width  # noqa: E402

SRC = """src (all in Nicholas022400701/nndl-samam, main @cca2148 unless noted):
  results/r1/gap_attribution.md §0 one-liner, §2 table, §3 candidates (1)-(4)/(3b), §6 suggested wording (coordinator wording 09-29 00:1xZ / 02:4xZ)
  observation numbers: results/r1/baselines_512.json rows.samam (lab-quartz-02, own 800 pairs, 40 refs); results/r1/styleid_set_512.json rows.samam_x8
    (lab-quartz-04, StyleID 20x40); results/r1/protocol_set_512.json rows.samam_x8__upstream_default (lab-quartz-05, TEST/test_image.py argparse defaults)
  (2) results/r1/pool_scan_512.json ranking.fid_fixed_800_vs_first_references + paired_bootstrap (lab-quartz-03)
  (4) paper/paper_facts.md §11.3 (D): SaMam Table 1 vs StyleID Table 1, 6 shared baselines, 24/24 cells differ; §11.4 p.7 §4.2 sentence on official code
  (3a) results/r1/styleid_set_512.json rows + criteria_result.closeness_to_image_source_rows (lab-quartz-04)
  (3b) results/r1/protocol_set_512.json rows.samam_x8__content_256 (lab-quartz-05) + results/r1/variant_set_256.json rows.stytr2 (lab-quartz-06)
  (1) results/r3/lab_summary.json checkpoint_metadata (C, lab-lynx-02) vs paper/paper_facts.md §4/§9, as quoted in gap_attribution §3 (1)
  paper rows: paper/paper_facts.md §7 (Table 1): SaMam 0.3884 / 17.946 / 26.305 ; StyTR2 0.4992 / 25.204 / 39.285 (LPIPS / FID / ArtFID)
  conclusion: paired LPIPS x8 - StyTR2 / x8 - AdaIN: own 800 pairs -0.0663 (win 0.960) / -0.1467 (0.9975) [baselines_512.json paired.comparisons];
    StyleID set -0.0599 (0.918) / -0.1230 (0.969) [variant_set_256.json reference block from lab-quartz-04 pairs];
    256² variant -0.0788 (0.984) / -0.1431 (0.996) [variant_set_256.json criteria_result.paired]"""

RED = "#c0392b"
S = 25          # body font
H = 27          # header font
LEAD = 32       # body line spacing
HLEAD = 34      # header line spacing
PAD = 14        # box padding
W, GAP, VGAP = 1600, 30, 40
COLW = (W - 2 * GAP - 2 * GAP) // 3        # 3 columns of 493 with 30 px gaps inside a 30 px margin
COLX = [GAP, GAP + COLW + GAP, GAP + 2 * (COLW + GAP)]


def wrap(s: str, size: float, maxw: float, weight: str = "normal", italic: bool = False,
         first_maxw: float | None = None) -> list[str]:
    """Greedy word wrap; the first line may have its own (smaller) width so text can flow beside a chip."""
    words, lines, cur = s.split(" "), [], ""
    limit = first_maxw if first_maxw is not None else maxw
    for w in words:
        trial = (cur + " " + w).strip()
        if text_width(trial, size, weight, italic) <= limit or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
            limit = maxw
    if cur:
        lines.append(cur)
    return lines


def chip(c: Canvas, x_right: float, y: float, kind: str) -> float:
    """Status chip anchored at its top-right corner; returns its width."""
    label = {"out": "ruled out", "holds": "holds (limited)", "undet": "undetermined"}[kind]
    w = text_width(label, S, "bold") + 28
    x = x_right - w
    if kind == "out":
        c.rect(x, y, w, 36, fill="#000", stroke="#000", sw=2, rx=18)
        c.text(x + w / 2, y + 26, label, size=S, anchor="middle", weight="bold", fill="#fff")
    elif kind == "holds":
        c.rect(x, y, w, 36, fill="#fff", stroke=RED, sw=3, rx=18)
        c.text(x + w / 2, y + 26, label, size=S, anchor="middle", weight="bold", fill=RED)
    else:
        c.rect(x, y, w, 36, fill="#fff", stroke="#000", sw=2, dash="7,5", rx=18)
        c.text(x + w / 2, y + 26, label, size=S, anchor="middle", weight="bold")
    return w


def paragraphs(c: Canvas, x: float, yy: float, maxw: float, paras: list[tuple[str, str]]) -> float:
    for text, colour in paras:
        for line in wrap(text, S, maxw):
            c.text(x, yy, line, size=S, fill=colour)
            yy += LEAD
        yy += 6
    return yy - 6


def candidate(c: Canvas, x: float, y: float, w: float, h: float | None, header: str, evidence: str, status: str,
              paras: list[tuple[str, str]]) -> float:
    """Candidate box: header (bold) flowing beside the status chip, evidence line (kernel names, italic), rule,
    wrapped paragraphs. Returns the height needed; draws the frame only when h is given."""
    if h is not None:
        c.rect(x, y, w, h, fill="#fff", sw=2.5, rx=10)
    cw = chip(c, x + w - PAD, y + PAD, status)
    maxw = w - 2 * PAD
    yy = y + PAD + 27
    for line in wrap(header, H, maxw, "bold", first_maxw=maxw - cw - 12):
        c.text(x + PAD, yy, line, size=H, weight="bold")
        yy += HLEAD
    yy += 2
    for line in wrap(evidence, S, maxw, italic=True):
        c.text(x + PAD, yy, line, size=S, italic=True)
        yy += LEAD
    c.line(x + PAD, yy - 14, x + w - PAD, yy - 14, sw=1.2, stroke="#888")
    yy = paragraphs(c, x + PAD, yy + 6, maxw, paras)
    need = yy - y + PAD - 4
    if h is not None and need > h + 0.5:
        c.warnings.append(f"box overflow by {need - h:.0f}px: {header!r}")
    return need


def observation(c: Canvas, x: float, y: float, w: float, h: float | None) -> float:
    if h is not None:
        c.rect(x, y, w, h, fill="#f3f3f3", sw=2.5, rx=10)
    maxw = w - 2 * PAD
    yy = y + PAD + 27
    for line in wrap("Observation at 512²: released x8 weights vs paper Table 1 SaMam row 0.388 / 17.9 / 26.3 (LPIPS / FID / ArtFID)",
                     H, maxw, "bold"):
        c.text(x + PAD, yy, line, size=H, weight="bold")
        yy += HLEAD
    yy += 4
    cols = [
        ("Own 800 pairs, 40 refs · lab-quartz-02", "0.468 / 23.99 / 36.69", "Δ vs paper +0.080 / +6.0 / +10.4"),
        ("StyleID public 20×40 set · lab-quartz-04", "0.485 / 21.33 / 33.15", "Δ vs paper +0.096 / +3.4 / +6.8"),
        ("Same set, upstream default input protocol (style 256, content 512²) · lab-quartz-05",
         "0.465 / 21.1 / 32.4", "Δ vs paper +0.077 / +3.2 / +6.1"),
    ]
    colw = (maxw - 2 * 24) / 3
    ymax = yy
    for i, (label, nums, delta) in enumerate(cols):
        cx = x + PAD + i * (colw + 24)
        yc = yy
        for line in wrap(label, S, colw, italic=True):
            c.text(cx, yc, line, size=S, italic=True)
            yc += LEAD
        for line in wrap(nums, S, colw) + wrap(delta, S, colw):
            c.text(cx, yc, line, size=S)
            yc += LEAD
        ymax = max(ymax, yc)
    yy = ymax + 4
    yy = paragraphs(c, x + PAD, yy, maxw, [
        ("→ not close (tolerance |Δ| ≤ 0.02 / 2.0 / 3.0) under any 512² protocol we could build; the paper states neither "
         "the evaluation resolution nor the image set behind Table 1.", "#000")])
    need = yy - y + PAD - 4
    if h is not None and need > h + 0.5:
        c.warnings.append(f"observation overflow {need - h:.0f}px")
    return need


def conclusion(c: Canvas, x: float, y: float, w: float, h: float | None) -> float:
    if h is not None:
        c.rect(x, y, w, h, fill="#fff", stroke="#000", sw=3, rx=10)
    maxw = w - 2 * PAD
    yy = y + PAD + 27
    first = "Main conclusion unchanged: "
    fw = text_width(first, H, "bold")
    c.text(x + PAD, yy, first, size=H, weight="bold")
    body = ("at 512² the released x8 has lower paired LPIPS than StyTR² and AdaIN on both image sets "
            "(x8 − StyTR² −0.066 / win 96 % on our 800 pairs, −0.060 / 91.8 % on the StyleID set; x8 − AdaIN −0.147 / 99.8 %, "
            "−0.123 / 96.9 %) and does not lead on FID / ArtFID; the LPIPS lead also holds under the 256² variant "
            "(−0.079 / 98.4 %, −0.143 / 99.6 %; lab-quartz-06).")
    lines = wrap(body, S, maxw, first_maxw=maxw - fw)
    c.text(x + PAD + fw, yy, lines[0], size=S)
    for line in lines[1:]:
        yy += LEAD
        c.text(x + PAD, yy, line, size=S)
    need = yy - y + PAD
    if h is not None and need > h + 0.5:
        c.warnings.append(f"conclusion overflow {need - h:.0f}px")
    return need


CANDS = {
    "(2)": dict(header="(2) Reference-pool size", status="out",
                evidence="lab-quartz-03 · four networks, one pool, 40 / 200 / 1000 reference images",
                paras=[("x8 FID 28.40 / 19.78 / 15.64 with 40 / 200 / 1000 references — the highest of the four networks at "
                        "every pool size; paired bootstrap P(x8 FID < StyTR²) = 0.0 at every pool size.", "#000"),
                       ("→ pool size shifts the FID / ArtFID level, not the order: excluded.", "#000")]),
    "(4)": dict(header="(4) Baseline rows copied, not re-tested?", status="out",
                evidence="paper_facts §11 (D) · no kernel needed",
                paras=[("SaMam Table 1 StyleID row 0.4803 / 24.488 / 37.730 ≠ StyleID's own Table 1 row 0.5055 / 18.131 / 28.801 "
                        "(6 shared baselines: 24 / 24 cells differ); the paper says it ran the baselines' official code with "
                        "default configurations.", "#000"),
                       ("→ rows were re-tested, not copied: excluded.", "#000")]),
    "(3a)": dict(header="(3a) Image source", status="undet",
                 evidence="lab-quartz-04 · StyleID public 20×40 set, same protocol and scale as the paper",
                 paras=[("x8 0.4845 / 21.33 / 33.15, still Δ +0.096 / +3.4 / +6.8 vs the paper row: the new source shifts all "
                         "four networks together; the gap stays.", "#000"),
                        ("Our StyTR² matches StyleID's self-report (LPIPS 0.5445 exact, FID +0.26) → the pipeline agrees with the "
                         "public protocol; the paper's StyTR² row 0.4992 / 25.204 / 39.285 matches neither.", "#000"),
                        ("→ the paper's 800 pairs ≠ the public set and are unpublished: not excluded.", "#000")]),
    "(1)": dict(header="(1) Released weights ≠ reported training config", status="undet",
                evidence="lab-lynx-02 (C) · fields read from the released checkpoints",
                paras=[("x8 ckpt: 200k iterations, λs 7 / λc 7 / λ1 70 / λ2 1, patch 8; paper: 1M, 10 / 1 / 1 / 50, patch 4 "
                        "(2 fields equal, 6 differ) — a fact.", "#000"),
                       ("→ whether it explains the metric gap cannot be decided (no weights with the paper's config exist); "
                        "under the 256² variant it is not needed.", "#000")]),
    "(3b)": dict(header="(3b) Evaluation protocol: 256² output variant", status="holds",
                 evidence="lab-quartz-05 (x8 / x4) + lab-quartz-06 (four networks in one session, three pre-registered questions)",
                 paras=[("Content, output and metrics at 256²: x8 0.389 / 19.2 / 28.1 vs paper 0.388 / 17.9 / 26.3 — inside the "
                         "pre-set tolerance. Upstream default protocol at 512²: 0.465 / 21.1 / 32.4 — not close.", "#000"),
                        ("Same variant, StyTR²: 0.468 / 18.0 / 27.9 vs its paper row 0.499 / 25.2 / 39.3 — not close → the variant "
                         "fits the three columns of the SaMam x8 row only; it does not extend to the baseline rows and is not "
                         "the protocol of the whole table.", "#000"),
                        ("post-hoc variant, needs author confirmation", RED)]),
}


def main(out: str) -> None:
    # ---- pass 1: measure
    m = Canvas(W, 4000)
    full_w = W - 2 * GAP
    wide_w = COLX[2] + COLW - COLX[1]
    h_obs = observation(m, GAP, 0, full_w, None)
    h_r1 = max(candidate(m, 0, 0, COLW, None, **CANDS[k]) for k in ("(2)", "(4)", "(3a)"))
    h_r2 = max(candidate(m, 0, 0, COLW, None, **CANDS["(1)"]), candidate(m, 0, 0, wide_w, None, **CANDS["(3b)"]))
    h_con = conclusion(m, GAP, 0, full_w, None)
    h_obs, h_r1, h_r2, h_con = (int(v + 0.999) for v in (h_obs, h_r1, h_r2, h_con))
    oy = 70
    r1y = oy + h_obs + VGAP
    r2y = r1y + h_r1 + VGAP
    by = r2y + h_r2 + VGAP
    Htot = by + h_con + GAP
    # ---- pass 2: draw
    c = Canvas(W, Htot, SRC)
    title = "R1 gap attribution: released SaMam x8 vs paper Table 1"
    tw = c.text(GAP, 42, title, size=H, weight="bold")
    lx = W - GAP
    for kind in ("undet", "holds", "out"):
        lx -= chip(c, lx, 18, kind) + 14
    if GAP + tw + 30 > lx:
        c.warnings.append(f"title overlaps legend by {GAP + tw + 30 - lx:.0f}px")
    observation(c, GAP, oy, full_w, h_obs)
    candidate(c, COLX[0], r1y, COLW, h_r1, **CANDS["(2)"])
    candidate(c, COLX[1], r1y, COLW, h_r1, **CANDS["(4)"])
    candidate(c, COLX[2], r1y, COLW, h_r1, **CANDS["(3a)"])
    candidate(c, COLX[0], r2y, COLW, h_r2, **CANDS["(1)"])
    candidate(c, COLX[1], r2y, wide_w, h_r2, **CANDS["(3b)"])
    conclusion(c, GAP, by, full_w, h_con)
    # ---- chain arrows: observation -> (2) -> (4) -> (3a) -> (3b) -> (1) -> conclusion
    c.arrow(COLX[0] + COLW / 2, oy + h_obs, COLX[0] + COLW / 2, r1y)
    ym1 = r1y + h_r1 / 2
    c.arrow(COLX[0] + COLW, ym1, COLX[1], ym1)
    c.arrow(COLX[1] + COLW, ym1, COLX[2], ym1)
    c.arrow(COLX[2] + COLW / 2, r1y + h_r1, COLX[2] + COLW / 2, r2y)
    ym2 = r2y + h_r2 / 2
    c.arrow(COLX[1], ym2, COLX[0] + COLW, ym2)
    c.arrow(COLX[0] + COLW / 2, r2y + h_r2, COLX[0] + COLW / 2, by)
    n = c.report()
    svg = c.render()
    Path(out).write_text(svg, encoding="utf-8")
    print(f"wrote {out} ({W}x{Htot}, {len(svg)} chars, {n} warnings)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mech/figs/r1_attribution_chain.svg")
