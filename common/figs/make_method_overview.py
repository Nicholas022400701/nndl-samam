#!/usr/bin/env python3
"""mech/figs/method_overview.svg — SaMam architecture drawn from the paper text + Chernobyllight/SaMam @b0911ac.

Spec (D, 2026-09-29 02:3xZ): 1600 x ~650-770 px, English labels, every text >= 25 px (>= 7 pt at 0.95 text width),
black-and-white legible, no conclusions in the figure. Content: (1) top-level data flow, (2) SAVSSM internals,
(3) the four style-injection points (one colour), (4) ablation markers (a)-(e), (5) zigzag vs raster inset,
(6) loss box without numbers. Everything drawn is either stated in the paper text (paper/paper_facts.md §2/§2.1)
or read off the upstream code at the file:line given in SRC; nothing else is drawn.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svgkit import Canvas  # noqa: E402

SRC = """src (Chernobyllight/SaMam @b0911ac unless noted):
  MODEL/SaMam_model.py:13-17 defaults nVSSMs=2 nSAVSSMs=2 nSAVSSGs=2 embed_dim=256 patch_size=8 (x4 weights: 4) representation_dim=64 d_state=16
  MODEL/SaMam_model.py:28-39 content / style encoder = PatchEmbedNN -> VSSM x nVSSMs -> LoE (two encoders, same structure, separate weights)
  MODEL/SaMam_model.py:42 global_embedder = GlobalStyleEncoder(style features) -> style code z ; :45-49 SAVSSG x nSAVSSGs ; :52-57 Decoder_NN (patch 8) / Decoder_NN_x4 (patch 4)
  MODEL/SaMam_model.py:63-74 forward: content_f, style_f -> z -> SAVSSGs(content_f, z) -> decoder
  ARCHI/Patch_EmbedNN.py:11 Conv2d(3, 256, kernel_size=patch_size, stride=patch_size)
  ARCHI/VSSM.py:19-36 SS2D_encoder on the patch grid + residual
  ARCHI/archi_utils.py:54-175 get_permute_order: four snake ("zigzag") scans o1..o4 starting at the four corners (the 4x4 paths drawn in the inset are get_permute_order(4,4))
  ARCHI/SS2D_Encoder.py:172 and ARCHI/SAVSSM/SS2D_Decoder.py:144 use get_permute_order
  ARCHI/LoE.py:24-35 conv3x3 -> GELU -> conv3x3 -> ChannelAttention, residual
  ARCHI/StyleEmbedder.py:5-47 GlobalStyleEncoder: convs + pooling -> Linear -> z (representation_dim x 3 x 3)
  ARCHI/SAVSSG.py:22-44 SAVSSM x nSAVSSMs -> residual add of the group input -> LoE
  ARCHI/SAVSSM/SAVSSM.py:24-49 branch 1 = SAIN(x, z) -> SS2D(., z) ; branch 2 = SCM(z) channel gate on the block input ; sum
  ARCHI/SAVSSM/SS2D_Decoder.py:178-197 in_proj (Linear C->E) -> SConv(., z) -> SiLU -> forward_core_S7 -> sum of the four paths -> SAIN(., z) -> out_proj (Linear E->C)
  ARCHI/SAVSSM/SS2D_Decoder.py:86-99,157-159 A_logs_generate(z), Ds_generate(z): A and D predicted from z ; dts/Bs/Cs from the input via x_proj (as in S6)
  ARCHI/SAVSSM/common/SAIN.py:4-44 SRAdaIN = InstanceNorm2d(affine=False) * gamma(z) + beta(z)
  ARCHI/SAVSSM/common/SCM.py:3-22 conv(z) -> PReLU -> conv1x1 -> Sigmoid channel coefficients, multiplied onto the block input
  ARCHI/Decoder.py:11-41 Decoder_NN: 3 x (Upsample x2 nearest + conv3x3 + ReLU) 256->128->64->32->3 ; Decoder_NN_x4: 2 upsamples
  TRAIN/lightning_module/lightningmodel.py:90-99 Icc = model(c, c), Iss = model(s, s) ; LOSS/losses.py:124-134 identity losses (pixel + VGG features)
  loss formula as written in the paper text (paper/paper_facts.md §2.1): L = L_c + lambda_s L_s + lambda_id1 L_id1 + lambda_id2 L_id2 ; VGG-19 features ; no weights drawn on purpose
ablation markers (B, train/lab/variants.py @ this repo): (a) raster_order replaces get_permute_order in SS2D_Encoder and SS2D_Decoder (all scans);
  (b) noloe: every LoE -> Identity ; (c) plainin: every SRAdaIN -> plain InstanceNorm ; (d) patch 8 -> 4 (PatchEmbedNN stride and Decoder_NN_x4) ;
  (e) identity terms off / (e') identity terms off after N steps (train_job --identity, --identity-off-step)"""

STYLE = "#c0392b"          # style-injection colour (prints as mid grey; always dashed)
DASH = "9,6"
GROUP_DASH = "12,7"
FILL_GROUP = "#f3f3f3"
TS, SS = 27, 25            # title / sub font sizes (px)


def sub(base: str, s: str, italic_base: bool = True) -> list[tuple[str, str]]:
    return [(base, "i" if italic_base else ""), (s, "isub" if italic_base else "sub")]


def ec() -> list[tuple[str, str]]:
    return sub("E", "c")


def es() -> list[tuple[str, str]]:
    return sub("E", "s")


def grid_path(c: Canvas, x: float, y: float, cell: float, order: list[tuple[int, int]], jumps: bool = False) -> None:
    n = 4
    for i in range(n):
        for j in range(n):
            c.rect(x + j * cell, y + i * cell, cell, cell, fill="#fff", sw=0.8, rx=0)
    pts = [(x + j * cell + cell / 2, y + i * cell + cell / 2) for i, j in order]
    if not jumps:
        c.polyline(pts, sw=2.2, head=True, head_len=9)
        return
    # raster: solid within a row/column, dotted return jumps between consecutive rows/columns
    for k in range(len(pts) - 1):
        (i0, j0), (i1, j1) = order[k], order[k + 1]
        wrap = abs(i1 - i0) + abs(j1 - j0) > 1
        c.line(*pts[k], *pts[k + 1], sw=1.2 if wrap else 2.2, dash="3,3" if wrap else None, stroke="#666" if wrap else "#000")
    c.head(pts[-2], pts[-1], "#000", 9)


# get_permute_order(4, 4) from ARCHI/archi_utils.py (printed 2026-09-29; snake scans starting at the four corners)
ZIGZAG = [
    [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (1, 2), (1, 1), (1, 0), (2, 0), (2, 1), (2, 2), (2, 3), (3, 3), (3, 2), (3, 1), (3, 0)],
    [(3, 3), (3, 2), (3, 1), (3, 0), (2, 0), (2, 1), (2, 2), (2, 3), (1, 3), (1, 2), (1, 1), (1, 0), (0, 0), (0, 1), (0, 2), (0, 3)],
    [(0, 3), (1, 3), (2, 3), (3, 3), (3, 2), (2, 2), (1, 2), (0, 2), (0, 1), (1, 1), (2, 1), (3, 1), (3, 0), (2, 0), (1, 0), (0, 0)],
    [(3, 0), (2, 0), (1, 0), (0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 2), (2, 2), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3)],
]
RASTER_ROW = [(i, j) for i in range(4) for j in range(4)]          # train/lab/variants.py raster_order: row-major
RASTER_COL = [(i, j) for j in range(4) for i in range(4)]          # column-major (the reversed pair is not drawn)


def main(out: str) -> None:
    c = Canvas(1600, 770, SRC)
    # ================= row 1: top-level data flow ====================================================================
    # inputs
    c.box(20, 86, 105, 70, sub("I", "c"), ["content"])
    c.box(20, 236, 105, 70, sub("I", "s"), ["style"])
    c.arrow(125, 121, 150, 121)
    c.arrow(125, 271, 150, 271)
    # encoder groups (dashed) with the three blocks each
    for gy, title, note in ((50, "Content Mamba Encoder", None), (200, "Style Mamba Encoder", "(same layout)")):
        c.rect(150, gy, 500, 110, fill="#fff", dash=GROUP_DASH, sw=2.2, rx=12)
        c.text(162, gy + 30, title, size=TS, weight="bold")
        if note:
            c.text(638, gy + 30, note, size=SS, anchor="end", italic=True)
        by = gy + 42
        c.box(165, by, 190, 62, "Patch Embed", ["p×p, stride p"])
        c.tag(355, by + 62, "d")
        c.arrow(355, by + 31, 385, by + 31)
        c.box(385, by, 130, 62, "VSSM ×2", ["SS2D"])
        c.tag(515, by + 62, "a")
        c.arrow(515, by + 31, 545, by + 31)
        c.box(545, by, 90, 62, "LoE")
        c.tag(635, by + 62, "b")
    # E_c / E_s into the decoder
    c.polyline([(650, 123), (690, 123), (690, 153), (750, 153)])
    c.rich(668, 110, ec(), size=SS, anchor="middle")
    c.arrow(650, 271, 750, 271)
    c.rich(690, 258, es(), size=SS, anchor="middle")
    # decoder group
    c.rect(720, 50, 400, 265, fill="#fff", dash=GROUP_DASH, sw=2.2, rx=12)
    c.text(732, 80, "Style-aware Mamba Decoder", size=TS, weight="bold", maxw=376)
    c.rect(735, 90, 370, 117, fill=FILL_GROUP, sw=1.8, rx=10)
    c.text(747, 116, "SAVSSG ×2", size=TS, weight="bold")
    c.box(750, 122, 200, 62, "SAVSSM ×2", ["see below"])
    c.tag(750, 184, "c")
    c.tag(950, 184, "a")
    c.arrow(950, 153, 1000, 153)
    c.box(1000, 122, 90, 62, "LoE")
    c.tag(1090, 184, "b")
    c.box(750, 240, 200, 62, "Embedder", [es() + [(" → ", ""), ("z", "i")]])
    c.arrow(850, 240, 850, 186, stroke=STYLE, dash=DASH)
    c.rich(862, 229, [("z", "i"), (": 4 injection points", "")], size=SS, fill=STYLE)
    # SAVSSG stack -> lightweight decoder -> output
    c.arrow(1105, 153, 1150, 153)
    c.box(1150, 122, 160, 62, "Decoder", ["↑p, conv"])
    c.tag(1310, 184, "d")
    c.arrow(1310, 153, 1335, 153)
    c.box(1335, 118, 95, 70, sub("I", "cs"), ["output"])
    # scan-order inset
    ix = 1450
    c.text(ix + 70, 62, "Scan order", size=SS, weight="bold", anchor="middle", maxw=140)
    c.text(ix + 70, 94, "zigzag", size=SS, anchor="middle")
    for k, order in enumerate(ZIGZAG):
        gx, gy = ix + 20 + (k % 2) * 60, 104 + (k // 2) * 60
        grid_path(c, gx, gy, 12, order)
    c.text(ix + 70, 245, "raster (a)", size=SS, anchor="middle")
    grid_path(c, ix + 20, 255, 12, RASTER_ROW, jumps=True)
    grid_path(c, ix + 80, 255, 12, RASTER_COL, jumps=True)
    # ================= row 2: SAVSSM internals =======================================================================
    px, py, pw, ph = 30, 375, 1250, 347
    c.rect(px, py, pw, ph, fill="#fff", dash=GROUP_DASH, sw=2.2, rx=12)
    c.text(45, 405, "SAVSSM (one block)", size=TS, weight="bold")
    # style-code rail
    rail_y = 435
    c.line(55, rail_y, 1255, rail_y, stroke=STYLE, dash=DASH)
    c.rich(1255, 427, [("style code ", ""), ("z", "i"), (" = Embedder(", "")] + es() + [(")", "")], size=SS, anchor="end", fill=STYLE)
    # chain
    cy0, bh = 545, 65
    ym = cy0 + bh / 2
    c.rich(110, ym + 9, ec(), size=SS, anchor="middle")
    c.arrow(135, ym, 160, ym)
    c.box(160, cy0, 100, bh, "SAIN")
    c.tag(260, cy0 + bh, "c")
    c.arrow(260, ym, 290, ym)
    c.box(290, cy0, 120, bh, "Linear", [[("C → E", "")]])
    c.arrow(410, ym, 440, ym)
    c.box(440, cy0, 120, bh, "SConv", ["+ SiLU"])
    c.arrow(560, ym, 590, ym)
    # S7 stack (four scan paths)
    for k in (3, 2, 1):
        c.rect(590 + 6 * k, cy0 - 25 - 6 * k, 175, bh + 25, fill="#fff", sw=1.8)
    c.box(590, cy0 - 25, 175, bh + 25, "S7 block", ["4 scan paths", [("B, C, Δ from ", ""), ("x", "i")]])
    c.tag(763, cy0 - 23, "a")
    c.arrow(765, ym, 795, ym)
    c.add(f'<circle cx="815" cy="{ym:.1f}" r="20" fill="#fff" stroke="#000" stroke-width="2.5"/>')
    c.text(815, ym + 9, "Σ", size=TS, weight="bold", anchor="middle")
    c.arrow(835, ym, 865, ym)
    c.box(865, cy0, 100, bh, "SAIN")
    c.tag(965, cy0 + bh, "c")
    c.arrow(965, ym, 995, ym)
    c.box(995, cy0, 120, bh, "Linear", [[("E → C", "")]])
    c.arrow(1115, ym, 1145, ym)
    c.circle_op(1165, ym, 20, "+")
    c.arrow(1185, ym, 1225, ym)
    c.text(1232, ym + 9, "out", size=SS)
    # style injections from the rail (four points)
    for x, label, ytop in ((210, "γ, β", cy0), (500, "dw kernel", cy0), (695, "A, D", cy0 - 25 - 18), (915, "γ, β", cy0)):
        c.arrow(x, rail_y, x, ytop, stroke=STYLE, dash=DASH)
        c.text(x + 8, 500 if ytop == cy0 else 480, label, size=SS, fill=STYLE)
    # branch 2: SCM channel gate on the block input
    c.add(f'<circle cx="147" cy="{ym:.1f}" r="4.5" fill="#000"/>')
    c.polyline([(147, ym), (147, 634), (350, 634), (350, 648)])
    c.box(270, 648, 160, 60, "SCM", ["channel gate"])
    c.polyline([(55, rail_y), (55, 678), (270, 678)], stroke=STYLE, dash=DASH)
    c.text(63, 668, "coefficients", size=SS, fill=STYLE)
    c.polyline([(430, 678), (1165, 678), (1165, ym + 20)])
    # I_cs into the loss box
    c.polyline([(1382, 188), (1382, 373)], dash="5,5", head=True)
    # ================= loss box ======================================================================================
    lx, ly, lw, lh = 1300, 375, 275, 347
    c.rect(lx, ly, lw, lh, fill="#fff", dash=GROUP_DASH, sw=2.2, rx=12)
    c.tag(lx + lw - 2, ly + 2, "e")
    c.text(lx + lw / 2, ly + 40, "Loss (VGG-19)", size=TS, weight="bold", anchor="middle", maxw=lw - 14)
    lines = [
        [("L", "i"), (" = ", ""), ("L", "i"), ("c", "isub"), (" + λ", ""), ("s", "sub"), (" ", ""), ("L", "i"), ("s", "isub")],
        [("     + λ", ""), ("id1", "sub"), (" ", ""), ("L", "i"), ("id1", "isub")],
        [("     + λ", ""), ("id2", "sub"), (" ", ""), ("L", "i"), ("id2", "isub")],
        [("identity (e), (e′):", "")],
        [("I", "i"), ("cc", "isub"), (" = G(", ""), ("I", "i"), ("c", "isub"), (", ", ""), ("I", "i"), ("c", "isub"), (")", "")],
        [("I", "i"), ("ss", "isub"), (" = G(", ""), ("I", "i"), ("s", "isub"), (", ", ""), ("I", "i"), ("s", "isub"), (")", "")],
    ]
    yy = ly + 92
    for seg in lines:
        c.rich(lx + 16, yy, seg, size=SS, maxw=lw - 24)
        yy += 38
    # ================= legend ========================================================================================
    ly2 = 752
    c.text(30, ly2, "Ablations:  (a) zigzag → raster   (b) LoE removed   (c) SAIN → IN   (d) patch 8 → 4   (e)(e′) identity loss", size=SS)
    c.arrow(1330, ly2 - 9, 1400, ly2 - 9, stroke=STYLE, dash=DASH)
    c.text(1410, ly2, "style injection", size=SS, fill=STYLE)
    n = c.report()
    Path(out).write_text(c.render(), encoding="utf-8")
    print(f"wrote {out} ({len(c.render())} chars, {n} warnings)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mech/figs/method_overview.svg")
