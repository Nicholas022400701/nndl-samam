# Scan-boundary follow-up: where does the static face come from? (pre-registration, 2026-10-03)

Written by 天才 for 区梓灏 ("talk is cheap, show me your results") before any case output of this follow-up was generated. The commit that adds this file is the lock; the results file records its SHA.

## Question
The 2026-09-30 study (REPORT.md @f37b0ec) showed that the portrait fragment in SaMam's output stays on the raw output's left edge under a horizontal content flip and moves with the content under a vertical flip. Two readings were left open: the fragment is a positional leak of the style image's layout (H-style), or it is produced by the content/scan pathway at the processed tensor's left boundary (H-scan).

## What the code already says (upstream Chernobyllight/SaMam @b0911ac, read 2026-10-03)
`MODEL/SaMam_model.py`: `style_embedding = global_embedder(style_encoder(style))`. `ARCHI/StyleEmbedder.py` (`GlobalStyleEncoder`): three conv+avgpool stages, `AdaptiveAvgPool2d((4, 4))`, flatten, one `Linear` to `representation_dim*3*3`, reshaped to (64, 3, 3). The decoder blocks consume only this tensor: `SRAdaIN` (per-channel gamma/beta), `SConv` (dynamic 3x3 depthwise kernels), `SCM` (channel attention), the style-aware SSM. No spatial style feature map reaches the decoder, so the network cannot copy a region of the style image; any face in the output is synthesised from a 576-number code. H-style is therefore implausible a priori; it is kept as the falsifiable alternative.

## Hypotheses and predictions (locked)
H-scan: the fragment is tied to the left boundary of the tensor the network processes.
- P1 (style flips): flipping the style image horizontally / vertically changes texture but does not move the fragment; it stays on the raw left edge wherever it is still visible. Statistic: rho = mean |y(c,s) - y(c,flip s)| in the left 64-px band divided by the same mean in the interior (>= 64 px from every edge). No systematic rho > 1.5 is expected.
- P2 (one-sided padding, the discriminating test): reflect-padding only the LEFT side by 64 px removes the fragment from the retained frame (it moves into the pad), while padding only the RIGHT side leaves the retained left band nearly unchanged. Statistic: d_L = mean |crop(y(pad_L c)) - y(c)| over the left band, d_R the same for pad_R; prediction d_L / d_R > 2. Top/bottom pads are exploratory (the 09-30 study found the vertical position follows the content).
- P3 (replication on public-source inputs): the horizontal content flip keeps the fragment on the raw left edge, as on 09-30.
- P4 (cross-architecture): AdaIN (released VGG + decoder, same preprocessing) on the same cases has a flip-disagreement band/interior ratio near 1 (its only non-equivariance is convolution padding); SaMam's ratio is clearly larger. Flip disagreement D = |y(c) - unflip(y(flip c))|, band = outer 64 px.
H-style predicts the opposite of P1: the fragment mirrors with the style flip. If the fragment is not visible in a case's original output, that case is uninformative for P1/P2/P3 and is reported as such, not dropped.

## Decision rule
H-scan is reported as supported if P2 holds (d_L/d_R > 2) in at least 7 of the 9 face cases and P1 holds visually in every case where the fragment is visible; otherwise "not supported". Visual reading is done on raw-coordinate panels by 天才 first, then by 区梓灏; boxes are hand-drawn and say so.

## Cases
Face cases (full key set id, ch, cv, sh, sv, padL, padR, padT, padB): cows f0 x s00 (development); rhino, horsejump-high, soccerball, lady-running f0 x s00 (held-out contents); rhino x s05, soccerball x s05, horsejump-high x s06, lady-running x s06 (the 09-30 failures). The other 19 held-out cases of heldout-assignment.json get id, ch, sh for P4 and rho. AdaIN runs id, ch, cv, sh, padL, padR on the same cases.

## Inputs and environment (differences from 09-30, stated up front)
Official `SaMam_patchsize_x8.ckpt` from the upstream readme's Google Drive link (global_step 200000, 0 missing / 0 unexpected keys); DAVIS-2017-trainval-480p.zip with the same sha256 as the 09-30 manifest; style paintings re-fetched from uploads.wikiart.org by artist/title (the 09-30 study used the team's data512 copies; s00, s01, s10, s11, s12, s14 are below 512 px short side and are upsampled by the same resize-512 / centre-crop-512 step). Same bounded sequential scan (unit parity check rerun), same upstream revision, torch 2.10.0+cpu, 2-core sandbox CPU. Numbers are not expected to match 09-30 bit for bit and the 09-30 conclusions are not re-evaluated here.

## Scope
Not a layer localisation and not proof of an SSM cause: P2 separates "left boundary of the processed tensor" from "any boundary" and from "content", not which module produces the face. Wall-clock times are not comparable to anything.
