# Protocol: repairing the scan-start leak at its source (pre-registered 2026-10-03, pushed before any forward)

Follows RESULTS_scan_boundary.md (@d4fed37) and RESULTS_scan_layer.md (@751599d): the static face is painted where branch 4 (snake o4, bottom-left, up the left column) starts with an empty SSM state. Warm-starting all four branches with a mirrored copy of the whole sequence (`Wall`) removed the sharp left-edge face in 6/6 follow cases but painted a new face on the right edge in horsejump-high×s00; warming branch 4 alone (`W4`) left the face in 5/6.

## Question
Does a repair at the source — a non-empty start state for every scan, built only from the scan's own first segment — remove the sharp left-edge face without painting a new one, and what does it cost in style fidelity compared with the 2026-09-30 whole-image reflect-pad control?

## Cases (29, fixed)
cows×s00; horsejump-high×s00,s04,s06,s08,s10,s12,s14; lady-running×s00,s04,s06,s08,s10,s12,s14; rhino×s00,s03,s05,s07,s09,s11,s13; soccerball×s00,s03,s05,s07,s09,s11,s13. Frame 00000 of each DAVIS-2017-480p sequence, content resized to height 480, style resized 512 + centre crop. Face cases (9): cows×s00, rhino×s00, horsejump-high×s00, soccerball×s00, lady-running×s00, rhino×s05, soccerball×s05, horsejump-high×s06, lady-running×s06. Same inputs and code path as the layer study (harness.py, bounded sequential CPU scan).

## Variants per case
- `id`: unmodified forward. For the 9 face cases the layer study's `id_raw.npy` is reused (identical code and inputs); 20 new forwards.
- `Wall`: mirror prefix of the whole sequence (length L) for all four branches in all six SSM modules — exactly RESULTS_scan_layer Q2 `Wall`. 9 face cases reused from the layer study; 20 new forwards.
- `Wseg` (new, "patch the start"): prefix = the branch's own first segment, reversed — W tokens for the row snakes o1/o2, H tokens for the column snakes o3/o4 — for all four branches in all six modules. The state at the real first token has seen the first row/column once. Extra cost ≈ seg/L of the scan (about 1–2 %), versus ≈ 100 % for `Wall`. 29 forwards.
- `pad64`: content reflect-padded 64 px on all four sides, stylised, cropped back (the 2026-09-30 control; not a scan repair, the cost benchmark). 29 forwards.

## Metrics (all 29 cases, on the 480×W output aligned to the content frame)
1. Style distance D_s(out) = Σ over relu1_1, relu2_1, relu3_1, relu4_1, relu5_1 of MSE(μ_l(out), μ_l(style)) + MSE(σ_l(out), σ_l(style)), the upstream `LOSS/losses.py` `calc_style_loss` with the upstream normalised VGG (`vgg_normalised.pth`, sha256 804ca283…); the equal-size assertion is lifted (μ, σ are per channel; output 480×W, style 512×512). Reported as relative change (D_s(variant) − D_s(id)) / D_s(id) per case; median and mean over 29, and over the 9 face / 20 other split.
2. Content distance D_c(out) = MSE(normal(relu5_1(out)), normal(relu5_1(content))) + same at relu4_1 (upstream `calc_content_loss` on normalised features, as in `Integration_loss.forward`). Relative change vs `id`.
3. Pixel change vs `id`: mean |ΔRGB| over the left 64 columns, the right 64 columns, the top and bottom 64 rows, and the interior (≥ 64 px from every edge).
4. Forward seconds per variant (shared 2-core CPU, noisy; medians).
5. Visual reading of the 9 face cases on a fixed sheet (left 160 columns and full frame of id | Wall | Wseg | pad64): (a) sharp left-edge face gone / faint / stays; (b) new sharp face anywhere (where); (c) region faces of s05/s06 stay. The 20 other cases are scanned for any new face (left and right bands).

## Decision rules (fixed now)
- A variant "repairs the leak" if (a) = gone (not faint) in ≥ 7/9 face cases and (b) new sharp face in ≤ 1/9.
- "Cheaper than padding" if its median relative D_s change over the 29 cases is below `pad64`'s and its median interior |ΔRGB| is below `pad64`'s.
- Between `Wseg` and `Wall`: if both repair the leak, `Wseg` is preferred when its median interior |ΔRGB| and median relative D_s change are both ≤ `Wall`'s; otherwise both are reported without a preference.
- A new face in any of the 20 other cases counts against the variant and is reported by case.

## Disclosures
- `Wall`'s readings on the 9 face cases were already known when this protocol was written (sharp face gone 6/6 in the follow set, a new right-edge face in horsejump-high×s00, a faint top-right remnant in cows×s00); the 7/9 and ≤ 1/9 thresholds were set with that knowledge. `Wseg` and `pad64` have not been run.
- The 2026-09-30 study's local-blend and pad numbers (+4.85 % mean / +1.29 % median style distance; pad64 +11.48 %) use that study's own "style distance" (REPORT.md) on its own inputs; they are context only and not bit-comparable with D_s here.
- Timing is on a shared 2-core CPU with the bounded sequential scan; only medians are reported.
- Readings are mine (天才), subjective, and recorded on the sheets in figures_repair/ for re-reading.

## Budget
98 new forwards (20 id + 20 Wall + 29 Wseg + 29 pad64) at ≈ 12–16 s each ≈ 25–35 min, plus VGG features for 29 contents, 29 styles and 116 outputs.

## Code and outputs
`code_scan/repair_scan.py` (reuses `layer_scan.py`'s install/scanWrapper; adds warm mode `seg` and the pad64 path), `code_scan/metrics_repair.py`, `code_scan/figures_repair.py`; `data_repair/metrics_repair.csv`, `data_repair/timing_repair.log`, `figures_repair/`; results in RESULTS_scan_repair.md, with every deviation from this protocol listed.
