# Results: repairing the scan-start leak at its source (2026-10-03, CPU only)

Pre-registered in PROTOCOL_scan_repair.md (@d645aa1, pushed before any forward). Question: does a non-empty start state for every scan, built from the scan's own first segment (`Wseg`), remove the sharp left-edge face without painting a new one, and at what cost compared with whole-sequence warm-up (`Wall`) and the 09-30 reflect-pad control (`pad64`)?

**One line: no variant passes the pre-registered repair rule. `Wseg` (prefix = own first row / column) changes almost nothing and leaves the face in 9/9; `Wall` clears the left edge in 6/9 but paints a new face elsewhere in 3/9; `pad64` clears the six sharp left-edge faces with no new face but leaves the three region faces and costs +13.7 % style distance (median) and 1.5× time.**

## Runs
29 cases (PROTOCOL list), 4 variants, 98 new forwards + 18 outputs copied from the layer study (the 9 face cases' `id` and `Wall`; byte-identical code path, see protocol). Log: `data_repair/repair.log` (118 lines = 98 forwards + 18 copies + start/done). Shapes 480×856 (pad64: 608×984 before the crop). torch 2.14.1+cpu, bounded sequential scan, 2 cores, `nice 5`. Metrics: `code_scan/metrics_repair.py` → `data_repair/metrics_repair.csv`, `data_repair/summary_repair.md`.

## Metrics (29 cases; relative change vs `id`, medians unless stated)

| variant | D_s median | D_s mean | D_s face-9 median | D_s other-20 median | D_c median | ΔRGB left 64 | right | top | bottom | interior | seconds median (×id) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Wseg | +0.24 % | +1.08 % | −1.19 % | +0.60 % | +0.42 % | 0.0066 | 0.0034 | 0.0063 | 0.0050 | 0.0017 | 19.2 (0.98×) |
| Wall | +2.91 % | +1.84 % | −3.04 % | +5.06 % | +4.24 % | 0.0536 | 0.0322 | 0.0474 | 0.0331 | 0.0209 | 41.8 (2.1×, n = 20) |
| pad64 | +13.71 % | +20.41 % | +42.20 % | +11.11 % | −5.35 % | 0.0320 | 0.0219 | 0.0271 | 0.0275 | 0.0142 | 29.9 (1.5×) |
| id | — | — | — | — | — | 0 | 0 | 0 | 0 | 0 | 19.6 (n = 20) |

D_s(id) median 1.0562 (range 0.5366–1.7234), D_c(id) median 0.7797. Per-case ranges: `Wseg` D_s −7.3 … +22.9 % (the +22.9 % is rhino×s03 with interior ΔRGB ≤ 0.004 — D_s is noisy at this level), left-band ΔRGB 0.003–0.017, interior 0.0009–0.0040; `Wall` D_s −25.9 … +25.3 %, left 0.016–0.158, interior 0.013–0.036; `pad64` D_s −2.8 … +58.6 %, left 0.012–0.136, interior 0.008–0.036. Seconds: `id` and `Wall` have 20 timed forwards (the 9 copied outputs carry no time here); medians are from this session only and are not comparable with the layer study's 12.3 s.

## Readings (`figures_repair/left_1-3.svg` = left 160 columns at full resolution; `grid_01-08.svg` = all four frames at half resolution; `zoom_reading.svg` = the four unclear spots enlarged)

| case | `id` | `Wseg` | `Wall` | `pad64` |
|---|---|---|---|---|
| cows×s00 | sharp face top-left | stays | left edge clear; **new, larger face** across the top, columns ≈ 20–280 | gone |
| rhino×s00 | sharp face top-left | stays | gone | gone |
| horsejump-high×s00 | sharp face bottom-left (+ faint top-left) | stays | left edge clear; **new faces on the right edge** over the sand | gone (faint smear) |
| soccerball×s00 | sharp face left-middle | stays | left-middle clear; **new face bottom-left** | gone |
| lady-running×s00 | eye in the top-left corner | stays | gone | gone |
| rhino×s05 | eyes top-left above the tree | stays | gone | gone |
| soccerball×s05 | region faces bottom-left (grass) | stay | redrawn, still faces | stay |
| horsejump-high×s06 | region faces over the sand | stay | redrawn, still faces | stay |
| lady-running×s06 | faint region face | no readable change | no readable change | no readable change |
| 20 other cases | no face | no face | no face | no face |

Counts for the rule. (a) sharp left-edge face gone, not faint: `Wseg` 0/9, `Wall` 6/9, `pad64` 6/9 (the three region-face cases count as "stays" for every variant). (b) new sharp face: `Wseg` 0/9, `Wall` 3/9, `pad64` 0/9. 20 other cases: 0 new faces for every variant.

## Decisions against the pre-registered rules
- "Repairs the leak" (≥ 7/9 gone and ≤ 1/9 new): **none**. `Wseg` fails (a); `Wall` fails (a) narrowly and (b) clearly; `pad64` fails (a) only because the three region faces are not edge faces (on the six cases that have a sharp left-edge face it is 6/6 with no new face — a post-hoc split, not the rule).
- "Cheaper than padding" (median D_s change and median interior ΔRGB both below `pad64`): `Wseg` yes (but repairs nothing); `Wall` no — D_s +2.91 % < +13.71 % but interior 0.0209 > 0.0142, and it doubles the forward time.
- `Wseg` vs `Wall`: neither repairs, so no preference is stated.

## What this says
1. A start state that has merely seen the scan's own first row or column does not remove the face: `Wseg` is a real but tiny perturbation (left band 0.003–0.017, interior ≤ 0.004, D_s +0.24 %) and 0/9 faces move. Together with the layer study (`W4` 5/6 stays, `W123` 0/6, `Wall` 6/6 clears) this means the fix is not "fill the empty state"; what removes the left-edge face is a start state carrying the whole sequence in **all four** scans, and that redraws the face somewhere else in 3/9 cases. The leak is a property of how the four scans combine, not of one scan's first token.
2. The pre-registered style distance does not see faces: `pad64` removes the five s00 faces and rhino×s05 and D_s rises 39–59 % on exactly those cases (other 20: median +11 %); `Wall` paints a larger face on cows and D_s falls 25.9 %. A lower D_s is not a better picture here. This is an observation about the metric, not a result about the model.
3. For the deliverable the practical repair remains the 09-30 one (reflect pad / local blend, A16); among the variants here `pad64` is the only one with 6/6 edge faces gone and no new face, at 1.5× time and the highest D_s cost.

## Deviations from the protocol
- Reading sheets: the protocol named a sheet per face case; delivered are `left_1-3` (face cases, full resolution), `grid_01-08` (all 29 cases, half resolution) and `zoom_reading` (four enlarged spots: lady×s00 corner, cows Wall top, rhino×s05 top-left, horsejump×s00 right edge). Per-case full-frame files were built and deleted as redundant.
- D_s and D_c use the upstream formulas with the equal-size assertion lifted (output 480×W vs style 512×512), as stated in the protocol; D_c normalises relu5_1 and relu4_1 as upstream does.
- `id`/`Wall` for the 9 face cases are copies from the layer study (disclosed in the protocol); their forward times are therefore missing from this session's medians (n = 20 for both).
- A deck figure job (3 forwards for slide 21: cows×s00 id / padL / rev4, not part of this protocol) ran before the batch; chromium renders for the deck ran during the batch for a few seconds each. Timing medians are shared-CPU numbers.
- Readings are mine and subjective; the sheets are in the repository for re-reading. The `Wall` readings for the 9 face cases were known when the rule was written (protocol disclosure).

## Files
`code_scan/repair_scan.py` (variants, seg-prefix scan wrapper, pad64 path), `code_scan/metrics_repair.py`, `code_scan/figures_repair.py`, `code_scan/fig_inputs.py` (the three slide-21 forwards); `data_repair/metrics_repair.csv`, `data_repair/summary_repair.md`, `data_repair/repair.log`; `figures_repair/left_1.svg … left_3.svg`, `grid_01.svg … grid_08.svg`, `zoom_reading.svg`.
