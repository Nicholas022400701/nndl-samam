# Which module, and is the empty start state the cause? Results (2026-10-03)

Pre-registration: `PROTOCOL_scan_layer.md` (commit `6d696de2e15ba8459a6bb150a88853de1c753156`, written before any forward of this study). Written by 天才 for 区梓灏 ("继续查"). Same checkpoint, inputs, preprocessing and bounded sequential scan as `RESULTS_scan_boundary.md` (`code_scan/harness.py`, `bounded_scan_src.txt`, `swap_scan.py` byte-identical to main, blobs 2649049 / bf78b99 / 8624603). Code of this study: `code_scan/layer_scan.py`; tables: `code_scan/analyze_layer.py` → `data_layer/`; figures: `code_scan/figures_layer.py` → `figures_layer/`; run log `data_layer/batch_layer.log`.

## Headline
1. **The face is painted wherever scan branch 4 starts — also in the middle of the image.** `roll4` rotates branch 4's order so that it starts at column W/2 instead of the left column (all six SSM modules, weights unchanged). In the six follow cases the sharp face leaves the left edge (6/6; a faint washed remnant stays in cows) and a face appears at column W/2, inside the image: at the top of the column, above the cow (cows), on the rhino's body (rhino × s00 and × s05), in the sky (horsejump-high × s00), in the grass (soccerball × s00 and × s05), at the top of the column (lady-running × s00). 7 of 9 cases get the new interior face; horsejump-high × s06 (the obstacle is at W/2) and lady-running × s06 (faint everywhere) do not. Figures `figures_layer/start_moves_{1,2,3}.svg`, column profiles `figures_layer/column_profiles.svg`.
2. **Q1 — no single module, no single scope.** `rev4` in the encoder only, in the four style-aware modules only, or in any one of the six modules leaves the face where it is in every follow case (0/6 each). Pre-registered label: *cumulative* — the start has to move in all six modules.
3. **Q2 — a non-empty state for branch 4 alone does not remove the face.** `W4` (branch 4 warm-started with its own reversed sequence, all six modules) changes the left band as much as moving the start (median 0.041 vs roll4 0.075; interior 0.008) but the face stays in 5/6 (lady-running × s00: the eye fades to a blur; under the periodic prefix `W4cyc` it is visible again). `W123` (branches 1–3 warmed, control) leaves it in 6/6 and redraws it as strong or stronger. `Wall` (all four warmed) removes the sharp face in 6/6 (clean in rhino × s00, lady-running × s00, rhino × s05; faint remnant in cows, horsejump-high × s00, soccerball × s00) — and paints a new face on the **right** edge over the sand in horsejump-high × s00 (faint at the top-right in cows). Pre-registered reading: the rule "W4 ≥ 4/6" is not met; "only Wall removes it → *state-dependent but not branch-4-specific*" applies to the removal, while the *position* is branch-4-specific (1., and rev4 / swap34 before). Both sentences are needed.
4. **Q3 — branch 4 is not anomalous in the unmodified forward.** Start-transient ratio r_k ≈ 1.8–2.6 for all four branches in E1 / E2 (memory 6–10 tokens) and 0.7–1.1 in the four G modules (memory 20–42 tokens); |log r4| − max |log r1..3| ≥ 0.4 in 0 of 14 cases. Q3 stays open as pre-registered. Description: warming branches 1–3 changes their own start bands by 0.008–0.046 (texture only, no face appears or disappears there), warming branch 4 changes the left band by 0.012–0.127 — larger than every other branch in the five cases with a strong face (cows, horsejump-high × s00, soccerball × s00, soccerball × s05, rhino × s00), not in the four faint / region-face cases.
<!-- src: data_layer/tables_layer.md, data_layer/metrics_layer.csv, data_layer/stats_id_all.json; readings table below -->

## What this says about "为何有这张脸"
The network paints the portrait at the first tokens of scan 4 — a learned position, not a property of the left column of the image: move the start to the right column (rev4 / swap34) or to the middle (roll4) and the face goes there. The six modules act together; none owns it. The empty state is part of the story but not the whole of it: giving branch 4 a history does not stop the face, giving all four branches a history does, and then a face can appear elsewhere. "Empty state ⇒ style prior wins" therefore stays an interpretation; the observation is "start of scan 4 ⇒ face", robust to three different ways of moving the start.

## Visual readings (天才, 1:1 and 1.5× crops; 区梓灏 to re-read)
| case | original | roll4: left edge / column W/2 | W4 | W4cyc | W123 | Wall (left / right) | E, G, single modules (rev4) |
|---|---|---|---|---|---|---|---|
| cows × s00 | face, top-left | faint washed remnant / **face at top, right of W/2** | stays | stays | stronger | faint eye remnant / faint face top-right | all stay |
| rhino × s00 | eye top-left, face down the edge | clean / **face on the rhino's body** | stays | stays | stronger | clean / clean | all stay |
| horsejump-high × s00 | eye top-left + face column in the sand, bottom-left | clean / **face in the sky** | bottom-left stays, top-left eye gone | as W4 | stronger | faint remnant / **new face over the sand, bottom-right** | all stay |
| soccerball × s00 | face column bottom-left | clean / **face in the grass** | stays (eyes at the bottom) | stays | stronger | faint remnant (eyes washed) / clean | all stay |
| lady-running × s00 | eye, top-left corner | clean / **eye at the top of the column** | eye fades to a pink blur | eye visible | eye visible | clean / clean | all stay |
| rhino × s05 | eye top-left | clean (faint tone) / **face-like stripes on the body, faint face in the trees** | stays | stays | much stronger (large face along the edge) | clean / clean | all stay |
| soccerball × s05 | faces bottom-left and across the grass | edge faces gone, grass faces remain / **sharp face in the grass** | stays | stays | stronger | faint remnant / clean | all stay |
| horsejump-high × s06 | faces across the sand | region faces unchanged, edge slightly fainter / none (obstacle) | unchanged | unchanged | stronger | unchanged / region faces as before | unchanged |
| lady-running × s06 | faint | faint / none | faint | faint | faint | faint / faint | faint |
Counts over the six follow cases: roll4 removes the sharp left face 6/6 and adds an interior face 6/6 (7/9 over all cases); W4 removes it 1/6 (W4cyc 0/6); W123 0/6; Wall 6/6 with a new right-edge face in 1/6 (+1 faint); E / G / E1 / E2 / G1M1 / G1M2 / G2M1 / G2M2: 0/6 each. Panels are raw outputs, nothing flipped back or boxed. Reading sheets were built with `code_scan/reading_sheets.py` and `reading_sheets_w.py` (sandbox PNGs, not pushed).

## Metrics (mean |ΔRGB| vs the original output on [0,1], 64-px bands; `data_layer/tables_layer.md` has every case)
| variant | left | right | mid (64 px around W/2) | interior |
|---|---|---|---|---|
| roll4 | 0.075 | 0.004 | **0.050** | 0.012 |
| W4 | 0.041 | 0.004 | 0.006 | 0.008 |
| W4cyc | 0.062 | 0.006 | 0.008 | 0.008 |
| W123 | 0.026 | 0.025 | 0.021 | 0.016 |
| Wall | 0.071 | 0.024 | 0.022 | 0.020 |
| E (rev4 in E1 + E2) | 0.023 | 0.012 | 0.006 | 0.011 |
| G (rev4 in G1M1…G2M2) | 0.037 | 0.020 | 0.012 | 0.021 |
| single modules | 0.004 (G1M2) – 0.030 (G1M1) | ≤ 0.012 | ≤ 0.007 | ≤ 0.012 |
Medians over the 9 cases. The mid column separates roll4 from everything else: only roll4 touches column W/2 (0.050 vs ≤ 0.022). E / G / single-module rev4 change the left band without moving the face (per-case rows in `tables_layer.md`, "rev4 per scope / per module"); single modules change it by at most 0.056 (E2, cows) and as little as 0.002 (G1M2, lady-running × s06).

Warm start per branch, change in each branch's own start segment (W1 top row, W2 bottom row, W3 right column, W4 left column): W1 0.016–0.044, W2 0.008–0.035, W3 0.011–0.046, W4 0.012–0.127 (per case in `tables_layer.md`). W4 is the largest in 5/9 (cows 0.127 vs 0.025; soccerball × s00 0.066 vs 0.025; soccerball × s05 0.065 vs 0.037; horsejump-high × s00 0.060 vs 0.031; rhino × s00 0.037 vs 0.022), smaller than W1 or W3 in lady-running × s00, rhino × s05, horsejump-high × s06, lady-running × s06.

Q3 table (14 cases incl. the 5 s01 controls, medians): E1 r = 1.80 / 2.24 / 2.06 / 1.98 for branches 1–4, memory 7.0 / 6.9 / 5.8 / 6.9 tokens; E2 2.06 / 2.47 / 2.57 / 2.26, memory 7–10; G1M1 0.89 / 0.96 / 0.81 / 0.94, memory 38–42; G1M2 0.80 / 0.80 / 0.67 / 0.79; G2M1 0.97 / 0.95 / 1.02 / 1.07; G2M2 0.87 / 0.86 / 0.79 / 0.87. The s01 controls sit inside the face cases' spread (per-case values in `stats_id_all.json`). Every branch of the encoder has a ≈ 2× start transient; branch 4's is not larger.

## Decision against the pre-registered rules
- Q1: no module or scope reaches 4/6 → **cumulative**.
- Q2: W4 1/6 (< 4/6) and Wall 6/6 → **state-dependent but not branch-4-specific** for the removal; the pre-registered third sentence ("W4 does not remove it → the start matters as a position learned by later layers") is also the reading we give, and rev4 / swap34 / roll4 are the evidence for the position.
- Q3: 0/14 → **open**; numbers reported as description.
Not shown: why the training left branch 4's start, and no other, with this prior; whether the training data's left-column statistics (portrait sitters are often left of centre) explain it. A repair that follows from 1.–3.: give every scan a non-empty start (Wall-style warm start costs 2× the scan length and here moved one face to the right edge) or train with a padded start; neither is tested.

## Deviations, environment, honesty
- `roll4`, `W4cyc` and `W1` / `W2` / `W3` were added after a three-forward smoke test on cows × s00 (id / G2M2 / W4), before the batch; they are not in the protocol. `W4cyc` (periodic prefix: the state at the first token comes from the far end of the sequence, as under roll4) was added to separate "warm" from "where the start is": at the left column, roll4 and W4cyc give branch 4 a similar history, yet roll4 removes the face and W4cyc does not — a planned per-module check of this (E1 branch-4 output at column 0 under both) was started, slowed the batch (one forward 252 s) and was killed; not re-run.
- A post-hoc proxy (gray SSIM of each band against the content) was tried to replace the eye and does not track the readings (cows: roll4 0.23 vs original 0.37 although the face is gone — the stylisation of the band changes, not only the face). Kept in `data_layer/ssim_layer.csv`, not used.
- Readings are 天才's; "faint remnant" vs "clean" is a judgement at 1.5×. 区梓灏 should re-read at least cows, horsejump-high × s00 (Wall right edge) and lady-running × s00 (W4 vs W4cyc).
- Forwards: 158 logged (3 smoke, 131 batch, 27 W1–W3; protocol budget 113 + the post-hoc variants 45). Plain forwards median 12.3 s, warm-start forwards (2× sequence) 16.0 s; three forwards took 54–252 s under CPU contention (15:29–15:38 UTC), outputs unaffected.
- Environment: torch 2.14.1+cpu, Python 3.13, 2 CPUs, 4 GB; the sandbox was reset before this study and every input was re-fetched from the public sources named in the protocol (checkpoint 289,298,344 B, sha256 8873fa5f…; DAVIS frames from the official zip; wikiart paintings s00 / s01 / s05 / s06). The scan parity check was not re-run after the reset; the scan code is the byte-identical file that passed it (maxAbs 0.0) on the morning batch.
- Off-distribution caveat as before: rev4 / roll4 / warm starts feed the branches sequences they were not trained on; W123 bounds how much a warm start alone changes a band (0.026 median) and E / G / single-module rev4 bound how much a partial order change does.
