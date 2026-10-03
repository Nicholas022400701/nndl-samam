# Scan-boundary follow-up: results (2026-10-03)

Pre-registration: `PROTOCOL_scan_boundary.md`, locked at commit `7fb77bbe2878ae9dc8db42c4a3c3568c4dba09d0` before any case output existed. Written by 天才 for 区梓灏. Everything below was run on the 2-core sandbox CPU after that commit; batch logs are in `data_scan/`.
<!-- src: data_scan/batch_samam.log (12:44:40 parity + prereg sha; ALL DONE 13:19:54), data_scan/batch_adain.log (ALL DONE 13:25:50) -->

## Headline
1. The portrait fragment is tied to the **left boundary of the tensor the network processes**. Reflect-padding only the left side by 64 px moves it into the pad strip in every one of the 9 face cases; padding only the right side leaves the left band untouched (d_L/d_R 3.5–26). Flipping the *style image* leaves the fragment where it was, with the same shape, in all 9 cases; flipping the *content* horizontally keeps it on the raw left edge, flipping vertically moves it up or down with the content. H-style (a mirrored leak of the style layout) is falsified; H-scan is supported under the pre-registered rule.
2. AdaIN on the same 29 cases has no boundary preference at all: flip-disagreement band/interior median 0.95 (0.39–1.16) against SaMam's 1.90 (1.19–2.61); the two ranges do not overlap.
3. Addendum (post-hoc, same afternoon): moving the start of SSM scan branch 4 away from the left column moves the face to the right edge in 6 of 9 cases; the control branch does not. The face is a start-of-scan artefact of one scan direction.
4. Two pre-registered statistics were mis-specified by 天才 and are reported as such below (P1's rho threshold; P2's ratio is necessary but not sufficient). The visual readings and the magnitudes carry the result, not those two thresholds.
<!-- src: data_scan/metrics_samam.csv, data_scan/metrics_adain.csv via code_scan/make_tables.py -->

## P2 — one-sided padding (the discriminating test)
Pre-registered: d_L/d_R > 2 in at least 7 of 9 face cases. Observed: **9 of 9** (3.5, 6.1, 6.8, 7.5, 9.5, 9.8, 13.4, 14.5, 26.0).
Figure `figures_scan/cows_s00_leftband.svg` (left 200 raw columns, 1:1): under "pad L 64" the eye-nose-mouth structure sits entirely left of the yellow pad line and the retained columns show grass; under "pad R 64" the face is where it was. `figures_scan/faces_grid.svg` shows the same columns for all 9 cases at 0.6 scale.

Correction (post-hoc, honest): AdaIN also gives d_L/d_R > 2 in 8 of 9 cases (1.4–7.2), because any network with a finite receptive field changes its left band when the left context changes and leaves it alone when the right side is padded. The *ratio* therefore separates "left boundary" from "right boundary", not SaMam from a plain CNN. What separates them is the magnitude: SaMam's left-band change under a left pad is 0.014–0.140 (median 0.044), AdaIN's 0.007–0.021 (median 0.015), on the same [0,1] scale; relative to each model's own interior flip noise SaMam is 0.45–4.05, AdaIN 0.09–0.33. And AdaIN has nothing that moves: its pad-L panel differs from the original by texture only (`figures_scan/adain_cows_s00_leftband.svg`).
<!-- src: data_scan/metrics_*.csv columns padL_left, padR_left, dL_over_dR_leftband, ch_interior -->

## P1 — style flips
Visual (pre-registered as the primary reading): in all 9 face cases the fragment stays on the raw left edge with the same shape under both style flips (lady-running × s06 is faint in every version); nothing appears on the right edge. Read by 天才 at 1:1 for all 9 (strips in `out/z_*.png`, not all pushed), to be re-read by 区梓灏.
Statistic: pre-registered "no systematic rho > 1.5". Observed rho_h > 1.5 in 8 of 9 face cases and 23 of 29 cases overall (median 2.12); AdaIN 0 of 29 (median 0.97). The threshold was wrong, not the hypothesis: rho measures how much the left band *changes* when the style code changes, and a synthesised structure sitting there changes more than content-anchored interior texture. Movement is what would support H-style, and the post-hoc right-band ratio rho_h_right is 0.80–1.52 in 8 face cases; the one exception, lady-running × s00 at 2.81, is a flat white wall whose stylisation texture changes, with no face in either version (`figures_scan/lady-running_s00_rightband.svg`).
<!-- src: data_scan/metrics_samam.csv rho_h, rho_h_right; metrics_adain.csv rho_h -->

## P3 — content flips (replication of 09-30 on public-source inputs)
Horizontal flip: a fragment sits on the raw left edge in all 9 cases (clearest: cows, horsejump-high × s00, soccerball × s00, lady-running × s00); in horsejump-high × s06 and soccerball × s05 faces also cover the flat sand/grass region away from the edge, see below. Vertical flip: it moves with the content — cows top → bottom, lady-running × s00 top → bottom, soccerball × s00 and × s05 bottom → top, horsejump-high × s00 sand region bottom → top. Horizontal position is set by the tensor's left boundary; vertical position by the content at that boundary (flat regions: grass, sand, dark shelves). Same reading as PROTOCOL.md line 38 of the 09-30 study.

## P4 — AdaIN on the same cases
D_h band/interior: SaMam median 1.90 (1.19–2.61, 19 of 29 above 1.5), AdaIN 0.95 (0.39–1.16, 0 of 29). D_v: SaMam median 1.36, AdaIN 0.81. In absolute terms AdaIN is *less* flip-equivariant everywhere (interior flip noise median 0.064 vs SaMam 0.026); SaMam's non-equivariance is concentrated in the outer 64 px, AdaIN's is uniform texture noise.
<!-- src: data_scan/analyze_*.txt; medians computed in the shell from metrics_*.csv -->

## Not pre-registered, seen while reading the panels
In the 09-30 "failure" cases (s05, s06; both are portraits too) face-like texture also appears away from the edge, over flat regions: the sand in horsejump-high × s06, the grass in soccerball × s05 (`figures_scan/soccerball_s05_leftband.svg`). Padding the left side removes the edge faces and leaves those. That is a plausible reason the 09-30 local repair failed exactly there; it is a reading, not a measurement. lady-running × s06 has only a faint fragment and is the weakest case on every statistic (d_L/d_R 3.5, rho_h 1.25).

## Decision
Pre-registered rule met: P2 in 9 of 9, P1 visually in all cases with a visible fragment. **H-scan supported; H-style falsified.** The weight of the evidence is the pad-L panels plus P3 plus P4, not the two thresholds that were mis-set.
What the pre-registered part does not show: which module produces the face. The scan-start swap run right after it (addendum below) answers the "which branch" question; the layer is still open.

## Visual readings (天才; 区梓灏 to re-read)
| case | fragment in original | style flips: stays, same shape | content ←→: stays raw-left | content ↑↓: moves with content | pad L: inside pad strip |
|---|---|---|---|---|---|
| cows × s00 | face, top-left | yes | yes | yes, to bottom | yes, retained columns clean |
| rhino × s00 | eye top-left, face down the edge | yes | yes | yes, eye column lower | yes |
| horsejump-high × s00 | eye top-left + face column in sand, bottom-left | yes | yes | yes, sand faces to top | yes |
| soccerball × s00 | face column bottom-left | yes | yes | yes, to top | yes |
| lady-running × s00 | eye, top-left corner | yes | yes | yes, to bottom | yes |
| rhino × s05 | eye, top-left | yes | eye column at left edge, lower half | eye column at left edge | yes |
| soccerball × s05 | faces bottom-left and across the grass | yes | yes | yes, to top | edge faces yes; grass faces remain |
| horsejump-high × s06 | faces in sand, bottom-left and across | yes | across the sand | with the sand | edge faces yes; sand faces remain |
| lady-running × s06 | faint | unchanged | faint eyes at left edge | unclear | unclear |
Panels are raw network outputs (nothing flipped back); nothing is boxed. 1:1 strips for all 9 cases exist in the sandbox (`out/z_<case>.png`); five figures are pushed.

### Face cases, SaMam (bands 64 px, mean |ΔRGB| on [0,1] arrays)
| case | d_L left band | d_R left band | **d_L/d_R** | rho_h | rho_h right (post-hoc) | rho_v | d_T/d_B top band | D_h band/int | D_v band/int |
|---|---|---|---|---|---|---|---|---|---|
| cows × s00 | 0.1400 | 0.0054 | **26.0** | 3.53 | 1.00 | 3.42 | 5.0 | 2.09 | 1.27 |
| rhino × s00 | 0.0417 | 0.0043 | **9.8** | 2.55 | 1.48 | 2.17 | 2.7 | 2.08 | 1.36 |
| horsejump-high × s00 | 0.0729 | 0.0050 | **14.5** | 2.61 | 1.10 | 1.86 | 1.8 | 2.43 | 1.36 |
| soccerball × s00 | 0.0678 | 0.0051 | **13.4** | 2.72 | 1.43 | 3.46 | 2.1 | 2.01 | 1.51 |
| lady-running × s00 | 0.0263 | 0.0028 | **9.5** | 1.52 | 2.81 | 1.29 | 1.1 | 1.89 | 1.62 |
| rhino × s05 | 0.0321 | 0.0053 | **6.1** | 2.13 | 1.52 | 3.05 | 2.7 | 2.37 | 1.73 |
| soccerball × s05 | 0.0499 | 0.0074 | **6.8** | 3.03 | 1.22 | 2.33 | 2.6 | 1.79 | 2.03 |
| horsejump-high × s06 | 0.0441 | 0.0059 | **7.5** | 2.09 | 0.80 | 1.70 | 2.1 | 2.13 | 1.16 |
| lady-running × s06 | 0.0143 | 0.0041 | **3.5** | 1.25 | 1.20 | 0.92 | 1.4 | 1.32 | 1.02 |

P2 count: d_L/d_R > 2 in **9 of 9** face cases.

### Face cases, AdaIN (same inputs, same bands)
| case | d_L left band | d_R left band | d_L/d_R | rho_h | D_h band/int | D_v band/int |
|---|---|---|---|---|---|---|
| cows × s00 | 0.0069 | 0.0049 | 1.4 | 0.59 | 0.39 | 0.48 |
| rhino × s00 | 0.0148 | 0.0065 | 2.3 | 0.73 | 0.86 | 0.87 |
| horsejump-high × s00 | 0.0147 | 0.0026 | 5.6 | 1.10 | 0.64 | 0.76 |
| soccerball × s00 | 0.0127 | 0.0027 | 4.7 | 0.84 | 1.15 | 1.16 |
| lady-running × s00 | 0.0119 | 0.0048 | 2.5 | 0.93 | 0.84 | 0.76 |
| rhino × s05 | 0.0168 | 0.0064 | 2.6 | 0.90 | 1.00 | 1.01 |
| soccerball × s05 | 0.0171 | 0.0045 | 3.8 | 1.18 | 1.14 | 1.11 |
| horsejump-high × s06 | 0.0206 | 0.0029 | 7.2 | 1.09 | 0.76 | 0.81 |
| lady-running × s06 | 0.0210 | 0.0053 | 4.0 | 0.86 | 0.98 | 0.77 |

### All 29 cases: flip disagreement and style-flip ratio
| model | n | median D_h band/int | range | cases D_h > 1.5 | median rho_h | cases rho_h > 1.5 |
|---|---|---|---|---|---|---|
| SaMam | 29 | 1.90 | 1.19 – 2.61 | 19 | 2.12 | 23 |
| AdaIN | 29 | 0.95 | 0.39 – 1.16 | 0 | 0.97 | 0 |

### All 29 cases, per case (D_h band/int, rho_h)
| case | SaMam D_h | AdaIN D_h | SaMam rho_h | AdaIN rho_h |
|---|---|---|---|---|
| cows × s00 | 2.09 | 0.39 | 3.53 | 0.59 |
| horsejump-high × s00 | 2.43 | 0.64 | 2.61 | 1.10 |
| horsejump-high × s04 | 1.72 | 0.83 | 4.54 | 1.05 |
| horsejump-high × s06 | 2.13 | 0.76 | 2.09 | 1.09 |
| horsejump-high × s08 | 2.27 | 0.75 | 2.12 | 1.01 |
| horsejump-high × s10 | 1.34 | 0.75 | 2.12 | 0.94 |
| horsejump-high × s12 | 2.18 | 0.78 | 1.26 | 1.27 |
| horsejump-high × s14 | 2.41 | 0.86 | 1.92 | 1.28 |
| lady-running × s00 | 1.89 | 0.84 | 1.52 | 0.93 |
| lady-running × s04 | 1.39 | 0.78 | 2.44 | 0.90 |
| lady-running × s06 | 1.32 | 0.98 | 1.25 | 0.86 |
| lady-running × s08 | 2.01 | 1.00 | 1.77 | 0.84 |
| lady-running × s10 | 1.89 | 0.95 | 1.98 | 1.04 |
| lady-running × s12 | 1.39 | 0.88 | 0.88 | 1.30 |
| lady-running × s14 | 2.01 | 0.78 | 1.65 | 0.97 |
| rhino × s00 | 2.08 | 0.86 | 2.55 | 0.73 |
| rhino × s03 | 1.27 | 0.98 | 2.98 | 0.75 |
| rhino × s05 | 2.37 | 1.00 | 2.13 | 0.90 |
| rhino × s07 | 1.43 | 0.91 | 3.91 | 0.81 |
| rhino × s09 | 1.19 | 0.95 | 1.26 | 0.77 |
| rhino × s11 | 2.48 | 1.07 | 1.43 | 1.02 |
| rhino × s13 | 2.61 | 1.06 | 1.61 | 0.98 |
| soccerball × s00 | 2.01 | 1.15 | 2.72 | 0.84 |
| soccerball × s03 | 1.24 | 1.16 | 6.57 | 0.97 |
| soccerball × s05 | 1.79 | 1.14 | 3.03 | 1.18 |
| soccerball × s07 | 1.19 | 1.06 | 3.71 | 0.97 |
| soccerball × s09 | 1.39 | 1.07 | 1.93 | 0.99 |
| soccerball × s11 | 1.95 | 1.08 | 1.39 | 1.06 |
| soccerball × s13 | 1.90 | 1.11 | 2.14 | 0.95 |

## Addendum (13:44–13:54 UTC, not pre-registered): moving the scan start moves the face

Upstream `ARCHI/archi_utils.py::get_permute_order` feeds four snake orders to four learned SSM branches: o1 row-snake from the top-left corner, o2 its exact reverse (from the bottom-right), o3 column-snake from the top-right corner going down the right column, o4 column-snake from the bottom-left going UP the left column. So the first H tokens of branch 4's sequence are the whole left column, processed with an empty state. Three interventions in `code_scan/swap_scan.py` (weights, inputs and preprocessing unchanged; applied to the encoder and decoder SSMs):
- `swap34`: branch 3 gets o4 and branch 4 gets o3 — branch 4 now starts at the top-right and runs down the right column.
- `rev4`: branch 4 traverses o4 backwards — it now starts at the right column and the left column becomes its last column.
- `rev3`: branch 3 traverses o3 backwards — its start moves to the left column; branch 4 untouched (control).

Observed (`figures_scan/scan_start_swap_s00.svg`, `scan_start_swap_s05_s06.svg`; left 200 and right 200 raw columns per variant): in the five s00 cases and rhino × s05, `swap34` and `rev4` both remove the sharp face from the left edge (a faint washed-out remnant stays there in cows and rhino × s00 under `rev4` and in rhino × s05 under both; re-read at 2× on 2026-10-03) and put a face on the **right** edge (top-right for cows, rhino, lady-running; bottom-right over the sand/grass for horsejump-high, soccerball); `rev3` leaves the left face in place and the right edge clean. soccerball × s05, horsejump-high × s06 keep their region-wide faces over grass/sand under every variant (scan start does not explain those); lady-running × s06 is faint in all versions.

Change against the original output, mean |ΔRGB| on [0,1], bands 64 px (`data_scan/metrics_swap.csv`):
| case | swap34 left / right / int | rev4 left / right / int | rev3 left / right / int |
|---|---|---|---|
| cows × s00 | 0.154 / 0.119 / 0.028 | 0.149 / 0.061 / 0.025 | 0.059 / 0.019 / 0.036 |
| rhino × s00 | 0.067 / 0.066 / 0.015 | 0.053 / 0.039 / 0.016 | 0.027 / 0.025 / 0.013 |
| horsejump-high × s00 | 0.114 / 0.132 / 0.023 | 0.094 / 0.143 / 0.022 | 0.023 / 0.024 / 0.022 |
| soccerball × s00 | 0.089 / 0.055 / 0.017 | 0.074 / 0.031 / 0.017 | 0.037 / 0.012 / 0.012 |
| lady-running × s00 | 0.048 / 0.084 / 0.021 | 0.028 / 0.080 / 0.020 | 0.017 / 0.025 / 0.010 |
| rhino × s05 | 0.068 / 0.062 / 0.011 | 0.043 / 0.034 / 0.008 | 0.031 / 0.015 / 0.009 |
| soccerball × s05 | 0.164 / 0.090 / 0.040 | 0.077 / 0.035 / 0.019 | 0.080 / 0.031 / 0.033 |
| horsejump-high × s06 | 0.147 / 0.174 / 0.033 | 0.059 / 0.114 / 0.019 | 0.073 / 0.076 / 0.029 |
| lady-running × s06 | 0.033 / 0.058 / 0.020 | 0.013 / 0.063 / 0.013 | 0.027 / 0.021 / 0.017 |

Medians over the 9 cases: swap34 left 0.089 / right 0.084, rev4 0.059 / 0.061, rev3 0.031 / 0.024; interior 0.017–0.021 for all three.

Reading: the static face is produced at the **start of scan branch 4** — the branch whose sequence begins with the left column. Move that start to the right column by either of two different edits and the face follows it; move the other column branch's start to the left and nothing new appears. Together with P2 (pad-L moves it into the pad), P3 (vertical position follows the content in that column) and P4 (AdaIN has no such edge) this is the mechanism the 09-30 report left open: a direction-specific start-of-scan artefact, with the style code filling in where the SSM has no history. "Empty state ⇒ style prior wins" is the interpretation; the moves are the observation. Not shown: which decoder layer, and why branch 4 and not branches 1–3 (learned, not structural — all four starts sit on an edge). `rev3`/`rev4`/`swap34` feed the branches orders they were not trained on, so their outputs are off-distribution; the control `rev3` bounds how much that alone changes the bands.

## Inputs, environment, deviations from the protocol
- Official `SaMam_patchsize_x8.ckpt` (289,298,344 B, 0 missing / 0 unexpected keys, global_step 200000); upstream @b0911ac; bounded sequential scan copied from the 09-30 `cpu_entry.py` (`code_scan/bounded_scan_src.txt`), parity vs the reference scan maxAbs 0.0 at batch start.
- Contents: DAVIS-2017-trainval-480p frame 0 of the 09-30 held-out sequences (`data_scan/heldout-assignment.json`; the protocol says "19 other held-out cases", the file has 20 — 29 cases in total). Styles: 15 paintings re-fetched from uploads.wikiart.org (`data_scan/styles_src.json`, `styles_manifest.json`); the 09-30 study used the team's data512 copies, so numbers are not bit-comparable to 09-30.
- AdaIN: naoto0804/pytorch-AdaIN code with its `vgg_normalised.pth` (sha256 as in the 09-30 manifest). The decoder came from the Hugging Face space tidalove/adain (`decoder.pth`, 14,023,607 B), whose README says it uses naoto0804's weights; its keys are indexed without ReflectionPad modules and were remapped 0,3,5,7,9,12,14,17,19 → 1,5,8,11,14,18,21,25,28 (`code_scan/harness.py` loads the remapped file). Byte identity with naoto0804's `decoder.pth` could not be verified (Google Drive quota).
- **torch**: the protocol says 2.10.0+cpu. The `timm` install at 12:40 UTC silently replaced it with torch 2.14.1+cu130 / torchvision 0.29.1 / numpy 2.5.3 before the batch started; the batch ran on that (CPU execution, `case.json` records it). Parity check and checkpoint load passed under it. Python 3.13.14, 2 CPUs, 4 GB.
- Timing (not comparable to anything): SaMam forward median 12.7 s at 480×856, 141 forwards; AdaIN 2.2 s, 114 forwards. <!-- src: data_scan/timing_summary.json -->
- Metrics: mean |ΔRGB| on [0,1] arrays in the aligned content frame, bands 64 px (`code_scan/analyze.py`); `rho_h_right` is the only post-hoc column.
