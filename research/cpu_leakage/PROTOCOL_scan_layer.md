# Pre-registration: which SSM module makes the static face, and is the empty start state the cause? (2026-10-03, after the scan-start addendum of RESULTS_scan_boundary.md; 区梓灏: "继续查")

Written before any new forward is run. Same checkpoint, preprocessing, bounded sequential scan and reader as `RESULTS_scan_boundary.md` (merge ce7ff99). Code: `code_scan/layer_scan.py`; outputs: `RESULTS_scan_layer.md`, `data_layer/`, `figures_layer/`.

## Model map (upstream Chernobyllight/SaMam @b0911ac)
Content path: `content_encoder` = patch embedding → **E1, E2** (`VSSM` → `SS2D_encoder`, fixed `A_logs` / `Ds`) → LoE; then **G1M1, G1M2, G2M1, G2M2** (`SAVSSG` → `SAVSSM` → `SS2D`, where `A` and `D` are generated from the 64×3×3 style code); then the conv `Decoder_NN` (no SSM). Six SSM modules, four scan branches each; branch 4 follows order `o4` (bottom-left corner, up the left column first), so its first H tokens are the whole left column, scanned from a zero state. The style encoder also has SSMs but sees only the painting.

## Cases
The 9 face cases of the main batch (frame 0 of cows / rhino / horsejump-high / soccerball / lady-running × s00; rhino × s05; soccerball × s05; horsejump-high × s06; lady-running × s06). **Follow set** = the 6 cases in which `swap34` / `rev4` moved the sharp face to the right edge (the five s00 cases and rhino × s05). Controls for Q3: the same 5 contents × s01 (Cubism still life, no face).

## Q1 — which module?
`rev4` (branch 4 keeps its weights and traverses `o4` backwards, so its start is in the right column) applied in **E only** (E1 + E2), **G only** (the four SAVSSM modules), and in **exactly one module** (6 variants). Reading: 1:1 left and right 200-px bands, same reader and same procedure as the addendum; metric alongside: mean |ΔRGB| against the original output in the left / right 64-px bands and the interior.
Rule: a module is *responsible* if `rev4` in that module alone removes the sharp face from the left edge in ≥ 4 of the 6 follow cases; a scope (E or G) qualifies likewise. One module qualifies → *localised*; only a scope → *distributed within that scope*; neither (both scopes needed) → *cumulative*.

## Q2 — is the empty start state the cause?
**Warm start**: orders unchanged; for the chosen branches the branch's own token sequence is run through the scan **reversed first** (state at the real first token = state after a backward pass over the whole image), the prefix outputs are discarded. Everything else identical. Variants: **W4** = branch 4 warmed in all six modules; **W123** = branches 1–3 warmed (control); **Wall** = all four branches.
Rule: *empty state is the cause* if W4 removes the sharp face from the left edge in ≥ 4/6 follow cases without a new face on the right edge, and W123 does so in ≤ 1/6. Only Wall removes it → *state-dependent but not branch-4-specific*. W4 does not remove it → the start matters as a *position* learned by later layers, not as an empty state, and the rev4 / swap34 result needs another reading.

## Q3 — why branch 4?
In the unmodified forward, per module and branch: (a) start-transient ratio r_k = mean |y_k| over the branch's first segment (H tokens for the column snakes 3 / 4, W tokens for the row snakes 1 / 2) ÷ mean |y_k| over the remaining tokens; (b) memory: mean per-step decay exp(Δ_t·A) over channels / states / tokens and the implied length 1 / (1 − decay); (c) the share of branch k in mean |y1 + y2 + y3 + y4|.
Rule: branch 4 is *anomalous at its start* if, in the responsible module(s) from Q1 (in every module if Q1 finds none), |log r_4| exceeds max_{k≤3} |log r_k| by ≥ 0.4 (≈ 1.5×) in ≥ 7 of 9 face cases. Otherwise Q3 stays open and the numbers are reported as description. The s01 controls show whether the statistics depend on the style (they may in G, whose A / D are style-generated; they should not in E).

## Budget and environment
Forwards: baseline with hooks 9 + 5 = 14; Q1 8 × 9 = 72; Q2 3 × 9 = 27 → 113 SaMam forwards (≈ 12 s each on the 2-core sandbox). The sandbox was reset after the main batch; inputs re-fetched from the same public sources (checkpoint 289,298,344 B, sha256 8873fa5f815eb545598b…; DAVIS frames read from the official zip; wikiart paintings), torch 2.14.1+cpu (the main batch: 2.14.1+cu130 run on CPU); scan parity check as before. No training, no GPU, nothing changes in the released weights.
