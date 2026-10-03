#!/usr/bin/env python3
"""Rewrite the final report's static-leak sentences from "follows the boundary" to the scan-start mechanism (2026-10-03, 天才 for 区梓灏, who answered "是" to "final §4.3 也改成机制句？").
Sources: research/cpu_leakage/RESULTS_scan_boundary.md @d4fed37, research/cpu_leakage/RESULTS_scan_layer.md @751599d.
Usage: python3 tools/rewrite_final_43_20261003.py [path/to/paper/final/main.tex]
Every replacement must match exactly once; the script stops otherwise. The added lines are paid for by figure widths and clause trims, each marked "% cut 2026-10-03"; no caveat sentence is removed or softened."""
import sys
texPath = sys.argv[1] if len(sys.argv) > 1 else 'paper/final/main.tex'
cut = ' % cut 2026-10-03 (天才, page budget for the scan-start sentences; 区梓灏 said 是 to the rewrite): '
edits = [
 ("A static portrait fragment in \\samam{}'s frames follows the image boundary; a pre-registered CPU-only local repair",
  "A static portrait fragment in \\samam{}'s frames is painted where its fourth snake scan starts and moves with that start; a pre-registered CPU-only local repair"),
 ("and whether the static leak found there follows the content or the image boundary;",
  "and where the static leak found there comes from;"),
 ("Diagnosis: the content flipped horizontally / vertically with the style fixed and the outputs mapped back, and reflect-padding by 32 / 64 / 128 pixels with the output cropped back. % src: REPORT.md §2 @f37b0ec",
  "Diagnosis: the content flipped horizontally / vertically with the style fixed and the outputs mapped back, and reflect-padding by 32 / 64 / 128 pixels with the output cropped back; two later pre-registered CPU runs (29 and 14 public-source cases, 141 and 158 forwards) added one-sided padding, style flips, AdaIN on the same inputs and scan-order edits: the fourth snake scan reversed, rotated or warm-started, in all six SSM modules or in one at a time. % src: REPORT.md §2 @f37b0ec; research/cpu_leakage/PROTOCOL_scan_boundary.md @7fb77bb + RESULTS_scan_boundary.md @d4fed37 (29 cases, 141 SaMam forwards); PROTOCOL_scan_layer.md @6d696de + RESULTS_scan_layer.md @751599d (14 cases, 158 forwards)"),
 ("the leak is anchored to the boundary, not to a coordinate; which layer produces it is untested. % src: REPORT.md \"Result in brief\", §1 @f37b0ec; layer candidates (zero-padded LoE / depth-wise convs, snake-scan corner starts) = our reading of ARCHI/LoE.py:28-30, SS2D_Encoder.py:48-55, archi_utils.py:54-87 @b0911ac, untested",
  "the leak is anchored to the boundary, not to a coordinate. % src: REPORT.md \"Result in brief\", §1 @f37b0ec\n"
  "On 29 public-source cases, 9 with a visible fragment, it sits where the fourth snake scan starts, in the bottom-left corner running up the left column: a left-only pad moves it into the pad in 9 / 9 cases, a style flip leaves it in place in 9 / 9, and AdaIN on the same inputs has no edge preference (flip disagreement, outer 64 pixels over interior: median 0.95 vs.\\ 1.90 for \\samam{}, ranges disjoint). Reversing that scan moves the fragment to the right edge in 6 / 9 cases, reversing the other column scan does not, and rotating its start to the middle column paints the fragment there, inside the image, in 7 / 9 and clears the sharp fragment from the left edge in the 6 cases the reversal had moved; the reversal works only in all six SSM modules at once, not in the encoder, the style-aware blocks or any single module alone. A warm start of that scan alone (its state at the left column no longer empty) leaves the fragment in place in 5 / 6; a warm start of all four scans removes the sharp fragment in 6 / 6 and paints one on the right edge in one case. The fragment is synthesised, not copied: the generator sees the style only as a $64\\times3\\times3$ code. % src: RESULTS_scan_boundary.md @d4fed37 (P2 9/9, P1 9/9, P4 medians 0.95 / 1.90, addendum rev4 6/9 with rev3 control); RESULTS_scan_layer.md @751599d (roll4 7/9 and 6/6, E / G / single-module rev4 0/6, W4 1/6, Wall 6/6 + horsejump-high right edge); code = ARCHI/StyleEmbedder.py:30-32 @b0911ac with representation_dim 64 (app/lab/style_models.py SAMAM_DEFAULTS)"),
 ("its static portrait leak follows the image boundary, and a pre-registered local repair",
  "its static portrait leak is painted where the fourth snake scan starts and moves with that start, and a pre-registered local repair"),
 ("locating the layer behind the boundary sensitivity (zero-padded convolutions or the scan start) and testing whether AdaIN and \\stytr{} share it;",
  "a repair at the source of the leak (a learned or padded start for the fourth scan instead of the local blend) and testing whether \\stytr{} shares it;"),
 ("\\figfile{../figs/method_overview.pdf}{0.7\\textwidth}", "\\figfile{../figs/method_overview.pdf}{0.6\\textwidth}" + cut + "fig:method 0.7 -> 0.6\\textwidth"),
 ("\\figfile{../figs/r1_attribution_chain_compact.pdf}{0.75\\textwidth}", "\\figfile{../figs/r1_attribution_chain_compact.pdf}{0.65\\textwidth}" + cut + "fig:attrib 0.75 -> 0.65\\textwidth"),
 ("\\figfile{../figs/r1_erf.pdf}{0.5\\textwidth}", "\\figfile{../figs/r1_erf.pdf}{0.42\\textwidth}" + cut + "fig:erf 0.5 -> 0.42\\textwidth"),
 ("\\figfile{../figs/r3_video_frames.pdf}{0.5\\textwidth}", "\\figfile{../figs/r3_video_frames.pdf}{0.45\\textwidth}" + cut + "fig:videoframes 0.5 -> 0.45\\textwidth"),
 ("The demonstration grid of lab-tern-02 (4 contents $\\times$ 3 styles at $512^2$, \\texttt{results/r3/raw/lab-tern-02/artifacts/grids/overview\\_512.jpg}) shows what the numbers mean:",
  "The demonstration grid of lab-tern-02 (4 contents $\\times$ 3 styles at $512^2$) shows what the numbers mean:"),
 ("Source: \\texttt{mech/figs/r1\\_attribution\\_chain\\_compact.svg} (A; the full version with every number is \\texttt{r1\\_attribution\\_chain.svg}); evidence: \\texttt{results/r1/gap\\_attribution.md}.}",
  "Source: \\texttt{mech/figs/r1\\_attribution\\_chain\\_compact.svg}; evidence: \\texttt{results/r1/gap\\_attribution.md}.}"),
 ("Source: \\texttt{results/r3/video\\_demo/poster\\_typical\\_dog\\_grid.svg} (C); the demonstration videos are listed in \\texttt{results/r3/video\\_demo/README.md} and not stored in the repository.}",
  "Source: \\texttt{results/r3/video\\_demo/poster\\_typical\\_dog\\_grid.svg}; demonstration videos: \\texttt{results/r3/video\\_demo/README.md} (not stored in the repository).}"),
 ("raises the style distance by $+4.85\\%$ on average (median $+1.29\\%$; 16/24 higher) against",
  "raises the style distance by $+4.85\\%$ on average (median $+1.29\\%$) against"),
 ("leaves all 28 interiors ($\\geq64$ pixels from the edge) bitwise unchanged;",
  "leaves all 28 interiors bitwise unchanged;"),
 ("Table~\\ref{tab:size} (lab-lynx-01, both official checkpoints under the upstream protocol; latency and memory vs.\\ pixels are plotted in \\texttt{results/r3/fig\\_lab\\_speed.svg}) settles four points",
  "Table~\\ref{tab:size} (lab-lynx-01, both official checkpoints under the upstream protocol) settles four points"),
]
notes = {
 "The demonstration grid of lab-tern-02 (4 contents $\\times$ 3 styles at $512^2$) shows what the numbers mean:": "lab-tern-02 grid path = results/r3/raw/lab-tern-02/artifacts/grids/overview_512.jpg",
 "Source: \\texttt{mech/figs/r1\\_attribution\\_chain\\_compact.svg}; evidence: \\texttt{results/r1/gap\\_attribution.md}.}": "full chain with every number = mech/figs/r1_attribution_chain.svg (A)",
 "raises the style distance by $+4.85\\%$ on average (median $+1.29\\%$) against": "16/24 cases higher",
 "leaves all 28 interiors bitwise unchanged;": "interior = >= 64 px from the edge, as defined in Sec. 3.5",
 "Table~\\ref{tab:size} (lab-lynx-01, both official checkpoints under the upstream protocol) settles four points": "latency / memory vs pixels plot = results/r3/fig_lab_speed.svg",
}
src = open(texPath, encoding='utf-8').read()
for old, new in edits:
    cnt = src.count(old)
    if cnt != 1:
        sys.exit('expected exactly one match, found %d: %s' % (cnt, old[:70]))
    src = src.replace(old, new)
for anchor, note in notes.items():
    line = next(l for l in src.split('\n') if anchor in l)
    src = src.replace(line, line + cut + 'removed from the text, kept here: ' + note)
src = src.replace('% VARIANT AF3 (2026-09-30, 天才):', '% VARIANT AF4 (2026-10-03, 天才): static-leak sentences rewritten to the scan-start mechanism (abstract, RQ3, Sec. 3.5, Sec. 4.3, conclusion, future work; tools/rewrite_final_43_20261003.py); paid for by four figure widths and five clause trims, all marked "% cut 2026-10-03".\n% VARIANT AF3 (2026-09-30, 天才):', 1)
open(texPath, 'w', encoding='utf-8').write(src)
print('rewrote', texPath, len(edits), 'edits,', len(notes), 'trim notes')
