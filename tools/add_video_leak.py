# -*- coding: utf-8 -*-
"""final/main.tex, 2026-09-29 (coordinator 08:5xZ; final unfrozen for this one place, progress untouched): one sentence after
"... this trade-off belongs next to the warping-error result." in the video paragraph (Sec. 4, RQ3) recording the static
fragment of the Rococo style portrait in the top-left corner of the SaMam frames (fact-checked by C in
results/r3/video_leakage.md @028f10f; no mechanism is written), plus the optional half-sentence in Threats to validity.
Numbers re-read from results/r3/raw/lab-tern-03/artifacts/summary.json runs[] (cows x Rococo cell) before writing.
Run from /data/samam."""
import sys
sys.path.insert(0, '/data/samam/tools')
from condense_lib import Doc

d = Doc('/data/samam/paper/final/main.tex')
R = d.replace_exact

old = r"""\samam{} stylises least strongly here, and this trade-off belongs next to the warping-error result. Every stylised stream has a lower set-level FID"""
# First version also carried the per-sequence frame counts (kite-surf 6 / blackswan 3 / dog 4 of 7, camel 0) and the content
# losses (0.85 vs. 1.88 / 1.57); that made the paragraph one line longer and pushed the last line of the efficiency paragraph
# under the p. 9 floats (widow-scan hit), so the sentence was shortened by ~1 line; counts and losses stay in the % src comment.
new = r"""\samam{} stylises least strongly here, and this trade-off belongs next to the warping-error result. In the cows$\times$Rococo cell, where the \samam{} frames keep the photograph's structure (style loss 1.21 vs.\ AdaIN 1.13 / \stytr{} 1.05), a fragment of the style portrait (part of a face) sits at a fixed top-left position in all 30 frames; the same fragment appears at the same pixel position in 4 of the 5 Rococo sequences (7 sampled frames each) and in no \stytr{} or AdaIN frame (\texttt{results/r3/video\_leakage.md}) --- a static leak that the warping error does not penalise. Every stylised stream has a lower set-level FID"""
R(old, new, 'leak sentence')

k = d.find(r"""% src: results/r3/raw/lab-tern-03/artifacts/summary.json streams.*, set_level.*, timing.*, runs[] @29cf51d (blob 7f802d2); results/r3/REPORT_LAB.md §1 @ea589cd;""")
d.insert(k, ["% src (leak sentence, 2026-09-29, coordinator 08:5xZ after 区梓灏 saw the demo video; facts checked by C, no mechanism): results/r3/video_leakage.md @028f10f",
             "%   (§1 cows x Rococo: SaMam and SaMam+blend 30/30 frames, fragment = viewer's-right eye / nostrils / lips of the Chardin portrait, not flipped, eye-template match at (4-8, 20-22) px in every frame;",
             "%   §3 other Rococo cells, 7 sampled SaMam frames each: kite-surf 6/7, dog 4/7, blackswan 3/7, camel 0/7, always the same pixel position when present; §4 StyTR2 / AdaIN 0/30 in cows and none in dog / kite-surf;",
             "%   §5 Cubism / Naive Art: no recognisable object; §7 boundaries: other cells 7/30 frames only, samam+feat not checked). Cell numbers from runs[] {sequence: cows, style: Rococo__jean-baptiste-simeon-chardin_portrait-of-a-young-girl-1777}",
             "%   in results/r3/raw/lab-tern-03/artifacts/summary.json @29cf51d (re-read 2026-09-29): style_upstream samam 1.2093 / adain 1.1307 / stytr2 1.0536; content_upstream 0.8448 / 1.8766 / 1.5710; lpips_alex 0.3519 / 0.5557 / 0.4781;",
             "%   warping_error 0.00043 / 0.00152 / 0.00246 (SaMam lowest in this cell). Wording proposed by the coordinator, re-phrased by D with the same content; 'static leak' is the coordinator's term."])

old2 = r"""The video FID is a small-sample statistic over 450 correlated frames and is compared between streams only; the video section is an application extension, since the paper has no video experiment."""
new2 = r"""The video FID is a small-sample statistic over 450 correlated frames and is compared between streams only; the warping error rewards weak stylisation (Sec.~\ref{sec:r3}); the video section is an application extension, since the paper has no video experiment."""
R(old2, new2, 'threats half-sentence')
d.save()
print('add_video_leak applied')
