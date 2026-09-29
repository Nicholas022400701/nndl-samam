# -*- coding: utf-8 -*-
"""Round 8 (2026-09-29): 12 pages with p.12 ~80% full after round 7; target is 11.5.
- fig:qual (lab-tern-02 demonstration grid, 10x4 cells) removed: at the 0.5\textwidth that fits, its cells are ~0.85 cm and the
  palette / brush-texture claim cannot be seen (coordinator's rule: a figure shrunk below legibility is dropped, not shrunk);
  the text points to the grid file. Small trims in the tab:repro caption and the last paragraph.
Run from /data/samam:  python3 tools/condense_final8.py && python3 paper/verify/check_tex.py"""
import sys
sys.path.insert(0, '/data/samam/tools')
from condense_lib import Doc

d = Doc('/data/samam/paper/final/main.tex')
R = d.replace_exact

R(r"""Fig.~\ref{fig:qual} shows what the numbers mean: the official weights transfer palette and brush texture, step 6675 gives a mild tonal shift and step 2000 is close to a desaturated content image""",
  r"""The demonstration grid of lab-tern-02 (4 contents $\times$ 3 styles at $512^2$, \texttt{results/r3/raw/lab-tern-02/artifacts/grids/overview\_512.jpg}) shows what the numbers mean: the official weights transfer palette and brush texture, step 6675 gives a mild tonal shift and step 2000 is close to a desaturated content image""", 'fig:qual text ref')
s, block = d.remove_env('fig:qual')
d.insert(s, ["% fig:qual (results/r3/raw/lab-tern-02/artifacts/grids/overview_512.jpg, 10x4 grid: official x8 vs step 6675 vs step 2000) removed 2026-09-29:",
             "% at the 0.5\\textwidth that fits the page budget its cells are ~0.85 cm and the palette / brush-texture reading is not visible (coordinator's rule:",
             "% a figure shrunk below legibility is dropped, not shrunk); the text points to the grid file. Former figure block:"] +
          ['% ' + l for l in block])

# tab:repro caption: two shorter sentences (same facts)
R(r"""Paper values (grey) are transcribed from \samam{} Table~1 (p.~6; 800 images, RTX~3090, $512^2$; patch size of the reported model not stated). Our rows use the evaluation set of Sec.~\ref{sec:repro-protocol} (800 images) on the T4; MACs = \texttt{thop} on content + style $512^2$; Time = full-model median latency at $512^2$ (10 runs), $\dagger$ = evaluation-loop time per pair, $\ddagger$ = full-model median of 30 runs in lab-lynx-01 (Table~\ref{tab:size}). AdaIN has no numbers in the paper. Our rows and the paper's rows are not to be ranked together (Sec.~\ref{sec:repro-protocol}).""",
  r"""Paper values (grey) are transcribed from \samam{} Table~1 (p.~6; 800 images, RTX~3090, $512^2$; patch size of the reported model not stated; no AdaIN row). Our rows use the evaluation set of Sec.~\ref{sec:repro-protocol} (800 images) on the T4; MACs = \texttt{thop} on content + style $512^2$; Time = full-model median latency at $512^2$ (10 runs), $\dagger$ = evaluation-loop time per pair, $\ddagger$ = full-model median of 30 runs in lab-lynx-01 (Table~\ref{tab:size}). Our rows and the paper's rows are not to be ranked together (Sec.~\ref{sec:repro-protocol}).""", 'tab:repro caption head')

# last paragraph: same items, tighter
R(r"""The paper does not state what would be needed to test its Table~1 further (image set, evaluation resolution, MACs protocol), and its converged component ablations cannot be reproduced at a course budget; the paired-seed SAIN$\to$IN result at 1\% of the schedule is not a statement about the converged model and is left as an open question for a longer schedule. Future work:""",
  r"""The paper does not state what would be needed to test its Table~1 further (image set, evaluation resolution, MACs protocol), and its converged component ablations cannot be reproduced at a course budget; the paired-seed SAIN$\to$IN result at 1\% of the schedule is not a statement about the converged model and stays an open question for a longer schedule. Future work:""", 'last paragraph')

d.save()
print('condense_final8 applied; lines', len(d.lines))
