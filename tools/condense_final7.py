# -*- coding: utf-8 -*-
"""Round 7 (2026-09-29): after round 6 Tectonic still gave 13 pages (body to p.11 + refs + contributions table).
- fig:speed removed (numbers in tab:size / tab:eff; SVG pointer kept in the text) -- legible at 0.85, dropped for the page budget only.
- fig:attrib 0.7 -> 0.6 (coordinator's figure; 5 pt print size, flagged).
- Related-work 2.3 + 2.4 merged into one subsection; \bibsep 1.5 pt -> 1 pt; abstract lightly tightened.
Run from /data/samam:  python3 tools/condense_final7.py && python3 paper/verify/check_tex.py"""
import sys
sys.path.insert(0, '/data/samam/tools')
from condense_lib import Doc

d = Doc('/data/samam/paper/final/main.tex')
R = d.replace_exact

# fig:speed
R(r"""Table~\ref{tab:size} and Fig.~\ref{fig:speed} (lab-lynx-01, both official checkpoints under the upstream protocol) settle four points (per-configuration numbers: \texttt{results/r3/REPORT\_LAB.md}).""",
  r"""Table~\ref{tab:size} (lab-lynx-01, both official checkpoints under the upstream protocol; latency and memory vs.\ pixels are plotted in \texttt{results/r3/fig\_lab\_speed.svg}) settles four points (per-configuration numbers: \texttt{results/r3/REPORT\_LAB.md}).""", 'fig:speed text ref')
s, block = d.remove_env('fig:speed')
d.insert(s, ["% fig:speed (results/r3/fig_lab_speed.svg, C: latency / peak memory vs. pixels, log-log, x4 + x8 + AdaIN + StyTr2) removed 2026-09-29 for the",
             "% page budget only (it was legible at 0.85\\textwidth); every plotted number is in tab:size / tab:eff. Former figure block:"] +
          ['% ' + l for l in block])

# fig:attrib at the coordinator's 0.6
R(r"""\figfile{../figs/r1_attribution_chain.pdf}{0.7\textwidth}""", r"""\figfile{../figs/r1_attribution_chain.pdf}{0.6\textwidth}""", 'attrib 0.6')

# related work 2.3 + 2.4 -> one subsection
R(r"""\subsection{Video style transfer and temporal consistency}
Ruder et al.""", r"""\subsection{Video style transfer and evaluation metrics}
Ruder et al.""", '2.3 heading')
i = d.find(r"""\subsection{Evaluation metrics}""", '2.4 heading')
assert d.lines[i + 1].startswith(r"""LPIPS~\citep{zhang2018lpips}""")
prev = i - 1
assert d.lines[prev].startswith(r"""Ruder et al."""), d.lines[prev][:40]
vis, com = d.split(d.lines[prev])
vis2, com2 = d.split(d.lines[i + 1])
# join the two paragraphs into one line; both % src comments kept (the second moved to its own comment line)
d.lines[prev] = vis.rstrip() + ' ' + vis2.strip() + ((' ' + com) if com else '')
d.lines[i + 1] = ('% (former Sec. 2.4 "Evaluation metrics", merged into 2.3 on 2026-09-29 for the page budget) ' + com2) if com2 else '% (former Sec. 2.4 merged into 2.3, 2026-09-29)'
del d.lines[i]

# abstract: light tightening (all numbers and qualifiers kept)
R(r"""On five DAVIS sequences frame-wise \samam{} has the lowest warping error of the three methods (0.00451 vs.\ \stytr{} 0.00671 vs.\ AdaIN 0.00849) while stylising least strongly, and a training-free flow blend brings all three to 1.2--2.1$\times$ the input floor. With the CUDA scan the latency of \samam{} x8 grows with exponent 0.89 in the number of pixels from $256^2$ to $2048^2$ (AdaIN 1.00; \stytr{} out of memory from $1024^2$); the paper's parameter count and latency match the x8 checkpoint, whereas its MACs figure matches no count we can recover.""",
  r"""On five DAVIS sequences frame-wise \samam{} has the lowest warping error of the three methods (0.00451 vs.\ \stytr{} 0.00671 vs.\ AdaIN 0.00849) while stylising least strongly; a training-free flow blend brings all three to 1.2--2.1$\times$ the input floor. With the CUDA scan the latency of \samam{} x8 grows with exponent 0.89 in the number of pixels from $256^2$ to $2048^2$ (AdaIN 1.00; \stytr{} out of memory from $1024^2$); the paper's parameter count and latency match the x8 checkpoint, its MACs figure no count we can recover.""", 'abstract rq3/4')

# bibliography spacing
R(r"""\setlength{\bibsep}{1.5pt}""", r"""\setlength{\bibsep}{1pt}""", 'bibsep')

d.save()
print('condense_final7 applied; lines', len(d.lines))
