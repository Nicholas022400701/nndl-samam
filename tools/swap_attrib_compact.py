# -*- coding: utf-8 -*-
"""final/main.tex: replace fig:attrib (A's full attribution chain, unreadable at 0.6\textwidth) by A's compact version
mech/figs/r1_attribution_chain_compact.svg at 0.75\textwidth (coordinator 05:5xZ). Also: convert_svgs.sh MAP entry, README row.
Prerequisite: the SVG is at /data/samam/mech/figs/r1_attribution_chain_compact.svg (pulled from GitHub) and converted to
paper/figs/r1_attribution_chain_compact.pdf by paper/figs/svg2pdf_chromium.py.  Run from /data/samam."""
import sys, os
sys.path.insert(0, '/data/samam/tools')
from condense_lib import Doc
assert os.path.exists('/data/samam/paper/figs/r1_attribution_chain_compact.pdf'), 'convert the SVG first'

d = Doc('/data/samam/paper/final/main.tex')
R = d.replace_exact
R(r"""\figfile{../figs/r1_attribution_chain.pdf}{0.6\textwidth}""", r"""\figfile{../figs/r1_attribution_chain_compact.pdf}{0.75\textwidth}""", 'figfile')
R(r"""Source: \texttt{mech/figs/r1\_attribution\_chain.svg} (A); evidence:""",
  r"""Source: \texttt{mech/figs/r1\_attribution\_chain\_compact.svg} (A; the full version with every number is \texttt{r1\_attribution\_chain.svg}); evidence:""", 'caption source')
k = d.find(r"""\label{fig:attrib}""")
d.insert(k + 1, ["% fig:attrib 2026-09-29 (coordinator 05:5xZ): the full chain figure (1600x1566 px) was unreadable at 0.6\\textwidth (~5 pt); replaced by A's",
                 "% compact version (<= 70 words, designed for 0.75\\textwidth with >= 7 pt print size). The full SVG stays in the repository and is named in the caption."])
d.save()

p = '/data/samam/paper/figs/convert_svgs.sh'; t = open(p, encoding='utf-8').read()
old = "  [r1_attribution_chain.pdf]=mech/figs/r1_attribution_chain.svg\n"
assert t.count(old) == 1
t = t.replace(old, old + "  [r1_attribution_chain_compact.pdf]=mech/figs/r1_attribution_chain_compact.svg\n")
open(p, 'w', encoding='utf-8').write(t)

p = '/data/samam/paper/README.md'; t = open(p, encoding='utf-8').read()
old = "| final 4.1（fig:attrib，0.6 宽，印刷字号约 5 pt——协调者定 0.6）/ deck |"
assert t.count(old) == 1
t = t.replace(old, "| deck；final 4.1 的 fig:attrib 自 09-29 05:5xZ 起改用下一行的紧凑版（全版 0.6 宽约 5 pt 不可读） |")
row = "| `r1_attribution_chain_compact.pdf` | `mech/figs/r1_attribution_chain_compact.svg`（A，紧凑版 ≤70 词，按 0.75 宽、最小字 ≥7 pt 设计；全版数字见上一行；转 PDF 走 Chromium 步） | final（fig:attrib，0.75 宽） |\n"
anchor = "| `r3_video_frames.pdf` |"
assert t.count(anchor) == 1
t = t.replace(anchor, row + anchor)
open(p, 'w', encoding='utf-8').write(t)
print('swap_attrib_compact applied')

# --- 2026-09-29 06:2xZ follow-up (same push): after the swap the build report's widow scan flagged one line on p. 12 ---
# "arXiv:1409.1556, 2014. URL ..." = the second line of reference [27] split off from its first line on p. 11.  Fix in the
# preamble (not applied by this script; recorded here): \renewcommand{\bibpreamble}{\interlinepenalty=10000} right after the (natbib does not run \@openbib@code, so that hook did nothing)
# \bibfont / \bibsep line, so a reference entry is never broken across pages.  Result: still 12 pages, Overfull 0, widow 0.
