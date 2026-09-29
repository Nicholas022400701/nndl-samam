# -*- coding: utf-8 -*-
"""progress/main.tex, compact-layout pass (coordinator 05:2xZ): wrap the three tabulars that overflow the 17 cm text
width (tab:repro 67 pt, tab:abl 93 pt, tab:eff 16 pt) in \resizebox{\textwidth}{!}{...}; no wording changes."""
import re
from condense_lib import Doc
F = '/data/samam/paper/progress/main.tex'
d = Doc(F)
def wrap(label):
    k = d.find(r'\label{' + label + '}')
    s = k
    while not d.lines[s].startswith(r'\begin{tabular}'): s += 1
    e = s
    while not d.lines[e].startswith(r'\end{tabular}'): e += 1
    assert r'\resizebox' not in d.lines[s - 1], label
    d.lines[e] = d.lines[e].replace(r'\end{tabular}', r'\end{tabular}}', 1)
    d.lines[s] = r'\resizebox{\textwidth}{!}{%' + '\n' + d.lines[s]
for lab in ['tab:repro', 'tab:abl', 'tab:eff']:
    wrap(lab)
d.save(); print('done')
