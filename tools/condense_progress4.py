# -*- coding: utf-8 -*-
"""Fourth pass on paper/progress/main.tex (page target 9): tab:size + the checkpoint read-out paragraph move to the final
report (pointer sentence kept), fig:erf out (numbers in tab:erf), shorter abstract / related works / plan rows / captions."""
import re, sys, shutil
sys.path.insert(0, '/data/samam/tools')
import condense_lib as C
SRC = '/data/samam/paper/progress/main.tex'
shutil.copy(SRC, '/tmp/progress_main.tex.b23')
d = C.Doc(SRC)

# 1 abstract shorter
d.set_par(r'\samam{}~\citep{liu2025samam} (CVPR 2025) is a Mamba-based', r"""\samam{}~\citep{liu2025samam} (CVPR 2025) is a Mamba-based arbitrary style transfer model that claims a global receptive field at linear cost. This project reproduces its inference results with the released weights, measures what its components contribute under an equal short training budget, applies it to video and tests the linear-time claim across resolutions; all experiments ran on a single NVIDIA T4 (16~GB), $\approx40$ GPU-hours in total. At Week 9 the official x8 weights give ArtFID 36.89 at $512^2$ on our fixed 800-pair COCO/WikiArt set against \pv{26.305} in the paper's Table~1, whose image set is not stated; under one protocol \samam{} x8 has the lowest LPIPS of the three networks (0.4681 vs.\ \stytr{} 0.5344 vs.\ AdaIN 0.6148) but not the lowest FID / ArtFID, and a pre-registered, candidate-by-candidate attribution of the gap is complete (Sec.~\ref{sec:repro-status}).""")
d.set_par(r'A training run of 6675 steps ($3.3\%$ of the offic', r"""A training run of 6675 steps ($3.3\%$ of the official 200k) and ablations at a common budget of 2000 steps are complete for SAIN$\to$IN (three paired seeds), the scan order, LoE, the patch size and three identity-loss settings; effective receptive fields were measured for \samam{}, VGG-19 and \stytr{}. On 5 DAVIS sequences, frame-wise \samam{} has the lowest warping error of the three methods (0.00451 vs.\ \stytr{} 0.00671 vs.\ AdaIN 0.00849) while stylising least strongly; the latency of \samam{} x8 grows with exponent 0.89 in the number of pixels from $256^2$ to $2048^2$ (AdaIN 1.00; \stytr{} out of memory from $1024^2$).""")

# 2 related works shorter (all 33 keys still cited)
d.set_par(r'\paragraph{Style transfer and state space models.}', r"""\paragraph{Style transfer and state space models.} Gatys et al.~\citep{gatys2015neural,gatys2016image} defined style through Gram statistics of VGG features; single-pass arbitrary style transfer followed with AdaIN~\citep{huang2017adain} (mean / std alignment), WCT~\citep{li2017wct} (covariance alignment), attention between content and style (SANet~\citep{park2019sanet}, AdaAttN~\citep{liu2021adaattn}) and full Transformers (\stytr{}~\citep{deng2022stytr2}, whose two identity losses \samam{} reuses); AdaConv~\citep{chandran2021adaconv} predicts convolution kernels from the style (the model for \samam{}'s SConv), ArtFlow~\citep{an2021artflow} uses reversible networks, CAST~\citep{zhang2022cast} learns style contrastively, and StyleID~\citep{chung2024styleid} is the diffusion method whose protocol (LPIPS, FID, ArtFID, CFSD on 20$\times$40 pairs) \samam{} adopts and whose public 20+40 images are the only public candidate for the paper's evaluation set (Sec.~\ref{sec:repro-status}). Mamba-ST~\citep{botti2025mambast} is the only other Mamba-based style transfer model we know of. On the sequence-model side, S4~\citep{gu2021s4} computes a linear ODE's recurrence as a global convolution in linear time, Mamba~\citep{gu2023mamba} makes $B$, $C$ and $\Delta$ input-dependent (S6) with a parallel scan, Mamba-2~\citep{dao2024mamba2} shows the SSM--attention duality, VMamba~\citep{liu2024vmamba} scans the token grid in four directions (SS2D), Vision Mamba~\citep{zhu2024vim} uses bidirectional sweeps, and MambaIR~\citep{guo2024mambair} names ``local pixel forgetting'' and ``channel redundancy'' as failure modes of 1-D scanning and adds convolution and channel attention, which \samam{}'s LoE follows.""")

# 3 done-list paragraph out (the subsection headings carry it); its comments stay with the next paragraph
merge_target = r"Table~\ref{tab:repro} puts our measurements next t"
_, coms = d.cut_par(r'Done so far: environment and pinned upstream;')
i = d.find(merge_target); j = d.comments_after(i); d.insert(j, coms)

# 4 tab:size + checkpoint read-out -> final report / REPORT_LAB.md
_, blk = d.remove_env('tab:size')
_, coms = d.cut_par(r'\paragraph{Checkpoint read-out (lab-lynx-02).}')
i = d.find(r"\paragraph{Model size and the paper's Table~1 row.}")
vis, com = C.Doc.split(d.lines[i])
old = r"\paragraph{Model size and the paper's Table~1 row.} Table~\ref{tab:size} (lab-lynx-01, both official checkpoints under the upstream protocol) settles four points, detailed in \texttt{results/r3/REPORT\_LAB.md}."
assert vis.startswith(old)
vis = vis.replace(old, r"\paragraph{Model size and the paper's Table~1 row.} lab-lynx-01 (both official checkpoints under the upstream protocol; \texttt{numel} 19.772 / 20.141~M, \texttt{thop} params 18.568 / 18.937~M, \texttt{thop} MACs 30.65 / 103.86~G, full-model $512^2$ latency 110.8 / 400.8~ms, peak 251 / 729~MiB for x8 / x4; AdaIN 7.011~M, 189.83~G, 101.5~ms; \stytr{} 35.394~M, 141.68~G, 420.6~ms) settles four points; the full table and the lab-lynx-02 read-out of both checkpoints' training counters (x8 200\,000 and x4 400\,000 completed optimizer steps, i.e.\ $0.2\times$ / $0.4\times$ the paper's 1M iterations, with C's caveats) are in \texttt{results/r3/REPORT\_LAB.md} and the final report.")
d.lines[i] = vis + ' ' + com + ' % src: tab:size row values (lab-lynx-01 summary.json @e0a063f) and the lab-lynx-02 read-out moved to the final report on 2026-09-29 (page budget); the four \\caveat{} sentences of the read-out are in final/main.tex tab:size note'
j = d.comments_after(i); d.insert(j, coms)
for a, b in [(r'lab-lynx-01 measured both versions under the upstream protocol (Table~\ref{tab:size}), after which', r'lab-lynx-01 measured both versions under the upstream protocol (RQ4 below), after which'),
             (r'[lab-lynx-01, done, Table~\ref{tab:size}]', r'[lab-lynx-01, done]')]:
    d.replace_exact(a, b, a[:40])
# 5 fig:erf out
d.remove_env('fig:erf')
d.replace_exact(r'Table~\ref{tab:erf} and Fig.~\ref{fig:erf} give the ERF of the centre output for the three architectures.', r'Table~\ref{tab:erf} gives the ERF of the centre output for the three architectures (maps: \texttt{mech/figs/erf\_r512.svg}).', 'erf ref')
d.replace_exact(r'ERF (Table~\ref{tab:erf}, Fig.~\ref{fig:erf})', r'ERF (Table~\ref{tab:erf})', 'erf ref 2', count=0) if False else None
# 6 plan rows shorter
d.set_par(r'10 & \todo{} & remaining ablations at 2000 steps:', r"""10 & \todo{} & remaining ablations at 2000 steps: (a) raster scan [lab-maple-01/-04], (b) no LoE [lab-maple-02/-03], (e$''$) warm start, identity off [lab-cedar-01], (e$'$) seed 1 / switch 1000 [lab-heron-01/02], third paired seed for (c) [lab-otter-01..04], FID sample-size sensitivity [lab-quartz-01] --- all done \\""")
d.set_par(r'10 & \todo{} & x4 counterpart for efficiency', r"""10 & \todo{} & x4 efficiency counterpart [lab-lynx-01], checkpoint counters [lab-lynx-02], video frame metrics [lab-tern-03], demonstration grids [lab-tern-02], \stytr{}/AdaIN on the 800-pair set [lab-quartz-02], FID vs.\ reference-pool size [lab-quartz-03], StyleID's public set [lab-quartz-04], upstream protocol and $256^2$ variant [lab-quartz-05/-06] --- all done; files under \texttt{results/} \\""")
# 7 tab:abl caption shorter
d.set_par(r'\caption{Ablations at equal step budget (RQ2), 800 pairs, $512^2$', r"""\caption{Ablations at equal step budget (RQ2), 800 pairs, $512^2$ (the registered protocol; the $256^2$ rows of the protocol variant found after the fact are in \texttt{results/r2/abl\_ab\_eval.md} and the seed-pair files). Baseline = full model; s0 / s1 / s2 = seed (initialisation + data order; baseline and variant of the same seed share both); (c) s2 with the ported \texttt{train/lab} code (CPU 6-step parity, \texttt{train/lab/PARITY.md}). (d): batch 2, 2696 steps (batch 8 ran out of memory); trend only. (e): 4048 steps; the output collapsed to a constant image. (e$'$) and (e$''$): training curves only. (a) / (b): seed 0, lab-maple-01 / -02, evaluated by lab-maple-04 / -03; read against the baseline three-seed range, a noise floor and not a confidence interval (text). Losses as in Table~\ref{tab:short}.}""")
d.save(); print('saved')
