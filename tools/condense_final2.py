# -*- coding: utf-8 -*-
"""final/main.tex round 2 (after condense_final.py): tab:ablation-config and fig:eff removed (numbers stay in the text /
tab:eff / fig:speed), conclusion + video + tab:size caption tightened, Appendix A trimmed (Candidate 1 -> pointer to the
body), smaller figures. Everything removed is recoverable from /tmp backups and git history (2fe455e -> this commit)."""
import re, sys
sys.path.insert(0, '/data/samam/tools')
from condense_lib import Doc
F = '/data/samam/paper/final/main.tex'
d = Doc(F)

# ---- tab:ablation-config -> one sentence in the RQ2 design paragraph (paper's Table 2 letters); (d)-(e'') are not in the paper (paper_facts.md §8 / L107)
s, block = d.remove_env('tab:ablation-config')
coms = ['% ---- % src records of the former Table "Ablation configurations" (removed 04:xxZ; mapping now in the text):'] + [Doc.split(l)[1] for l in block if Doc.split(l)[1]]
i = d.find(r"Training data are a COCO train2017 subset")
vis, com = Doc.split(d.lines[i])
old = r"Table~\ref{tab:ablation-config} lists the variants: (a) zigzag$\to$raster scan, (b) LoE removed, (c) SAIN$\to$IN with three seeds,"
new = r"The variants (letters of the paper's Table~2 in brackets) are (a) zigzag$\to$raster scan [B: cross scan], (b) LoE removed [C], (c) SAIN$\to$IN [G] with three seeds,"
assert vis.count(old) == 1; vis = vis.replace(old, new)
old = r"the last three are not in the paper's Table~2."
new = r"(d)--(e$''$) have no counterpart in the paper's Table~2 (paper\_facts.md \S8); per-variant budgets and job ids are in Table~\ref{tab:ablation} and the text."
assert vis.count(old) == 1; vis = vis.replace(old, new)
d.lines[i] = vis + ' ' + com
d.insert(d.comments_after(i), coms)

# ---- fig:eff removed (tab:eff carries the numbers; fig:speed shows latency / memory vs. pixels for the four networks)
s, block = d.remove_env('fig:eff')
coms = ['% ---- former Fig. "Latency and peak GPU memory vs. pixels" (r3_efficiency.pdf) removed 04:xxZ; its caption src:'] + [Doc.split(l)[1] for l in block if Doc.split(l)[1]]
d.replace_exact(r"Table~\ref{tab:eff} and Fig.~\ref{fig:eff} give the resolution scaling", r"Table~\ref{tab:eff} gives the resolution scaling")
i = d.find(r"All numbers in this subsection are for the x8 checkpoint")
d.insert(d.comments_after(i), coms)

# ---- conclusion tightened
d.set_par(r"RQ1: on our public 800 pairs", r"""RQ1: on our public 800 pairs at $512^2$ the released x8 weights do not reproduce the paper's Table~1 row under any protocol we could construct (ArtFID 36.89 vs.\ \pv{26.305}); a $256^2$ variant brings LPIPS / FID / ArtFID inside our tolerances but not CFSD and not the paper's \stytr{} row, and is recorded as an after-the-fact finding that needs the authors' confirmation; under one protocol \samam{} has the best content fidelity of the three networks and does not lead on FID / ArtFID, at both evaluation resolutions (Sec.~\ref{sec:r1}). RQ2: at 2000 steps ($1\%$ of the official schedule) SAIN$\to$IN is better on LPIPS, SSIM and the three VGG-family metrics on all three paired seeds by more than the baseline seed range, with no conclusion on the Inception-family metrics and none about the converged model; the raster scan and the removal of LoE stay within the three-seed noise on the headline metrics at $512^2$; the identity loss prevents a collapse to a constant image early in training from scratch, while its removal on converged weights does not collapse the model; the ERF of \samam{} is global but anisotropic, VGG's local, \stytr{}'s global and isotropic (Sec.~\ref{sec:r2}). RQ3: frame-wise \samam{} has the lowest warping error of the three networks on five DAVIS sequences (0.00451 vs.\ 0.00671 / 0.00849) while stylising least strongly, and a training-free flow blend brings all three to 1.2--2.1$\times$ the input floor (Sec.~\ref{sec:r3}). RQ4: with the CUDA scan the latency of \samam{} x8 grows with exponent 0.89 in the number of pixels, AdaIN's with 1.00 and \stytr{}'s super-linearly until it runs out of memory at $1024^2$; the paper's parameter count and latency match the x8 checkpoint, its MACs figure no count we can recover (Sec.~\ref{sec:eff}).""")
d.set_par(r"In sum, under an independent protocol", r"""The paper does not state what would be needed to test its Table~1 further (image set, evaluation resolution, MACs protocol), and its converged component ablations cannot be reproduced at a course budget; the paired-seed SAIN$\to$IN result at 1\% of the schedule is not a statement about the converged model and is left as an open question for a longer schedule. Future work: longer schedules and more seeds for the ablations, in particular SAIN and LoE, before any statement about converged behaviour; ablating S7, SConv and SCM, which the budget did not cover; video-specific training with a temporal loss instead of inference-time blending; the scaling benchmark on a newer GPU and beyond $2048^2$; and, above all, the authors' confirmation of the evaluation set, resolution and MACs protocol of Table~1, without which the gap of Sec.~\ref{sec:r1} cannot be closed.""")

# ---- video paragraph tightened (all five limits kept)
d.set_par(r"Table~\ref{tab:video} and Figs.~\ref{fig:video}--\ref{fig:videoframes} summarise", r"""Table~\ref{tab:video} and Figs.~\ref{fig:video}--\ref{fig:videoframes} summarise lab-tern-03. Frame-wise \samam{} has the lowest warping error of the three methods --- 0.00451 vs.\ \stytr{} 0.00671 ($-33\%$) and AdaIN 0.00849 ($-47\%$) --- and is lowest in 15/15 sequence$\times$style cells; a first run with three other styles ranked identically (0.00459 / 0.00738 / 0.00910), a stability check and not a second experiment. Pixel blending lowers the error in 15/15 cells for every method and brings all three to 1.2--2.1$\times$ the input floor of 0.00086 for $+0.7$--$1.0$~ms per frame, at the price of style loss (\samam{} 1.115 $\to$ 1.605); the feature-level blend only halves the error, costs $+15$~ms and has the worst style loss (1.713) and LPIPS (0.452). Content preservation is best for \samam{} (content loss 1.204 $<$ 1.840 $<$ 2.139; LPIPS 0.400 $<$ 0.505 $<$ 0.567; CFSD 0.059 $<$ 0.113 $<$ 0.140) while the style loss ranks the other way (\stytr{} 0.825 $<$ AdaIN 0.931 $<$ \samam{} 1.115): \samam{} stylises least strongly here, and this trade-off belongs next to the warping-error result. Every stylised stream has a lower set-level FID than the raw frames (24.94; \samam{} 20.22 lowest) and, by construction, a higher ArtFID than the raw frames' 25.94 (\samam{} 29.71 $<$ \stytr{} 34.12 $<$ AdaIN 37.72). Five limits bound the reading: the style itself moves the absolute warping error by up to $7\times$ (\samam{}: Naive Art 0.00805 vs.\ Rococo 0.00116) and the closeness of the two runs' 3-style means has an element of chance, so only rankings and ratios are claimed; the FID is a small-sample Fr\'echet distance between 450 highly correlated frames from 5 videos and 1000 reference paintings, compared only between streams and never with the paper's 20$\times$40 image FID; ArtFID takes the content frame as its LPIPS reference, so stronger stylisation raises it by definition, not by a defect; all AdaIN numbers are our own measurements and the \samam{} paper has no video experiment at all, so this section is our application extension and not a reproduction; the ms/frame column is the content-branch time at $856\times480$ with the style embedding cached, and \stytr{}'s 641.6 vs.\ 526.2~ms in the first run is attributed to different physical machines and time slots. We do not write that ``\samam{}'s video metrics beat the paper'', and the frame-set FID is not comparable with any image FID in Table~\ref{tab:repro}.""")

# ---- tab:size caption: counter read-out compressed (fields stay in the % src comment added by round 1)
i = d.find(r"\caption{Model size and cost at $512^2$")
vis, com = Doc.split(d.lines[i])
old_start = vis.index("Read-out of the training counters")
old_end = vis.index("So the two \\texttt{global\\_step} values")
vis = vis[:old_start] + r"""Read-out of the training counters (lab-lynx-02, CPU only, torch 2.10.0+cpu, \texttt{app/lab/checkpoint\_job.py}): both files are complete Lightning 2.3.0 checkpoints (289.3 / 293.7~MB), not stripped; all step counters (batch, optimizer step, scheduler, Adam \texttt{step} over 186 states) equal \texttt{global\_step}, 200\,000 (x8) / 400\,000 (x4), with the final lr $2\times10^{-5}$ from $10^{-4}$ in both; \texttt{hyper\_parameters} x8: iterations 200\,000, batch 8, lr $10^{-4}$, style / content / id weights 7 / 7 / 70 / 1, patch 8, no \texttt{gpus} key, 5\,000 validation batches (\texttt{val\_interval} 1000); x4: iterations 400\,000, batch 4, \texttt{gpus} ['0','1'], style weight 10, patch 4, otherwise as x8, 5\,200 validation batches. """ + vis[old_end:]
d.lines[i] = vis + ' ' + com

# ---- Appendix A trimmed
d.set_par(r"Fig.~\ref{fig:attrib} lays out", r"""Fig.~\ref{fig:attrib} lays out the pre-registered candidates of Sec.~\ref{sec:r1} in the order they were tested (wording as in \texttt{results/r1/gap\_attribution.md} \S3 / \S6); the paragraphs below give the evidence behind each read-out, with every qualifier carried.""")
i = d.find(r"\paragraph{Candidates 3b and 1.}")
vis, com = Doc.split(d.lines[i])
a = vis.index(r"\emph{Candidate 1, released x8 $\neq$ reported model}")
vis = vis[:a] + r"""\emph{Candidate 1, released x8 $\neq$ reported model}: the checkpoint-field comparison (lab-lynx-02; 6 of 8 compared items differ from the paper's description, 2 agree) is given in Sec.~\ref{sec:r1} and in the note of Table~\ref{tab:size}; the read-out is ``undetermined'' --- neither ``the released weights cannot reproduce the paper's row'' nor its opposite is written. The main conclusion of Sec.~\ref{sec:r1} is unchanged on three image sources at $512^2$ and under the $256^2$ variant; CFSD is reported as a number only."""
d.lines[i] = vis + ' ' + com

# ---- figure widths
def set_width(figfile, new):
    k = [j for j, l in enumerate(d.lines) if l.startswith(r'\figfile{' + figfile + '}')]
    assert len(k) == 1, (figfile, k)
    d.lines[k[0]] = re.sub(r'\{[\d.]+\\textwidth\}', '{' + new + r'\textwidth}', d.lines[k[0]])
for f, w in [('../figs/r1_attribution_chain.pdf', '0.6'), ('../figs/r3_demo_grid.jpg', '0.75'), ('../figs/r3_video_quality.pdf', '0.8'),
             ('../figs/r3_video_frames.pdf', '0.75'), ('../figs/r3_speed.pdf', '0.75')]:
    set_width(f, w)
assert 'tab:ablation-config' not in d.text() and 'fig:eff' not in d.text()
open(F, 'w', encoding='utf-8').write(re.sub(r'\n{3,}', '\n\n', d.text()))
print('done')
