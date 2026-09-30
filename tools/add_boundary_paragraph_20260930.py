#!/usr/bin/env python3
"""Build the boundary-context variants of paper/final/main.tex from the 0180c6f base (2026-09-30, 天才).
Variants: B (text + tab:boundary), C (B + fig:boundary), B2 / C2 (tightened text), A (tightened text, no table),
AF1 / AF2 / AF3 (mini text + page-budget cuts). AF3 is the committed one: 12 pages under Tectonic 0.17 / XeTeX.
Usage: python3 add_boundary_paragraph_20260930.py ROOT VARIANT...   (ROOT/base/paper = copy of paper/ at 0180c6f;
ROOT/study = the cpu-leakage-results-20260930-v1 bundle, needed only for the C variants). Output: ROOT/VARIANT/paper.
Every anchor must match exactly once; the script aborts otherwise."""
import re, shutil, sys
from pathlib import Path
from PIL import Image
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/data/paperwork')
base = root / 'base'
refCommit = 'f37b0ec'  # research/cpu_leakage report commit f37b0ec167475f6f7fa1214de71d3b06d11039f9 (branch research/cpu-leakage-20260930)
def rep(tex, old, new, label):
    n = tex.count(old)
    if n != 1:
        sys.exit(f'anchor {label!r} matched {n} times')
    return tex.replace(old, new)
def build(variant, withFigure, cuts, tight=False, noTable=False, mini=False):
    dst = root / variant
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(base / 'paper', dst / 'paper')
    tex = (dst / 'paper/final/main.tex').read_text(encoding='utf-8')
    # ---- abstract -------------------------------------------------------
    tex = rep(tex,
        'all experiments ran on a single NVIDIA T4 (16~GB) with the \\texttt{mamba-ssm} CUDA scan, $\\approx40$ GPU-hours in total.',
        'all GPU experiments ran on a single NVIDIA T4 (16~GB) with the \\texttt{mamba-ssm} CUDA scan, $\\approx40$ GPU-hours in total; a follow-up of one video failure ran on CPU only.',
        'abstract compute')
    tex = rep(tex,
        'a training-free flow blend brings all three to 1.2--2.1$\\times$ the input floor. With the CUDA scan',
        ('a training-free flow blend brings all three to 1.2--2.1$\\times$ the input floor. A portrait fragment that the warping error does not penalise follows the image boundary, not a fixed position; a pre-registered local repair keeps every held-out interior unchanged at a median $+1.29\\%$ style-distance cost on 24 unseen-style cases, needs five forwards and does not remove every fragment. With the CUDA scan' if tight else 'a training-free flow blend brings all three to 1.2--2.1$\\times$ the input floor. A portrait fragment that the warping error does not penalise follows the image boundary rather than a fixed position; a pre-registered local repair leaves every held-out interior unchanged at a median $+1.29\\%$ VGG style-distance cost on 24 unseen-style cases, but needs five forwards and does not remove every fragment. With the CUDA scan'),
        'abstract RQ3')
    # ---- introduction ---------------------------------------------------
    tex = rep(tex,
        'RQ3, how temporally consistent is frame-wise \\samam{} on video and what do two training-free stabilisations add;',
        'RQ3, how temporally consistent is frame-wise \\samam{} on video, what do two training-free stabilisations add, and whether the static leak found there follows the content or the image boundary;',
        'intro RQ3')
    tex = rep(tex,
        'a video temporal-consistency benchmark with two stabilised variants;',
        'a video temporal-consistency benchmark with two stabilised variants and a CPU-only boundary-context diagnosis of its static leak with a pre-registered local repair;',
        'intro contributions')
    if mini:
        tex = rep(tex, 'GPU-hours in total; a follow-up of one video failure ran on CPU only.', 'GPU-hours in total.', 'abstract compute mini')
        tex = rep(tex,
            'A portrait fragment that the warping error does not penalise follows the image boundary, not a fixed position; a pre-registered local repair keeps every held-out interior unchanged at a median $+1.29\\%$ style-distance cost on 24 unseen-style cases, needs five forwards and does not remove every fragment.',
            'A static portrait fragment in \\samam{}\'s frames follows the image boundary; a pre-registered CPU-only local repair keeps every held-out interior unchanged at a median $+1.29\\%$ style-distance cost on 24 unseen-style cases, needs five forwards and leaves some fragments.',
            'abstract RQ3 mini')
        tex = rep(tex,
            'and a CPU-only boundary-context diagnosis of its static leak with a pre-registered local repair;',
            'and a CPU-only boundary diagnosis of its static leak;', 'intro contributions mini')
    # ---- methodology 3.5 ---------------------------------------------------
    protocol = r'''
\paragraph{Boundary-context follow-up (CPU only).} The static leak of Sec.~\ref{sec:r3} was re-examined with the released x8 weights on CPU --- no GPU, no training, 413 full-image forwards; a memory-bounded sequential scan reproduces the upstream CPU path to a maximum RGB error of $1.1\times10^{-6}$ (a CPU-to-CPU check, not CUDA parity). % src: research/cpu_leakage/evidence.json @f37b0ec: fullImageModelForwardCounts.total = 413 (5 probe + 68 development + 140 held-out + 200 temporal); cpuReferenceCheck.maxAbs = 1.13e-06 against the pre-set limit 0.001, scope "CPU implementation parity, not CPU/CUDA parity"; executionScope.gpuUse = 0, trainingRuns = 0
Diagnosis: the content frame is flipped horizontally and vertically with the style unchanged and the outputs mapped back, and the content is reflect-padded by 32 / 64 / 128 pixels and cropped back --- eight development cases under the four orientations, six with the padding sweep. % src: research/cpu_leakage/REPORT.md §2 @f37b0ec (8 development cases x 4 orientations; 6 with reflect 32/64/128, replicate 64, constant 64)
Repair: a locality-constrained rule takes the original, the three inverse-aligned flipped outputs and the cropped reflect-64 output and, inside the outer 64 pixels only, blends towards the padded output where the smoothed original disagrees with it by more than 0.04 mean absolute RGB and at least two of the three flipped views side with the padded output; it was fixed in the repository before any held-out output existed. Controls with the same or fewer forwards: aligned four-view mean, aligned four-view median, whole-image reflect-64. % src: REPORT.md §3 @f37b0ec (Gaussian sigma 4, threshold 0.04, agreement factor 0.6, regions >= 64 px, dilate 5x5, feather sigma 3, 8-px fade); §2: rule locked at 60f8c71, held-out generated at 20adaf5
Held-out: twelve styles and four DAVIS sequences (rhino, horsejump-high, soccerball, lady-running) chosen by the SHA256 rank of their file names, frame 0: 24 unseen-style cases (two contents per style) and four unseen contents with the development style; five eight-frame clips with the development style for a temporal check. VGG-19 style / content distances and SSIM serve as proxies; no human rating or artifact detector is used. % src: REPORT.md §2, §4, §5 @f37b0ec; evidence.json measurementContract (heldoutNewStyleCases 24, heldoutNewStyles 12, heldoutSameStyleCases 4, newSequences 4)
'''
    protocolTight = r'''
\paragraph{Boundary-context follow-up (CPU only).} The static leak of Sec.~\ref{sec:r3} was re-examined with the x8 weights on CPU: no GPU or training, 413 full-image forwards, a sequential scan that matches the upstream CPU path to $1.1\times10^{-6}$ RGB error (CPU-to-CPU, not CUDA parity). % src: research/cpu_leakage/evidence.json @f37b0ec: fullImageModelForwardCounts.total = 413; cpuReferenceCheck.maxAbs = 1.13e-06 (limit 0.001, scope CPU implementation parity); executionScope.gpuUse = 0, trainingRuns = 0
Diagnosis: flip the content horizontally / vertically with the style fixed and map the outputs back; reflect-pad the content by 32 / 64 / 128 pixels and crop back (eight development cases, six with padding). % src: REPORT.md §2 @f37b0ec
Repair: a rule fixed in the repository before any held-out output existed --- inside the outer 64 pixels, blend towards the cropped reflect-64 output where the smoothed original disagrees with it by $>0.04$ mean absolute RGB and two of the three flipped views side with it; controls are the aligned four-view mean / median and whole-image padding. % src: REPORT.md §3 (sigma 4, 0.04, factor 0.6, regions >= 64 px, dilate 5x5, feather sigma 3, 8-px fade); §2 locked at 60f8c71 before held-out 20adaf5 @f37b0ec
Held-out: twelve styles and four DAVIS sequences chosen by the SHA256 rank of their file names, frame 0 --- 24 unseen-style cases (two contents each) and four unseen contents with the development style --- plus five eight-frame clips for a temporal check; VGG-19 distances and SSIM are proxies, not a rating. % src: REPORT.md §2, §4, §5; evidence.json measurementContract @f37b0ec
'''
    protocolMin = r'''
\paragraph{Boundary-context follow-up (CPU only).} The static leak of Sec.~\ref{sec:r3} was re-examined with the x8 weights on CPU: no GPU or training, 413 full-image forwards, a sequential scan matching the upstream CPU path to $1.1\times10^{-6}$ RGB error (CPU-to-CPU, not CUDA parity). % src: research/cpu_leakage/evidence.json @f37b0ec: fullImageModelForwardCounts.total = 413; cpuReferenceCheck.maxAbs = 1.13e-06 (limit 0.001, scope CPU implementation parity); executionScope.gpuUse = 0, trainingRuns = 0
Diagnosis: the content flipped horizontally / vertically with the style fixed and the outputs mapped back, and reflect-padding by 32 / 64 / 128 pixels with the output cropped back. % src: REPORT.md §2 @f37b0ec
Repair, fixed in the repository before any held-out output existed: inside the outer 64 pixels only, blend towards the cropped reflect-64 output where the smoothed original disagrees with it by $>0.04$ mean absolute RGB and two of the three flipped views side with it; controls: aligned four-view mean / median and whole-image reflect-64. % src: REPORT.md §3 (sigma 4, 0.04, factor 0.6, regions >= 64 px, dilate 5x5, feather sigma 3, 8-px fade); §2 locked at 60f8c71 before held-out 20adaf5 @f37b0ec
Held-out by the SHA256 rank of file names: 12 unseen styles $\times$ 2 unseen DAVIS frames (24 cases), 4 unseen contents with the development style, five eight-frame clips; VGG-19 distances and SSIM are proxies, not a rating. % src: REPORT.md §2, §4, §5; evidence.json measurementContract @f37b0ec
'''
    if tight: protocol = protocolTight
    if mini: protocol = protocolMin
    anchor = 'followed by the unchanged decoder. Fixing $\\Es$ across frames is bit-identical t'
    i = tex.find(anchor); assert i > 0 and tex.count(anchor) == 1, 'protocol anchor'
    j = tex.find('\n\n\\subsection{Efficiency: resolution scaling (RQ4)}', i); assert j > 0
    tex = tex[:j] + '\n' + protocol.strip('\n') + tex[j:]
    # ---- results 4.3 leak sentence ----------------------------------------
    tex = rep(tex,
        'sits at a fixed top-left position in all 30 frames;',
        'sits at the same top-left position in all 30 frames;', 'leak wording')
    tex = rep(tex,
        '--- a static leak that the warping error does not penalise.',
        '--- a static leak that the warping error does not penalise (diagnosed at the end of this section).', 'leak xref')
    figref = ' (Fig.~\\ref{fig:boundary})' if withFigure else ''
    results = r'''
\paragraph{Boundary-context diagnosis of the static leak.} In the development case a horizontal flip of the content keeps the portrait fragment on the left edge of the raw output while a vertical flip moves it vertically, and reflect-padding by 64 pixels pushes it into the added border, which the crop removes: the leak is anchored to the image boundary, not to a fixed coordinate. Which layer produces it is untested; the zero-padded LoE and depth-wise convolutions and the corner starts of the four snake scans are the candidates. % src: research/cpu_leakage/REPORT.md "Result in brief" and §1 @f37b0ec (flip and padding observations on the development case); layer candidates = our reading of ARCHI/LoE.py:28-30, ARCHI/SS2D_Encoder.py:48-55, ARCHI/archi_utils.py:54-87 @b0911ac --- not tested, stated as candidates only
Table~\ref{tab:boundary} lists the paired changes against the original output. On the 24 unseen-style cases the locked local repair raises the VGG style distance by $+4.85\%$ on average (median $+1.29\%$; 16/24 cases higher), against $+11.48\%$ for whole-image padding and $+20$--$22\%$ for the four-view mean and median; it edits a median $2.43\%$ of the pixels and leaves all 28 held-out interiors ($\geq 64$ pixels from the edge) bitwise unchanged. On the four unseen contents with the development style its cost is $+32.75\%$, and recognisable fragments remain for the unseen styles s05 and s06''' + figref + r'''. The price is five forwards: a median $5.47\times$ the single-forward time (5.30--5.56; model forwards only). % src: evidence.json independentChecks (newContentNewStyle n=24 mean 4.847 / median 1.292; newContentSameStyle n=4 mean 32.749), costSummary.newContentNewStyle (changedAreaPctMedian 2.426, fivePassOverOriginalMedian 5.467, min 5.301, max 5.563), group-summary.csv (pad64 24 cases +11.48; mean4 +22.24; median4 +20.01; local64 styleDistanceHigherCases 16) @f37b0ec; REPORT.md §4 (28 interiors bitwise unchanged; s05 / s06 failures; rhino/s05 +31.99%)
On five eight-frame clips with the development style the local repair lowers the paired warping error by $7.28\%$ (all five sequences), the four-view mean by $35.83\%$ and the existing flow blend by $71.38\%$ --- yet the blended cows frame still shows the face: a low warping error does not certify the absence of a static leak. % src: evidence.json temporal.summary (local64 -7.28, mean4 -35.83, median4 -32.28, reflect64 -5.20, flowBlend -71.38, local64Flow -73.82; sequenceCount 5, frames 40, transitions 35) @f37b0ec; REPORT.md §5 (cows frame 7 inspection; "inputFloor" is a reference, not a bound)
These clips do not replace Table~\ref{tab:video}; the changes are means over correlated cases without confidence intervals, VGG distances are not a perceptual verdict, the rule is a disagreement heuristic rather than a detector, and flip-and-average self-ensembling is prior art~\citep{lim2017edsr}: the contribution is the diagnosis and the bounded transfer test, not a new method. % src: REPORT.md §3, §6 @f37b0ec (EDSR §4.3 geometric self-ensemble as prior art; no exhaustive novelty search)
\begin{table}[t]
\centering\footnotesize
\caption{Boundary-context follow-up (CPU only, official x8 weights): paired change against the original output per held-out case, then averaged within each subset. VGG style / content distances (released VGG-19: relu1\_1--relu5\_1 mean / std MSE; instance-normalised relu4\_1, relu5\_1 MSE) and RGB SSIM are proxies, not a perceptual or leak score. $\Delta E_{\mathrm{warp}}$: mean paired change on five eight-frame clips with the development style. Forwards: model passes per frame; time relative to one forward in brackets.}
\label{tab:boundary}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llcccccc@{}}
\toprule
 & & \multicolumn{3}{c}{12 unseen styles $\times$ 2 unseen contents (24 cases)} & \multicolumn{1}{c}{Dev.\ style, 4 unseen contents} & \multicolumn{1}{c}{5 clips} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-7}
Method & Forwards & $\Delta$style mean / median & $\Delta$content mean & $\Delta$SSIM mean & $\Delta$style mean & $\Delta E_{\mathrm{warp}}$ mean \\
\midrule
Four-view mean & 4 & $+22.24\%$ / $+18.37\%$ & $-19.38\%$ & $+0.0226$ & $+24.43\%$ & $-35.83\%$ \\ % src: group-summary.csv mean4 rows (newContentNewStyle 24, newContentSameStyle 4); evidence.json temporal.summary mean4 @f37b0ec
Four-view median & 4 & $+20.01\%$ / $+17.06\%$ & $-17.90\%$ & $+0.0197$ & $+25.13\%$ & $-32.28\%$ \\ % src: group-summary.csv median4 rows; temporal.summary median4 @f37b0ec
Whole-image reflect-64 & 1 ($1.46\times$) & $+11.48\%$ / $+7.73\%$ & $-2.75\%$ & $+0.0012$ & $+33.76\%$ & $-5.20\%$ \\ % src: group-summary.csv pad64 rows; costSummary.newContentNewStyle.reflectOverOriginalMedian 1.461; temporal.summary reflect64 @f37b0ec
Locked local repair (ours) & 5 ($5.47\times$) & $+4.85\%$ / $+1.29\%$ & $-1.14\%$ & $+0.0001$ & $+32.75\%$ & $-7.28\%$ \\ % src: group-summary.csv local64 rows; costSummary.newContentNewStyle.fivePassOverOriginalMedian 5.467; temporal.summary local64 @f37b0ec
Original + flow blend ($\alpha=0.5$) & 1 & -- & -- & -- & -- & $-71.38\%$ \\ % src: temporal.summary flowBlend @f37b0ec
Local repair + flow blend & 5 & -- & -- & -- & -- & $-73.82\%$ \\ % src: temporal.summary local64Flow @f37b0ec
\bottomrule
\end{tabular}}
\end{table}
'''
    resultsTight = r'''
\paragraph{Boundary-context diagnosis of the static leak.} A horizontal flip of the content keeps the fragment on the left edge of the raw output, a vertical flip moves it vertically, and reflect-padding by 64 pixels pushes it into the added border, which the crop removes: the leak is anchored to the boundary, not to a coordinate; which layer produces it (zero-padded LoE / depth-wise convolutions or the corner starts of the snake scans) is untested. % src: REPORT.md "Result in brief", §1 @f37b0ec; layer candidates = our reading of ARCHI/LoE.py:28-30, SS2D_Encoder.py:48-55, archi_utils.py:54-87 @b0911ac, untested
Table~\ref{tab:boundary}: on the 24 unseen-style cases the locked local repair raises the style distance by $+4.85\%$ on average (median $+1.29\%$; 16/24 higher) against $+11.48\%$ for whole-image padding and $+20$--$22\%$ for the four-view mean / median, edits a median $2.43\%$ of the pixels and leaves all 28 interiors ($\geq64$ pixels from the edge) bitwise unchanged; on the four unseen contents with the development style it costs $+32.75\%$, fragments remain for the unseen styles s05 and s06''' + figref + r''', and its five forwards take a median $5.47\times$ the single-forward time. % src: evidence.json independentChecks, costSummary.newContentNewStyle, group-summary.csv @f37b0ec; REPORT.md §4
On five eight-frame clips it lowers the paired warping error by $7.28\%$ (all five sequences); the flow blend lowers it by $71.38\%$ while the blended cows frame still shows the face --- a low warping error does not certify the absence of a static leak. % src: evidence.json temporal.summary (local64 -7.28, flowBlend -71.38) @f37b0ec; REPORT.md §5
The clips do not replace Table~\ref{tab:video}, the changes are means over correlated cases without confidence intervals, VGG distances are not a perceptual verdict, the rule is a heuristic, and flip-and-average self-ensembling is prior art~\citep{lim2017edsr}: the contribution is the diagnosis and the bounded transfer test, not a new method. % src: REPORT.md §3, §6 @f37b0ec
\begin{table}[t]
\centering\footnotesize
\caption{Boundary-context follow-up (CPU only, x8 weights): paired change against the original output per held-out case, averaged within each subset; VGG-19 style / content distances and RGB SSIM are proxies, not a perceptual or leak score. $\Delta E_{\mathrm{warp}}$: five eight-frame clips, development style. Forwards per frame (time relative to one forward).}
\label{tab:boundary}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llccccc@{}}
\toprule
 & & \multicolumn{3}{c}{12 unseen styles $\times$ 2 unseen contents (24 cases)} & Dev.\ style, 4 contents & 5 clips \\
\cmidrule(lr){3-5}
Method & Forwards & $\Delta$style mean / median & $\Delta$content mean & $\Delta$SSIM mean & $\Delta$style mean & $\Delta E_{\mathrm{warp}}$ \\
\midrule
Four-view mean & 4 & $+22.24\%$ / $+18.37\%$ & $-19.38\%$ & $+0.0226$ & $+24.43\%$ & $-35.83\%$ \\ % src: group-summary.csv mean4; temporal.summary mean4 @f37b0ec
Four-view median & 4 & $+20.01\%$ / $+17.06\%$ & $-17.90\%$ & $+0.0197$ & $+25.13\%$ & $-32.28\%$ \\ % src: group-summary.csv median4; temporal.summary median4 @f37b0ec
Whole-image reflect-64 & 1 ($1.46\times$) & $+11.48\%$ / $+7.73\%$ & $-2.75\%$ & $+0.0012$ & $+33.76\%$ & $-5.20\%$ \\ % src: group-summary.csv pad64; costSummary reflectOverOriginalMedian 1.461; temporal.summary reflect64 @f37b0ec
Locked local repair (ours) & 5 ($5.47\times$) & $+4.85\%$ / $+1.29\%$ & $-1.14\%$ & $+0.0001$ & $+32.75\%$ & $-7.28\%$ \\ % src: group-summary.csv local64; costSummary fivePassOverOriginalMedian 5.467; temporal.summary local64 @f37b0ec
Original + flow blend ($\alpha=0.5$) & 1 & -- & -- & -- & -- & $-71.38\%$ \\ % src: temporal.summary flowBlend @f37b0ec
\bottomrule
\end{tabular}}
\end{table}
'''
    if tight: results = resultsTight
    resultsMin = r'''
\paragraph{Boundary-context diagnosis of the static leak.} A horizontal flip of the content keeps the fragment on the left edge of the raw output, a vertical flip moves it vertically, and reflect-padding by 64 pixels pushes it into the added border, which the crop removes: the leak is anchored to the boundary, not to a coordinate; which layer produces it is untested. % src: REPORT.md "Result in brief", §1 @f37b0ec; layer candidates (zero-padded LoE / depth-wise convs, snake-scan corner starts) = our reading of ARCHI/LoE.py:28-30, SS2D_Encoder.py:48-55, archi_utils.py:54-87 @b0911ac, untested
Against the original output, on the 24 unseen-style cases the locked local repair raises the style distance by $+4.85\%$ on average (median $+1.29\%$; 16/24 higher) against $+11.48\%$ for whole-image padding and $+20$--$22\%$ for the four-view mean / median, edits a median $2.43\%$ of the pixels and leaves all 28 interiors ($\geq64$ pixels from the edge) bitwise unchanged; on the four unseen contents with the development style it costs $+32.75\%$, fragments remain for the unseen styles s05 and s06, and its five forwards take a median $5.47\times$ the single-forward time. % src: evidence.json independentChecks (newContentNewStyle n=24 mean 4.847 / median 1.292; newContentSameStyle n=4 mean 32.749), costSummary.newContentNewStyle (changedAreaPctMedian 2.426, fivePassOverOriginalMedian 5.467), group-summary.csv (pad64 +11.48; mean4 +22.24; median4 +20.01; local64 higher in 16/24) @f37b0ec; REPORT.md §4 (28 interiors bitwise unchanged; s05 / s06 failures); per-case table = research/cpu_leakage/REPORT.md
On five eight-frame clips it lowers the paired warping error by $7.28\%$; the flow blend lowers it by $71.38\%$ while the blended cows frame still shows the face --- a low warping error does not certify the absence of a static leak. % src: evidence.json temporal.summary (local64 -7.28 on all five sequences, flowBlend -71.38) @f37b0ec; REPORT.md §5
The clips do not replace Table~\ref{tab:video}, the changes are means over correlated cases without confidence intervals, VGG distances are not a perceptual verdict, the rule is a heuristic, and flip-and-average self-ensembling is prior art~\citep{lim2017edsr}: the contribution is the diagnosis and the bounded transfer test, not a new method. % src: REPORT.md §3, §6 @f37b0ec
'''
    if mini: results = resultsMin; noTable = False
    if noTable:
        results = results.split('\\begin{table}')[0]
        assert 'Table~\\ref{tab:boundary}: on the 24' in results, 'noTable anchor'
        results = results.replace('Table~\\ref{tab:boundary}: on the 24', 'Against the original output, on the 24')
    figure = r'''
\begin{figure}[t]
\centering
\figfile{../figs/r5_boundary_transfer.jpg}{0.5\textwidth}
\caption{Boundary-context follow-up on frame 0 of the unseen \texttt{soccerball} sequence: style reference, original \samam{} x8 output, locked local repair. Top: development style (Chardin portrait) --- the left-edge face fragment of the original is removed. Bottom: unseen style s05 --- a fragment remains after the repair. Source: \texttt{research/cpu\_leakage/transfer-and-failure.png} @f37b0ec.}
\label{fig:boundary}
\end{figure}
'''
    anchor = '\\label{fig:videoframes}\n\\end{figure}\n'
    assert tex.count(anchor) == 1, 'fig:videoframes anchor'
    add = results.strip('\n') + '\n' + (figure.strip('\n') + '\n' if withFigure else '')
    tex = tex.replace(anchor, anchor + add)
    # ---- conclusion / future work -----------------------------------------
    tex = rep(tex,
        'while stylising least strongly, and a training-free flow blend brings all three to 1.2--2.1$\\times$ the input floor. RQ4:',
        ('while stylising least strongly, and a training-free flow blend brings all three to 1.2--2.1$\\times$ the input floor; its static portrait leak follows the image boundary, and a pre-registered local repair keeps the interior unchanged at a median $+1.29\\%$ style-distance cost on 24 unseen-style cases, for five forwards and with fragments left in some unseen styles. RQ4:'),
        'conclusion RQ3')
    tex = rep(tex,
        'video-specific training with a temporal loss instead of inference-time blending;',
        'video-specific training with a temporal loss instead of inference-time blending; locating the layer behind the boundary sensitivity (zero-padded convolutions or the scan start) and testing whether AdaIN and \\stytr{} share it;',
        'future work')
    # ---- datasets and code --------------------------------------------------
    tex = rep(tex,
        'Full ablation numbers and efficiency details: \\texttt{results/r2/*.md}, \\texttt{results/r3/REPORT\\_LAB.md} in the repository.',
        'Full ablation numbers and efficiency details: \\texttt{results/r2/*.md}, \\texttt{results/r3/REPORT\\_LAB.md}; the boundary-context follow-up: \\texttt{research/cpu\\_leakage/REPORT.md} in the repository.',
        'datasets and code')
    # ---- contribution todo ---------------------------------------------------
    tex = rep(tex, '可分配的四条工作流：', '可分配的五条工作流：', 'todo count')
    tex = rep(tex,
        '两份报告骨架与数字核对、汇报提纲）。',
        '两份报告骨架与数字核对、汇报提纲）；(5) CPU 边界诊断与局部修复（翻转 / 补边对照、预注册局部规则、28 组新样例与 5 段短片，research/cpu\\_leakage @f37b0ec）。',
        'todo list')
    if mini:
        k0 = tex.find('(5) CPU 边界诊断与局部修复（'); assert k0 > 0 and tex.count('(5) CPU 边界诊断与局部修复（') == 1, 'todo mini anchor'
        k1 = tex.find('）', k0); assert k1 > k0
        tex = tex[:k0] + '(5) CPU 边界诊断与局部修复（research/cpu\\_leakage @f37b0ec）' + tex[k1+1:]
    # ---- header record -------------------------------------------------------
    tex = tex.replace('% =====================================================================\n% nndl-samam · AI3003 NNDL course project · FINAL REPORT (Week 14) · RUNNING TEXT WRITTEN, NUMBERS FILLED\n',
        '% =====================================================================\n% nndl-samam · AI3003 NNDL course project · FINAL REPORT (Week 14) · RUNNING TEXT WRITTEN, NUMBERS FILLED\n'
        f'% VARIANT {variant} (2026-09-30, 天才): boundary-context follow-up added (abstract, RQ3, Sec. 3.5 paragraph, Sec. 4.3 paragraph' + ('' if (noTable or mini) else ' + tab:boundary') + (' [mini texts]' if mini else '')
        + (' + fig:boundary' if withFigure else '') + ', conclusion, future work, datasets, contribution todo). Numbers from research/cpu_leakage @f37b0ec.\n'
        + (('% Cuts applied in this variant: ' + ', '.join(c.__name__ for c in cuts) + '. Tectonic 0.17 / XeTeX (2026-09-30): 12 pages, the 12th ~96% full (9 mm free); 0 Overfull, 0 undefined references, 0 missing figures; pdftotext kaggle = 1 (reference [17]).\n') if cuts else '% No cuts applied in this variant.\n'), 1)
    for c in cuts: tex = c(tex)
    (dst / 'paper/final/main.tex').write_text(tex, encoding='utf-8')
    # ---- refs.bib: EDSR entry ---------------------------------------------------
    bib = (dst / 'paper/refs.bib').read_text(encoding='utf-8')
    if 'lim2017edsr' not in bib:
        bib += '''
%% =====================================================================
%% 7. Test-time self-ensembling (added 2026-09-30 for the boundary-context follow-up)
%% =====================================================================
% verified 2026-09-30 (天才): Crossref 10.1109/CVPRW.2017.151 (CVPRW 2017, IEEE pp. 1132-1140, authors Lim, Son, Kim, Nah, Lee) + arXiv export API 1707.02921 (same title, 5 authors, 2017-07-10). CVF open-access page numbers not checked from here, so the IEEE numbers are printed. Cited for the geometric self-ensemble (Sec. 4.3 of the paper), which the boundary follow-up does not claim as new.
@inproceedings{lim2017edsr,
  author    = {Bee Lim and Sanghyun Son and Heewon Kim and Seungjun Nah and Kyoung Mu Lee},
  title     = {Enhanced Deep Residual Networks for Single Image Super-Resolution},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  pages     = {1132--1140},
  year      = {2017},
  doi       = {10.1109/CVPRW.2017.151}
}
'''
        (dst / 'paper/refs.bib').write_text(bib, encoding='utf-8')
    if withFigure:
        im = Image.open(root / 'study/figures/transfer-and-failure.png').convert('RGB')
        im = im.crop((0, 52, im.width, im.height))   # drop the in-image title line; keep the column headers
        im.save(dst / 'paper/figs/r5_boundary_transfer.jpg', quality=92)
    print(variant, 'written', (dst / 'paper/final/main.tex').stat().st_size, 'bytes')
recNote = '% cut 2026-09-30 (天才, page budget for the boundary-context paragraph; 区梓灏 delegated the decision): '
def cutCaption(tex):
    tex = rep(tex, 'both files are complete Lightning 2.3.0 checkpoints (289.3 / 293.7~MB), and all step counters (batch, optimizer step, scheduler, Adam \\texttt{step} over 186 states) equal \\texttt{global\\_step}, i.e.\\ the completed optimizer steps, with the final lr',
              'all step counters equal \\texttt{global\\_step} (completed optimizer steps), final lr', 'caption cut 1')
    tex = rep(tex, "patch; iterations $0.2\\times$ / $0.4\\times$ of 1M, a different lr-schedule form, content / id weights 7 / 70 / 1 in both vs.\\ the paper's 1 / 1 / 50.",
              "patch; the iterations, the lr-schedule form and the content / id weights (7 / 70 / 1 vs.\\ the paper's 1 / 1 / 50) differ.", 'caption cut 2')
    tex = rep(tex, '\\caption{Model size and cost at $512^2$ on the T4 (lab-lynx-01):',
              recNote + 'tab:size caption read-out shortened (pre-approved in the header): removed "both files are complete Lightning 2.3.0 checkpoints (289.3 / 293.7 MB), and all step counters (batch, optimizer step, scheduler, Adam step over 186 states) equal global_step, i.e. the completed optimizer steps" and "iterations 0.2x / 0.4x of 1M" (stated one clause earlier); every number kept is unchanged, \\caveat{} verbatim.\n\\caption{Model size and cost at $512^2$ on the T4 (lab-lynx-01):', 'caption record')
    return tex
def cutFigMethod(tex):
    return rep(tex, '\\figfile{../figs/method_overview.pdf}{0.8\\textwidth}', recNote + 'fig:method 0.8 -> 0.7\\textwidth (pre-approved in the header).\n\\figfile{../figs/method_overview.pdf}{0.7\\textwidth}', 'fig:method width')
def cutRW1(tex):
    return rep(tex, 'Mamba-ST~\\citep{botti2025mambast} is the only other Mamba-based style transfer model we know of; the \\samam{} supplementary contrasts it as an attention view against its own global-convolution view via the SSM--attention duality of Mamba-2~\\citep{dao2024mamba2}.',
               'Mamba-ST~\\citep{botti2025mambast} is the only other Mamba-based style transfer model we know of. ' + recNote + 'removed "; the SaMam supplementary contrasts it as an attention view against its own global-convolution view via the SSM-attention duality of Mamba-2 [dao2024mamba2]" (dao2024mamba2 stays cited in Sec. 2.2).', 'RW1')
def cutRW2(tex):
    return rep(tex, 'S4~\\citep{gu2021s4} (a linear ODE discretised into a recurrence whose unrolled form is a global convolution), Mamba~\\citep{gu2023mamba} (input-dependent $B$, $C$, $\\Delta$: the selective scan S6) and Mamba-2~\\citep{dao2024mamba2} (the duality between structured SSMs and masked attention) are recalled in Sec.~\\ref{sec:method}.',
               recNote + 'the S4 / Mamba parentheticals are repeated in Sec. 3.1; shortened.\nS4~\\citep{gu2021s4}, Mamba~\\citep{gu2023mamba} (the selective scan S6) and Mamba-2~\\citep{dao2024mamba2} (the SSM--attention duality) are recalled in Sec.~\\ref{sec:method}.', 'RW2')
def cutRunFiles(tex):
    return rep(tex, ' and the run files it cites (\\texttt{pool\\_scan\\_512.md}, \\texttt{styleid\\_set\\_512.md}, \\texttt{protocol\\_set\\_512.md}, \\texttt{variant\\_set\\_256.md}).',
               ' and the run files it cites. ' + recNote + 'file list (pool_scan_512.md, styleid_set_512.md, protocol_set_512.md, variant_set_256.md) removed from the running text; they are cited inside gap_attribution.md.\n', 'run files')
def cutSec36(tex):
    return rep(tex, 'protocol (\\texttt{numel} and \\texttt{thop} parameters, \\texttt{thop} and \\texttt{torch.utils.flop\\_counter} MACs, full-model and content-only latency, peak memory; definitions in the caption of Table~\\ref{tab:size})',
               'protocol (definitions in the caption of Table~\\ref{tab:size})', 'sec 3.6 list').replace('kernel-vs-scan comparison.', 'kernel-vs-scan comparison.\n' + recNote + 'Sec. 3.6: the list "(numel and thop parameters, thop and torch.utils.flop_counter MACs, full-model and content-only latency, peak memory; ...)" removed; it is the tab:size caption.', 1)
def cutSec32pointer(tex):
    return rep(tex, ' Parameters, MACs, latency and memory are measured as described in Sec.~\\ref{sec:eff-protocol}.', '\n' + recNote + 'Sec. 3.2 pointer sentence "Parameters, MACs, latency and memory are measured as described in Sec. 3.6." removed.\n', 'sec 3.2 pointer')
def cutSec35dup(tex):
    return rep(tex, '; a first run with three other styles serves only as a stability check', '', 'sec 3.5 dup').replace('in the reported run lab-tern-03.', 'in the reported run lab-tern-03.\n' + recNote + 'Sec. 3.5 clause "; a first run with three other styles serves only as a stability check" removed; Sec. 4.3 keeps the stability-check statement with its numbers.\n', 1)
def cutNoiseFloorDup(tex):
    return rep(tex, 'is the noise floor --- LPIPS 0.0255, FID 1.44, ArtFID 1.76, CFSD 0.0072 at $512^2$ --- not a confidence interval.',
               'is the noise floor (Table~\\ref{tab:ablation} caption), not a confidence interval.\n' + recNote + 'Sec. 4.2 opening: the four noise-floor numbers (LPIPS 0.0255, FID 1.44, ArtFID 1.76, CFSD 0.0072) are in the tab:ablation caption; the sentence points there instead.\n', 'noise floor dup')
def cutTodoBlock(tex):
    k0 = tex.index('\\noindent\\todo{区梓灏 分配并填写上表'); k1 = tex.index('由团队定。}', k0) + len('由团队定。}')
    orig = tex[k0:k1].replace('\n', ' ')
    new = ('% contribution-table TODO shortened in print 2026-09-30 (天才, page budget); the full instruction, verbatim:\n% ' + orig + '\n'
           '\\noindent\\todo{区梓灏 分配并填写上表（不得由 agent 代填）；五条可分配工作流 (1)--(5) 见上方源文件注释；每人的 Sections written / Presentation part / Share 由团队定。}')
    return tex[:k0] + new + tex[k1:]
def cutTitleTodo(tex):
    old = '\\todo{affiliation --- not supplied yet, 区梓灏 to fill (do not guess); Latin spelling and name order of the five authors (Ou Zihao / Zihao Ou; Pang Yinuo, Yao Yanshui, Chen Zihan, Wang Sihao) proposed by the coordinator, 区梓灏 to confirm}'
    assert tex.count(old) == 1, 'title todo'
    tex = tex.replace(old, '\\todo{affiliation --- 区梓灏 to fill (do not guess); Latin spelling / name order of the five authors to confirm (full note in the source)}')
    return rep(tex, '\\date{\\todo{submission date, Week 14}', '% title-block TODO shortened in print 2026-09-30 (天才, page budget); full text: ' + old.replace('\\todo{', '').rstrip('}') + '\n\\date{\\todo{submission date, Week 14}', 'title todo record')
def cutTab1Dup(tex):
    return rep(tex, 'come from one separate job (lab-quartz-02: same 800 pairs, same 40 reference paintings, same metric code; short-side resize + centre crop to $512^2$, PNG outputs) in which the official x8 checkpoint was re-run as an anchor;',
               'come from one separate job (lab-quartz-02, Sec.~\\ref{sec:r1}; short-side resize + centre crop to $512^2$, PNG outputs) in which the official x8 checkpoint was re-run as an anchor;', 'tab1 dup').replace('\\caption{Reproduction. Paper values (grey)', recNote + 'tab:repro caption: "same 800 pairs, same 40 reference paintings, same metric code" removed (stated in Sec. 4.1 Same-protocol baselines).\n\\caption{Reproduction. Paper values (grey)', 1)
if __name__ == '__main__':
    import sys
    which = sys.argv[2:] or ['AF3']
    for v in which:
        if v == 'B': build('B', False, [])
        if v == 'C': build('C', True, [])
        if v == 'B2': build('B2', False, [], tight=True)
        if v == 'C2': build('C2', True, [], tight=True)
        if v == 'A': build('A', False, [], tight=True, noTable=True)
        if v == 'AF1': build('AF1', False, [cutCaption, cutFigMethod, cutRW1, cutRW2, cutRunFiles, cutSec36], tight=True, mini=True)
        if v == 'AF2': build('AF2', False, [cutCaption, cutFigMethod, cutRW1, cutRW2, cutRunFiles, cutSec36, cutSec32pointer, cutSec35dup, cutNoiseFloorDup], tight=True, mini=True)
        if v == 'AF3': build('AF3', False, [cutCaption, cutFigMethod, cutRW1, cutRW2, cutRunFiles, cutSec36, cutSec32pointer, cutSec35dup, cutNoiseFloorDup, cutTab1Dup, cutTodoBlock, cutTitleTodo], tight=True, mini=True)
