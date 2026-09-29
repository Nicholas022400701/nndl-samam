# -*- coding: utf-8 -*-
"""progress/main.tex: the coordinator's three points on progress.pdf @14456b5 (05:2xZ).
 1. fig:video (results/r3/fig_lab_video_quality.svg) removed: unreadable at 0.7\textwidth (rule: a figure shrunk below legibility is
    dropped, not shrunk); all numbers are in tab:video, whose caption gets the SVG pointer.
 2. tab:abl: no \resizebox (was ~6.5 pt); natural width at \footnotesize if it fits, two long cells shortened.
 3. Risks and fall-backs becomes a paragraph heading and tab:plan is placed after it with [H] (float package), so the paragraph is no
    longer split from its section by the table.
Run from /data/samam:  python3 tools/condense_progress6.py && python3 paper/verify/check_tex.py"""
import sys
sys.path.insert(0, '/data/samam/tools')
from condense_lib import Doc

d = Doc('/data/samam/paper/progress/main.tex')
R = d.replace_exact

# 1. fig:video
R(r"""Table~\ref{tab:video} and Fig.~\ref{fig:video} summarise lab-tern-03.""",
  r"""Table~\ref{tab:video} summarises lab-tern-03.""", 'fig:video text ref')
R(r"""ms/frame = median content-branch time over 450 frames (style embedding cached); for the variants it is the added cost.}""",
  r"""ms/frame = median content-branch time over 450 frames (style embedding cached); for the variants it is the added cost. Per-stream bars: \texttt{results/r3/fig\_lab\_video\_quality.svg} (C).}""", 'tab:video caption pointer')
s, block = d.remove_env('fig:video')
d.insert(s, ["% fig:video (results/r3/fig_lab_video_quality.svg, four bar panels) removed 2026-09-29 (coordinator 05:2xZ: unreadable at 0.7\\textwidth;",
             "% a figure that has to be shrunk below legibility is dropped, not shrunk); all its numbers are in tab:video. Former figure block:"] +
          ['% ' + l for l in block])

# 2. tab:abl without \resizebox
i = d.find(r"""\label{tab:abl}""", 'tab:abl label')
assert d.lines[i + 1] == r"""\resizebox{\textwidth}{!}{%""", d.lines[i + 1]
del d.lines[i + 1]
j = i + 1
while not d.lines[j].startswith(r"""\end{tabular}"""):
    j += 1
assert d.lines[j] == r"""\end{tabular}}""", d.lines[j]
d.lines[j] = r"""\end{tabular}"""
# font: \scriptsize -> \footnotesize (checked after compile: must give 0 Overfull, else revert to \scriptsize)
k = i - 2
assert d.lines[k] == r"""\centering\scriptsize""", d.lines[k]
d.lines[k] = r"""\centering\footnotesize"""
R(r""" & (e$'$) identity off after step 500 / 500 / 1000 (s0 1599, s1 1700, s0 1700) & \multicolumn{8}{c}{no evaluation (training curves only, Fig.~\ref{fig:ablall}); no evaluation job registered} \\""",
  r""" & (e$'$) identity switched off & \multicolumn{8}{c}{3 runs (off after step 500 / 500 / 1000): not evaluated; curves in Fig.~\ref{fig:ablall}} \\""", 'e-prime row')
R(r""" & (e$''$) warm start from official x8, identity off (5000) & \multicolumn{8}{c}{no evaluation (training curves only; text)} \\""",
  r""" & (e$''$) warm start, identity off & \multicolumn{8}{c}{official x8 weights, 5000 steps: not evaluated; curves in the text} \\""", 'e-double-prime row')

# 3. Risks paragraph + tab:plan after it
R(r"""\usepackage{multirow}""", r"""\usepackage{multirow}
\usepackage{float}""", 'float package')
i = d.find(r"""Risks and fall-backs. The GPU-hour budget""", 'risks paragraph')
d.lines[i] = r"""\paragraph{Risks and fall-backs.}""" + d.lines[i][len('Risks and fall-backs.'):]
end = d.comments_after(i)          # index after the paragraph's trailing comment lines
s, block = d.remove_env('tab:plan')
assert s < i
shift = len(block)
i -= shift; end -= shift
block[0] = block[0].replace(r"""\begin{table}[h]""", r"""\begin{table}[H]""")
assert block[0] == r"""\begin{table}[H]""", block[0]
d.insert(end, block)
d.save()
print('condense_progress6 applied; lines', len(d.lines))

# ---- 5. (coordinator 06:2xZ, after 3d00a93) the paragraph before tab:abl ended with a one-line widow under the top float on
# p.6 ('(style14 3.1x / 3.4x).' looked like table overflow). Shortened by ~40 characters so it ends on p.5; same facts.
# (applied separately after the first run of this script; kept here for the record)
#   old: "Table~\ref{tab:short} evaluates the step-6675 and step-2000 checkpoints on the 800 pairs against the official x8 weights.
#         After 6675 steps the FID, ArtFID and CFSD at $512^2$ are already below the values of the official weights on this set,
#         while the VGG content and style losses are $1.5\times$--$3.1\times$ higher and SSIM is lower; at $256^2$ FID and ArtFID
#         are above the official values. The gap concentrates in the style statistics (style14 $3.1\times$ / $3.4\times$)."
#   new: "Table~\ref{tab:short} evaluates the step-6675 / step-2000 checkpoints on the 800 pairs against the official x8 weights.
#         After 6675 steps FID, ArtFID and CFSD at $512^2$ are below the official weights' values, while the VGG content and style
#         losses are $1.5\times$--$3.1\times$ higher (style14 $3.1\times$ / $3.4\times$) and SSIM is lower; at $256^2$ FID and
#         ArtFID are above them --- the gap concentrates in the style statistics."
