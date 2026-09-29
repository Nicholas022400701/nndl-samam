# -*- coding: utf-8 -*-
"""final/main.tex: de-platformisation (03:4xZ rule), page condensing (03:5xZ decision ①–⑦), Appendix B/C -> repository
pointers, Appendix A <= 2 pages, author-name \todo (coordinator 04:1xZ). Also scrubs platform traces from % comments in
progress/main.tex and adds the same author \todo there. Idempotence is not attempted: run once on the d143951+ state."""
import re, sys
sys.path.insert(0, '/data/samam/tools')
from condense_lib import Doc
import condense_final_texts as T
from condense_progress_texts import COMPUTE, COMPUTE_SRC, ABL_DE_TAIL

F = '/data/samam/paper/final/main.tex'
P = '/data/samam/paper/progress/main.tex'
d = Doc(F)

# ---------------------------------------------------------------- header / author comments
d.replace_exact(r"""% \todo{} now names the kernel that will produce the missing value (second
% Kaggle account, "预计 09-29"). \caveat{} = qualifier quoted verbatim from the""",
r"""% \todo{} names the run that will produce a missing value ("预计 09-29").
% \caveat{} = qualifier quoted verbatim from the""")
d.replace_exact("只进 paper/，不进 Kaggle（含禁词 bnbu）", "只进 paper/，不进任何 run 输出（含禁词 bnbu）")
d.replace_exact("姓名只进 paper/ 与 Notion，不进 Kaggle。", "姓名只进 paper/ 与 Notion，不进任何 run 输出。")
# author \todo: spelling / order of the five Latin names
AUTH_OLD = r"\normalsize \todo{student IDs and affiliation --- not supplied yet, 区梓灏 to fill (do not guess)}}"
d.replace_exact(AUTH_OLD, r"\normalsize \todo{student IDs and affiliation --- not supplied yet, 区梓灏 to fill (do not guess)}\\" + "\n" + T.AUTHOR_TODO + "}")

# ---------------------------------------------------------------- abstract + protocol (compute sentence)
d.replace_exact(T.ABSTRACT_COMPUTE_OLD, T.ABSTRACT_COMPUTE_NEW)
i = d.find(r"The upstream repository is pinned at commit")
vis, com = Doc.split(d.lines[i])
assert T.PROTOCOL_OLD in vis
vis = vis.replace(T.PROTOCOL_OLD, T.PROTOCOL_NEW).rstrip() + ' ' + COMPUTE
d.lines[i] = vis + ' ' + com
d.insert(i + 1, [COMPUTE_SRC])

# ---------------------------------------------------------------- intro / related / method caption
for pre, txt in zip([r"Neural style transfer renders the content", r"We chose this paper for four reasons.", r"Following the course's two suggestions"], T.INTRO):
    d.set_par(pre, txt)
for pre, txt in zip([r"Gatys et al.~\citep{gatys2015neural,gatys2016image} defined style", r"S4~\citep{gu2021s4} discretises", r"Ruder et al.~\citep{ruder2016video} introduced", r"LPIPS~\citep{zhang2018lpips} between the stylised image"], T.RELATED):
    d.set_par(pre, txt)
d.set_par(r"\caption{\samam{} as we read it", T.METHOD_CAPTION)

# ---------------------------------------------------------------- de-platformisation of running text / captions / rows
for old, new in [
    ("seed 2 on the second account with the ported code", "seed 2 with the ported code"),
    ("A second session (lab-lynx-01)", "A second run (lab-lynx-01)"),
    ("anchor re-run in the baseline session", "anchor re-run in the baseline job"),
    ("ran \\samam{} x8, \\stytr{} and AdaIN in one session (", "ran \\samam{} x8, \\stytr{} and AdaIN in one job ("),
    ("Seed 2 ran on the second account with the ported", "Seed 2 ran with the ported"),
    ("all variants registered on the second Kaggle account have run", "all registered variants have run"),
    ("; 新号 B GPU 墙钟 13.13 h / 18)", ")"),
    ("official weights, \\samam{} x8; kernel lab-tern-03, T4;", "official weights, \\samam{} x8; run lab-tern-03, T4;"),
    ("are in the Kaggle output of lab-tern-03", "are in the job output of lab-tern-03"),
    ("log--log, on a Kaggle T4 (kernel st-r3-bench-01);", "log--log, on the T4 (run st-r3-bench-01);"),
    ("\\caption{Resolution scaling on a Kaggle T4 (kernel st-r3-bench-01):", "\\caption{Resolution scaling on the T4 (run st-r3-bench-01):"),
    ("$^\\ddagger$: session lab-lynx-01", "$^\\ddagger$: run lab-lynx-01"),
    ("exists only in the Kaggle output.}", "exists only in the job output.}"),
    ("while x8 falls inside again in the same kernel, so", "while x8 falls inside again in the same run, so"),
    ("(b) 的评测结论等评测 kernel 出数", "(b) 的评测结论等评测 run 出数"),
    (T.DATASETS_OLD, T.DATASETS_NEW),
    # stale pointers to the progress report (its 256^2 half-table was moved out on 2fe455e)
    ("the $256^2$ values are in the progress report)", "the $256^2$ values: \\texttt{results/r2/seed\\_pair3.md}, \\texttt{abl\\_ab\\_eval.md})"),
    ("are tabulated in the progress report)", "are tabulated in \\texttt{results/r2/seed\\_pair3.md}, \\texttt{abl\\_ab\\_eval.md} and \\texttt{abl\\_cd\\_table.md})"),
]:
    d.replace_exact(old, new)

# ---------------------------------------------------------------- condensed paragraphs / captions
d.set_par(r"All our efficiency, video and high-resolution numbers are for the x8 checkpoint; the version is stated next to each of them and the two checkpoints are never listed as one model. The paper's", T.MODEL_VERSION)
d.set_par(r"\caption{Reproduction. Paper values (grey)", T.REPRO_CAPTION)
d.set_par(r"Fig.~\ref{fig:erf} gives the ERF", T.ERF)
d.set_par(r"Table~\ref{tab:video} and Figs.~\ref{fig:video}--\ref{fig:videoframes} summarise", T.VIDEO)
i = d.set_par(r"\caption{Model size and cost at $512^2$", T.SIZE_CAPTION)
d.insert(i + 1, [T.SIZE_CAPTION_SRC_ADD])
d.replace_exact(T.R4_APPREF_OLD, T.R4_APPREF_NEW)
d.set_par(r"The evaluation images differ from the paper's:", T.THREATS)
d.set_par(r"RQ1: the released x8 weights do not reproduce", T.CONCLUSION[0])
d.set_par(r"Under an independent protocol, the paper's claims fare differently.", T.CONCLUSION[1])
i = d.find(r"Code, the pinned upstream commit,")
vis, com = Doc.split(d.lines[i])
d.lines[i] = vis.rstrip() + T.DATASETS_TAIL + ' ' + com

# ---------------------------------------------------------------- figure widths
def set_width(figfile, new):
    k = [j for j, l in enumerate(d.lines) if l.startswith(r'\figfile{' + figfile + '}')]
    assert len(k) == 1, (figfile, k)
    d.lines[k[0]] = re.sub(r'\{[\d.]+\\textwidth\}', '{' + new + r'\textwidth}', d.lines[k[0]])
for f, w in [('../figs/r2_loss_curves.pdf', '0.7'), ('../figs/r1_erf.pdf', '0.7'), ('../figs/r1_attribution_chain.pdf', '0.7'),
             ('../figs/method_overview.pdf', '0.9'), ('../figs/r3_demo_grid.jpg', '0.85'), ('../figs/r3_video_quality.pdf', '0.9'),
             ('../figs/r3_video_frames.pdf', '0.85'), ('../figs/r3_efficiency.pdf', '0.85'), ('../figs/r3_speed.pdf', '0.85')]:
    set_width(f, w)

# ---------------------------------------------------------------- Appendix A condensed
d.set_par(r"Fig.~\ref{fig:attrib} lays out", T.APP_INTRO)
d.set_par(r"\paragraph{Candidates 4, 2 and 3a.}", T.APP_423A)
d.set_par(r"\paragraph{Candidates 3b and 1.}", T.APP_423B)

# ---------------------------------------------------------------- Appendix B / C removed; their % comments kept next to the body paragraphs
def cut_section(title_prefix):
    s = d.find(title_prefix)
    e = s + 1
    while e < len(d.lines) and not (d.lines[e].startswith(r'\section') or d.lines[e].startswith(r'\end{document}')):
        e += 1
    block = d.lines[s:e]
    del d.lines[s:e]
    coms = []
    for l in block[1:]:
        vis, com = Doc.split(l)
        if vis.strip() and not l.startswith('%'):
            coms.append('% [former appendix paragraph, removed 04:xxZ; text now = the short version above + repository files] ' + vis.strip()[:160].replace('\n', ' ') + ' ...')
        if com:
            coms.append(com if com.startswith('%') else '% ' + com)
    return coms
coms_eff = cut_section(r"\section{Efficiency details}\label{app:eff}")
coms_abl = cut_section(r"\section{Ablation details}\label{app:abl}")
# body pointers replacing the appendix refs
d.replace_exact(r"(all numbers in Appendix~\ref{app:abl})", r"(all numbers in \texttt{results/r2/abl\_ab\_eval.md})")
i = d.find(r"\paragraph{(d), (e), (e$'$), (e$''$).} Patch 8$\to$4 costs")
vis, com = Doc.split(d.lines[i])
assert r"(details in Appendix~\ref{app:abl})." in vis and '8.43' not in vis
vis = vis.replace(r"(details in Appendix~\ref{app:abl}).", r"(details in \texttt{results/r2/abl\_cd\_table.md}).") + ABL_DE_TAIL
d.lines[i] = vis.rstrip() + ' ' + com
j = d.comments_after(i)
d.insert(j, ['% ---- % src / % caveat records of the former Appendix B (ablation details), kept here:'] + coms_abl)
i = d.find(r"Table~\ref{tab:size} and Fig.~\ref{fig:speed} (lab-lynx-01, both official checkpoints under the upstream protocol) settle four points")
j = d.comments_after(i)
d.insert(j, ['% ---- % src / % caveat records of the former Appendix C (efficiency details), kept here:'] + coms_eff)
assert 'app:abl' not in d.text() and 'app:eff' not in d.text()
# collapse triple blank lines
t = re.sub(r'\n{3,}', '\n\n', d.text())
open(F, 'w', encoding='utf-8').write(t)

# ---------------------------------------------------------------- progress/main.tex: comment traces + author \todo
p = Doc(P)
for old, new, cnt in [
    ("kernel 2026-09-28 21:25:52–22:05:10Z", "run 2026-09-28 21:25:52–22:05:10Z", 1),
    ("kernel 23:07:38–23:37:08Z", "run 23:07:38–23:37:08Z", 1),
    ("kernel and recomputed columns agree", "job and recomputed columns agree", 1),
    ("kernel 2026-09-28 20:45:27–21:18:09Z", "run 2026-09-28 20:45:27–21:18:09Z", 1),
    ("(b) 的评测结论等评测 kernel 出数", "(b) 的评测结论等评测 run 出数", 1),
    ("; 新号 B GPU 墙钟 13.13 h / 18)", ")", 1),
    ("% src (GPU quota): 作战室 §8 R2 B 02:5xZ (新号 B GPU 墙钟 13.13 h / 18；无在跑、不再登记新 GPU 作业)", "% src (GPU hours): 作战室 §8 R2 B 02:5xZ (无在跑、不再登记新 GPU 作业)", 1),
]:
    p.replace_exact(old, new, count=cnt)
p.replace_exact(AUTH_OLD, r"\normalsize \todo{student IDs and affiliation --- not supplied yet, 区梓灏 to fill (do not guess)}\\" + "\n" + T.AUTHOR_TODO + "}")
p.save()
print('done')
