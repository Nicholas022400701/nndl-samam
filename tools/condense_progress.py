# -*- coding: utf-8 -*-
"""Condense paper/progress/main.tex (coordinator 03:5xZ / 04:0xZ): four detail tables + their paragraphs out, evidence
paragraphs replaced by the short versions, one ablation-overview figure instead of four, no platform wording.
Every '% src:' / '% caveat verbatim' comment of a removed or merged paragraph is kept after the paragraph that absorbs it."""
import re, sys, shutil
sys.path.insert(0, '/data/samam/tools')
import condense_lib as C
import condense_progress_texts as T
SRC = '/data/samam/paper/progress/main.tex'
shutil.copy(SRC, '/tmp/progress_main.tex.b20')
d = C.Doc(SRC)
S = C.shorts_from_phase2b()

def merge(keep_prefix, new_text, cut_prefixes, extra_comments=()):
    i = d.set_par(keep_prefix, new_text)
    coms = list(extra_comments)
    for p in cut_prefixes:
        _, c = d.cut_par(p)
        coms += c
    i = d.find(new_text[:80])
    j = d.comments_after(i)
    d.insert(j, coms)

# 1 abstract
d.set_par(r'\samam{}~\citep{liu2025samam} (CVPR 2025) is a Mamba-based', T.ABSTRACT[0])
merge(r'Effective receptive fields were measured at $256^2$', T.ABSTRACT[1], [r'On 5 DAVIS sequences, frame-wise'], [T.COMPUTE_SRC])
# 2 intro
merge(r'Neural style transfer renders the content of one image', T.INTRO[0], [r'State space models offer a third option.'])
merge(r'We chose to reproduce this paper for four reasons.', T.INTRO[1], [r"The project follows the course's two suggestions"])
# 3 related
merge(r'\paragraph{Neural style transfer.}', T.RELATED[0], [r'\paragraph{State space models.}'])
merge(r'\paragraph{Video style transfer.}', T.RELATED[1], [r'\paragraph{Metrics and analysis tools.}'])
# 4 method
merge(r'Fig.~\ref{fig:method} summarises the architecture', T.METHOD, [r'The SAVSSM differs from the plain VSSM at four points', r'Training minimises a content loss on VGG-19 features'])
# 5 design
merge(r'\paragraph{R1 --- reproduction (done).}', T.R1_DESIGN, [], [T.COMPUTE_SRC])
d.set_par(r'\paragraph{R2 --- short-schedule training and ablations (done at 2000 steps).}', T.R2_DESIGN)
# 6 protocol differences
d.set_par(r'\paragraph{Evaluation images.}', T.EVAL_IMAGES)
d.set_par(r"\paragraph{Model version and the paper's efficiency row.}", T.MODEL_VERSION)
d.set_par(r'\paragraph{FID sample size.}', T.FID_SIZE)
merge(r'\paragraph{Training budget and seeds.}', T.BUDGET_HW, [r'\paragraph{Efficiency hardware.}'])
# 7 tab:repro caption
d.replace_exact(r'Kaggle T4, \texttt{mamba-ssm} scan.', r'T4, \texttt{mamba-ssm} scan.', 'repro cap 1')
d.replace_exact(r'come from one separate session (lab-quartz-02', r'come from one separate run (lab-quartz-02', 'repro cap 2')
d.replace_exact(r'(lab-quartz-04, Table~\ref{tab:styleid})', r'(lab-quartz-04)', 'repro cap 3', count=2)
# 8 RQ1
d.set_par(r'Done so far: environment and pinned upstream;', T.DONE)
d.set_par(r'\paragraph{Same-protocol baselines.}', T.SAME_PROTOCOL)
gap = S['GAP_SHORT']
old = r'the evidence is laid out in Appendix~\ref{app:attrib} and the read-outs are as follows.'
assert gap.count(old) == 1
gap = gap.replace(old, r'the full evidence with every number is in \texttt{results/r1/gap\_attribution.md} and the run files it cites (\texttt{pool\_scan\_512.md}, \texttt{styleid\_set\_512.md}, \texttt{protocol\_set\_512.md}, \texttt{variant\_set\_256.md}), and the read-outs are as follows.')
assert gap.count('% src: as Appendix A (') == 1 and gap.count('; caveats verbatim in Appendix A') == 1
gap = gap.replace('% src: as Appendix A (', '% src: (').replace('; caveats verbatim in Appendix A', '; caveats verbatim in the comments below')
merge(r'\paragraph{Where the gap to the paper comes from.}', gap,
      [r'The remaining candidates for the \samam{}-side exc', r'Candidate 3b, protocol details (lab-quartz-05', r'Candidate 1, released x8 $\neq$ reported model, is', r'\paragraph{Reference-pool scan.}'])
for lab in ['tab:pool', 'tab:styleid', 'tab:protocol']:
    d.remove_env(lab)
# 9 RQ2 training
d.replace_exact(r'(kernels st-r2-eval-02/03)', r'(runs st-r2-eval-02/03)', 'short cap')
d.set_par(r'The training run st-r2-train-01 (seed 0) reached 6675 steps', T.TRAIN_RUN)
d.set_par(r'The weighted loss terms (content$\times7$', T.TRAIN_LOSS)
d.set_par(r'\paragraph{Demonstration grids.}', T.DEMO)
d.set_par(r'An evaluation launched inside the training kernel failed', T.EVAL_FAIL)
d.remove_env('fig:curves')
# 10 tab:abl
d.set_par(r'\caption{Ablations at equal step budget (RQ2), 800 pairs.', T.ABL_CAPTION)
d.replace_exact(r'no evaluation (training curves only, Fig.~\ref{fig:e2}, Table~\ref{tab:e3}); no evaluation kernel registered', r'no evaluation (training curves only, Fig.~\ref{fig:ablall}); no evaluation job registered', 'abl row e1')
# 11 ablation paragraphs
d.set_par(r'\paragraph{(c) SAIN$\to$IN, paired seeds.}', T.ABL_C)
merge(r'\paragraph{(b) no LoE.}', T.ABL_BA, [r'\paragraph{(a) zigzag$\to$raster scan.}', r'\paragraph{Evaluation of (b) and (a)'])
de = S['DE_SHORT']
for a, b in [(r'(Table~\ref{tab:ablation}: LPIPS 0.96)', r'(Table~\ref{tab:abl}: LPIPS 0.96)'),
             (r'other learning rates (details in Appendix~\ref{app:abl}).', r'other learning rates.' + T.ABL_DE_TAIL),
             ('; caveats verbatim in Appendix B', '')]:
    assert de.count(a) == 1, a
    de = de.replace(a, b)
merge(r'\paragraph{(d) patch 8$\to$4.}', de, [r'\paragraph{(e) no identity loss.}', r"\paragraph{(e$'$) identity loss on for the first", r"\paragraph{(e$''$) warm start from the official x8 weights"])
d.set_par(r'\paragraph{Status of the ablation set and reading limits.}', T.ABL_STATUS)
d.remove_env('tab:e3')
# 12 figures: one overview instead of four
final = open('/data/samam/paper/final/main.tex', encoding='utf-8').read().split('\n')
k = [i for i, l in enumerate(final) if l.startswith(r'\figfile{../figs/r2_loss_curves.pdf}')]
assert len(k) == 1
cap = final[k[0] + 1]
assert cap.startswith(r'\caption{Training curves at the common 2000-step budget')
pos, _ = d.remove_env('fig:seedpair')
for lab in ['fig:e2', 'fig:ablb', 'fig:abla']:
    d.remove_env(lab)
d.insert(pos, [r'\begin{figure}[t]', r'\centering', r'\figfile{../figs/r2_loss_curves.pdf}{0.8\textwidth}', cap, r'\label{fig:ablall}', r'\end{figure}', ''])
# 13 ERF
d.replace_exact(r'Kernels st-r1-eval-01 and st-r1-erf-stytr2-01.', r'Runs st-r1-eval-01 and st-r1-erf-stytr2-01.', 'erf cap')
d.set_par(r'Table~\ref{tab:erf} and Fig.~\ref{fig:erf} give the ERF', T.ERF)
# 14 video
d.replace_exact(r'(RQ3; second-account run lab-tern-03, T4)', r'(RQ3; run lab-tern-03, T4)', 'video cap 1')
d.replace_exact(r'metrics suite of the training kernels', r'metrics suite of the training jobs', 'video cap 2')
d.set_par(r'Table~\ref{tab:video} and Fig.~\ref{fig:video} summarise lab-tern-03.', T.VIDEO)
d.set_par(r'The first run st-r3-video-01', T.VIDEO_RUN1)
d.set_par(r'Five limits bound the reading.', T.VIDEO_LIMITS)
# 15 efficiency
d.replace_exact(r'(RQ4, kernel st-r3-bench-01)', r'(RQ4, run st-r3-bench-01)', 'eff cap 1')
d.replace_exact(r'second-account session lab-lynx-01', r'run lab-lynx-01', 'eff cap 2')
i_size = d.find(r'\caption{Model size and cost at $512^2$ on the T4 (lab-lynx-01, second account)')
vis, com = C.Doc.split(d.lines[i_size])
cav = re.findall(r'\\caveat\{[^{}]*\}', vis)
assert len(cav) == 4, len(cav)
d.set_par(r'\caption{Model size and cost at $512^2$ on the T4 (lab-lynx-01, second account)', T.SIZE_CAPTION)
d.set_par(r'All numbers in this subsection are for the x8 checkpoint', T.R4_INTRO)
r4 = S['R4_SHORT']
old = r'Table~\ref{tab:size} and Fig.~\ref{fig:speed} (lab-lynx-01, both official checkpoints under the upstream protocol) settle four points, detailed in Appendix~\ref{app:eff}.'
assert r4.count(old) == 1 and r4.count('; caveats verbatim in Appendix C') == 1
r4 = r4.replace(old, r"\paragraph{Model size and the paper's Table~1 row.} Table~\ref{tab:size} (lab-lynx-01, both official checkpoints under the upstream protocol) settles four points, detailed in \texttt{results/r3/REPORT\_LAB.md}.").replace('; caveats verbatim in Appendix C', '')
merge(r"\paragraph{Model size and the paper's Table~1 row.}", r4, [r"The earlier wording on the paper's \pv{77.1}~G"])
i = d.find(r4[:80])
j = d.comments_after(i)
d.insert(j, ['', T.CKPT_PAR(cav) + ' % src: moved verbatim (the four \\caveat{} sentences and the read-out) from the tab:size caption; results/r3/lab_summary.json checkpoint_metadata @5267fc6 (lab-lynx-02), app/lab/checkpoint_job.py @2589c5c; paper/paper_facts.md §3/§4/§9'])
# 16 problems / plan / risks
d.set_par(r'The official \texttt{mamba-ssm} wheel', T.PROBLEMS)
d.set_par(r'The experimental programme is complete except', T.NEXT)
d.replace_exact(r'Week-10 items ran on the second Kaggle account (job ids in brackets; all landed 09-29).', r'Week-10 items ran through the job scheduler (job ids in brackets; all landed 09-29).', 'plan cap')
d.set_par(r'Risks and fall-backs.', T.RISKS)
# 17 figure widths
t = d.text()
for f, w in [('r1_erf.pdf', '0.6'), ('r3_video_quality.pdf', '0.7'), ('r3_efficiency.pdf', '0.6'), ('method_overview.pdf', '0.85')]:
    m = re.findall(r'\\figfile\{\.\./figs/' + re.escape(f) + r'\}\{[0-9.]+\\textwidth\}', t)
    assert len(m) == 1, (f, m)
    t = t.replace(m[0], r'\figfile{../figs/%s}{%s\textwidth}' % (f, w))
d.lines = t.split('\n')
# 18 header note
hdr = r'% 2026-09-29 (agent D, condensed per the coordinator 03:5xZ / 04:0xZ): target <= 9 pages incl. tables and figures. tab:pool / tab:styleid / tab:protocol / tab:e3 and the paragraphs behind them are out (their numbers stay in one paragraph each, pointing to the results files); four ablation figures replaced by B''s overview (fig:ablall); no platform wording (jobs / job scheduler / T4 only); every qualifier is kept, every removed paragraph''s % src / % caveat verbatim comments stay in the file after the paragraph that absorbed it.'.replace("''", "'")
i = d.find(r'\documentclass')
d.insert(i, [hdr])
d.save()
print('saved', len(d.lines), 'lines')
