# Paper build report

Built 2026-11-03 14:49 UTC from source commit `eb787cf` (run 41657019169) with XeLaTeX; PDFs in this directory are overwritten by every build and are not hand-edited.

| document | pages | limit | Overfull | Underfull | LaTeX errors | \todo | missing figures | widow lines? |
|---|---|---|---|---|---|---|---|---|
| progress | 12 | 12 | 0 | 0 | 0 | 1 | 0 | 1 |
| final | 12 | 12 | 0 | 3 | 0 | 2 | 0 | 0 |

Status: FAILED - figure sources contain CJK text (see check_fig_cjk output); check_tex.py reported problems


Possible widow lines in progress.pdf (heuristic, check by eye):
```
p9: about stylisation quality.
```


Static checks (paper/verify/check_tex.py):
```
[progress/main.tex] brace depth at end = -1 FIRST NEGATIVE at char 2240
  environments: all paired
  cite keys used: 32; missing in refs.bib: none
  labels: 18; refs: 17; undefined refs: none; unused labels: ['sec:abl']
  \todo count: 2; \pv count: 32; figfiles: ['../figs/method_overview.pdf', '../figs/r2_loss_curves.pdf']
[final/main.tex] brace depth at end = -1 FIRST NEGATIVE at char 2138
  environments: all paired
  cite keys used: 33; missing in refs.bib: none
  labels: 17; refs: 14; undefined refs: none; unused labels: ['sec:eff', 'sec:eff-protocol', 'sec:r2']
  \todo count: 3; \pv count: 47; figfiles: ['../figs/method_overview.pdf', '../figs/r1_attribution_chain_compact.pdf', '../figs/r1_erf.pdf', '../figs/r3_video_frames.pdf']
[refs.bib] entries: 33; keys unique: True; unused keys: []
PROBLEMS FOUND
```


Figure sources, CJK characters per file (tools/check_fig_cjk.py; must all be 0):
```
source                                             target pdf                 CJK  sample
mech/figs/erf_cdf.svg                              r1_erf_cdf.pdf                0  
mech/figs/erf_r256.svg                             r1_erf_r256.pdf               0  
mech/figs/erf_r512.svg                             r1_erf.pdf                    0  
mech/figs/method_overview.svg                      method_overview.pdf           0  
mech/figs/r1_attribution_chain.svg                 r1_attribution_chain.pdf      0  
mech/figs/r1_attribution_chain_compact.svg         r1_attribution_chain_compact.pdf    0  
results/r2/abl_a_train_curves_en.svg               r2_abl_a_curves.pdf           0  
results/r2/abl_b_train_curves_en.svg               r2_abl_b_curves.pdf           0  
results/r2/abl_c_curves.svg                        r2_abl_c_curves.pdf           0  
results/r2/abl_d_curves.svg                        r2_abl_d_curves.pdf           0  
results/r2/abl_e2_curves.svg                       r2_abl_e2_curves.pdf          0  
results/r2/abl_e3_curves.svg                       r2_abl_e3_curves.pdf          0  
results/r2/abl_e_curves.svg                        r2_abl_e_curves.pdf           0  
results/r2/abl_eval_bars.svg                       r2_abl_eval_bars.pdf          0  
results/r2/abl_overview.svg                        r2_loss_curves.pdf            0  
results/r2/seed_pair3_curves_en.svg                r2_seed_pair3_curves.pdf      0  
results/r2/seed_pair_curves.svg                    r2_seed_pair_curves.pdf       0  
results/r2/train01_losses.svg                      r2_pilot_curves.pdf           0  
results/r3/fig_bench_scaling.svg                   r3_efficiency.pdf            54  像素数方形输出延迟中位内
results/r3/fig_lab_speed.svg                       r3_speed.pdf                  0  
results/r3/fig_lab_video_quality.svg               r3_video_quality.pdf          0  
results/r3/fig_video_stability.svg                 r3_video_stability.pdf       45  时序（越低稳；点个列风格
results/r3/video_demo/poster_typical_dog_grid.svg  r3_video_frames.pdf           0  

23 MAP entries; 2 source(s) with CJK text; 0 missing.
```
