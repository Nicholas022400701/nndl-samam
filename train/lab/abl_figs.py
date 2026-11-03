#!/usr/bin/env python3
"""abl_figs.py — English figures for the report (D's list, 09-29 02:3xZ). Data come only from results/r2/raw/*/{results,artifacts}/losses.json and the eval summaries.

  results/r2/abl_overview.svg          fig:curves  — 2x2 panels content x7 / style x7 (log y) / id1 x70 / id2 x1 vs step (0-2000, 100-step running mean), all variants.
  results/r2/abl_eval_bars.svg         tab:ablation companion — delta % vs the same-seed baseline: training-loss end window + 512^2 + 256^2 eval (8 metrics);
                                        delta = value - same-seed baseline (paired, as in abl_train_compare.py / abl_eval_compare.py); grey band = baseline three-seed [min, max] relative to s0 (noise floor, not a CI); red = |delta| > (max - min).
  results/r2/seed_pair3_curves_en.svg  fig:seedpair — baseline s0/s1/s2 vs (c) SAIN->IN s0/s1/s2 (content, style).
  results/r2/abl_b_train_curves_en.svg / abl_a_train_curves_en.svg — same content as abl_<tag>_train_curves.svg with English labels.
Fonts: Arial (fallback Liberation Sans); text is embedded as glyph outlines (svg.fonttype=path) so the PDF conversion does not depend on installed fonts."""
import json, os, statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
matplotlib.rcParams.update({'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'legend.fontsize': 7,
                            'axes.unicode_minus': False, 'svg.fonttype': 'path'})
O = '/data/samam/results/r2'; R = os.path.join(O, 'raw'); N = 2000; W = 100; DS = 4
LOSS = [('loss_content', 'content ×7'), ('loss_style', 'style ×7'), ('id_loss1', 'identity-1 ×70'), ('id_loss2', 'identity-2 ×1')]

def load(slug):
    for sub in ('results', 'artifacts'):
        p = os.path.join(R, slug, sub, 'losses.json')
        if os.path.isfile(p):
            d = json.load(open(p)); return [dict(zip(d['columns'], r)) for r in d['rows']]
    return None
def smooth(rows, k, n=N, w=W):
    v = [r[k] for r in rows[:n]]; return [st.mean(v[max(0, i - w + 1):i + 1]) for i in range(len(v))]
def plot(ax, rows, k, n=N, **kw):
    if not rows: return
    y = smooth(rows, k, n); ax.plot(range(0, len(y), DS), y[::DS], **kw)
def win(rows, lo, hi, k):
    v = [r[k] for r in rows if lo <= r['step'] < hi]; return st.mean(v) if v else None

BASE = {0: 'st-r2-train-01', 1: 'st-r2-base-s1-01', 2: 'lab-otter-01'}; C = {0: 'st-r2-abl-c-01', 1: 'st-r2-abl-c-s1-01', 2: 'lab-otter-02'}
A, B, D, E = 'lab-maple-01', 'lab-maple-02', 'st-r2-abl-d-01', 'st-r2-abl-e-01'
E2 = [('st-r2-abl-e2-01', 500, "(e′) identity off @500, s0"), ('lab-heron-01', 500, "(e′) identity off @500, s1"), ('lab-heron-02', 1000, "(e′) identity off @1000, s0")]
E4 = 'lab-cedar-01'
L = {k: load(v) for k, v in {**{f'base{s}': v for s, v in BASE.items()}, **{f'c{s}': v for s, v in C.items()}, 'a': A, 'b': B, 'd': D, 'e': E, 'e4': E4}.items()}
for slug, _, _ in E2: L[slug] = load(slug)
missing = [k for k, v in L.items() if v is None]; print('missing:', missing)
LS3 = ['-', '--', ':']; COL = {'base': 'black', 'a': 'tab:blue', 'b': 'tab:orange', 'c': 'tab:green', 'd': 'tab:purple', 'e': 'tab:red', 'e2': 'tab:brown', 'e4': '0.45'}

# ---------- fig 1: abl_overview.svg ----------
# 2026-11-03: legend '(e) no identity (collapses)' -> '(constant)' to match the hand-edited results/r2/abl_overview.svg (report round 6, R6-10: the run never leaves the near-constant output of the initialisation).
fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=True)
for ax, (k, name) in zip(axs.flat, LOSS):
    idpanel = k.startswith('id_')
    for s in (0, 1, 2): plot(ax, L[f'base{s}'], k, color=COL['base'], ls=LS3[s], lw=0.9, alpha=0.85)
    plot(ax, L['a'], k, color=COL['a'], lw=1.1); plot(ax, L['b'], k, color=COL['b'], lw=1.1)
    for s in (0, 1, 2): plot(ax, L[f'c{s}'], k, color=COL['c'], ls=LS3[s], lw=0.9)
    plot(ax, L['d'], k, color=COL['d'], lw=1.0)
    if not idpanel:
        plot(ax, L['e'], k, color=COL['e'], lw=1.1); plot(ax, L['e4'], k, color=COL['e4'], ls='--', lw=1.1)
    for i, (slug, off, lab) in enumerate(E2):
        rows = L[slug]
        if rows is None: continue
        plot(ax, [r for r in rows if r['step'] < off] if idpanel else rows, k, color=COL['e2'], ls=LS3[i], lw=0.9)
    for off, ls in ((500, '--'), (1000, ':')): ax.axvline(off, color=COL['e2'], ls=ls, lw=0.6, alpha=0.7)
    ax.set_title(name + (' (identity-off runs omitted)' if idpanel else '')); ax.grid(alpha=0.3, lw=0.4); ax.set_xlim(0, N)
    if k == 'loss_style': ax.set_yscale('log')
    if idpanel: ax.set_yscale('log')
for ax in axs[1]: ax.set_xlabel('training step (100-step running mean)')
handles = [Line2D([], [], color=COL['base'], ls=LS3[s], lw=0.9, label=f'baseline s{s}') for s in (0, 1, 2)] + \
          [Line2D([], [], color=COL['a'], lw=1.1, label='(a) zigzag→raster scan'), Line2D([], [], color=COL['b'], lw=1.1, label='(b) no LoE')] + \
          [Line2D([], [], color=COL['c'], ls=LS3[s], lw=0.9, label=f'(c) SAIN→IN s{s}') for s in (0, 1, 2)] + \
          [Line2D([], [], color=COL['d'], lw=1.0, label='(d) patch 4, batch 2'), Line2D([], [], color=COL['e'], lw=1.1, label='(e) no identity (constant)')] + \
          [Line2D([], [], color=COL['e2'], ls=LS3[i], lw=0.9, label=lab) for i, (_, _, lab) in enumerate(E2)] + \
          [Line2D([], [], color=COL['e4'], ls='--', lw=1.1, label='(e″) official ckpt warm start, identity off')]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(os.path.join(O, 'abl_overview.svg')); plt.close(fig); print('abl_overview.svg')

# ---------- fig 3: seed_pair3_curves_en.svg ----------
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
for ax, (k, name) in zip(axs, LOSS[:2]):
    for s in (0, 1, 2):
        plot(ax, L[f'base{s}'], k, color='tab:blue', ls=LS3[s], lw=1.2, label=f'baseline s{s}')
        plot(ax, L[f'c{s}'], k, color='tab:red', ls=LS3[s], lw=1.2, label=f'(c) SAIN→IN s{s}')
    ax.set_title(f'{name} (100-step running mean)'); ax.set_xlabel('training step'); ax.grid(alpha=0.3, lw=0.4); ax.set_xlim(0, N); ax.legend(ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(O, 'seed_pair3_curves_en.svg')); plt.close(fig); print('seed_pair3_curves_en.svg')

# ---------- fig 4: abl_<tag>_train_curves_en.svg ----------
H2 = load('lab-heron-02')
for tag, slug, lab in (('b', B, '(b) no LoE'), ('a', A, '(a) zigzag→raster scan')):
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
    for ax, (k, name) in zip(axs, LOSS):
        for s in (0, 1, 2): plot(ax, L[f'base{s}'], k, color='tab:blue', ls=LS3[s], lw=1.0, label=f'baseline s{s}')
        plot(ax, H2, k, 1000, color='tab:purple', lw=1.0, label='seed-0 reference run lab-heron-02 (identity on until step 1000)')
        for s in (0, 1, 2): plot(ax, L[f'c{s}'], k, color='0.55', ls=LS3[s], lw=0.8, label=f'(c) SAIN→IN s{s}')
        plot(ax, L[tag], k, color='tab:orange', lw=1.6, label=lab)
        ax.set_title(f'{name} (100-step running mean)'); ax.set_xlabel('training step'); ax.grid(alpha=0.3, lw=0.4); ax.set_xlim(0, N)
        if k == 'loss_style': ax.set_yscale('log')
    axs[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(O, f'abl_{tag}_train_curves_en.svg')); plt.close(fig); print(f'abl_{tag}_train_curves_en.svg')

# ---------- fig 2: abl_eval_bars.svg ----------
J = lambda p: json.load(open(os.path.join(O, p))) if os.path.isfile(os.path.join(O, p)) else None
SNAKE = {'lpipsAlex': 'lpips_alex', 'contentUp': 'content_upstream', 'styleUp': 'style_upstream', 'style14': 'style_relu1_4', 'cfsd': 'cfsd', 'ssim': 'ssim'}
def metric(d, res, key):
    if not d: return None
    if res in d.get('stages', {}): return d['stages'][res]['ours'][key]
    s = d['stages'][f'r{res}']['metrics']
    return s['set_level']['fid'] if key == 'fid' else s['set_level']['art_fid'] if key == 'artFid' else s['aggregate'][SNAKE[key]]
EVB = {0: J('st-r2-eval-03_summary.json'), 1: J('st-r2-base-s1-ev-01_summary.json'), 2: J('raw/lab-otter-03/artifacts/summary.json')}
EVC = {0: J('st-r2-abl-c-ev-01_summary.json'), 1: J('st-r2-abl-c-s1-ev-01_summary.json'), 2: J('raw/lab-otter-04/artifacts/summary.json')}
EV = {'a': J('raw/lab-maple-04/artifacts/summary.json'), 'b': J('raw/lab-maple-03/artifacts/summary.json'), 'd': J('st-r2-abl-d-ev-01_summary.json'), 'e': J('st-r2-abl-e-ev-01_summary.json')}
MET = [('lpipsAlex', 'LPIPS'), ('fid', 'FID'), ('artFid', 'ArtFID'), ('cfsd', 'CFSD'), ('contentUp', 'content loss'), ('styleUp', 'style loss'), ('style14', 'style14'), ('ssim', 'SSIM')]
VAR = [('a', '(a) zigzag→raster scan', 'white', None), ('b', '(b) no LoE', '0.8', None), ('c', '(c) SAIN→IN (3 seeds, paired by seed: mean, whisker = min–max)', '0.55', None),
       ('d', '(d) patch 4, batch 2', '0.3', '//'), ('e', '(e) no identity (collapsed)', 'black', None), ('e2', "(e′) identity off @500/@1000 (3 runs, paired by seed: mean, whisker = min–max; last 100 steps of each run vs the same-seed baseline at the same window)", 'white', '..'),
       ('e4', '(e″) official ckpt warm start, identity off (different starting point, not tested against the range)', 'white', 'xx')]
NOTEST = {'e4'}
WARN = 'tab:red'
# Same definition as abl_train_compare.py / abl_eval_compare.py / seed_pair3.py: paired, same-seed deltas.
#   delta = value - same-seed baseline (s0 for single-seed variants; per seed for (c); per run for (e')), shown in % of that baseline;
#   band  = baseline three-seed [min, max] drawn relative to baseline s0; flag (red edge) = |delta| > (max - min) for every run of the variant
#   (with the same-seed baseline inside [min, max] this implies the value lies outside [min, max]).
def rel(x, ref): return (x - ref) / ref * 100
def panel(ax, groups, title, ylim, varlist):
    """groups: list of (name, baseVals[3], {var: [(value, sameSeedBaseline), ...] or None})."""
    ng, nv = len(groups), len(varlist); wbar = 0.8 / nv; cl = (ylim[0] * 0.84, ylim[1] * 0.84); clip = lambda q: max(min(q, cl[1]), cl[0])
    for gi, (name, bv, vals) in enumerate(groups):
        s0, lo, hi = bv[0], min(bv), max(bv); rg = hi - lo
        ax.add_patch(plt.Rectangle((gi - 0.45, rel(lo, s0)), 0.9, rel(hi, s0) - rel(lo, s0), color='0.85', zorder=0))
        for vi, (v, lab, face, hatch) in enumerate(varlist):
            pairs = vals.get(v)
            if not pairs: continue
            ds = [rel(x, ref) for x, ref in pairs]; y = st.mean(ds); beyond = v not in NOTEST and all(abs(x - ref) > rg for x, ref in pairs)
            x = gi - 0.4 + wbar * (vi + 0.5); yc = clip(y)
            ax.bar(x, yc, wbar * 0.92, color=face, edgecolor=WARN if beyond else 'black', hatch=hatch, lw=1.1 if beyond else 0.5, zorder=2)
            if len(ds) > 1: ax.plot([x, x], [clip(min(ds)), clip(max(ds))], color='black', lw=0.7, zorder=3)
            if y != yc:  # clipped bar: print the true value inside the bar, contrasting colour, plus a clip mark
                dark = face in ('black', '0.3')
                ax.text(x, yc * 0.5, f'{y:+.0f}%', ha='center', va='center', rotation=90, fontsize=5.5, color='white' if dark else 'black', zorder=4)
                ax.plot([x - wbar * 0.46, x + wbar * 0.46], [yc, yc], color='white' if dark else 'black', lw=0.8, zorder=4)
    ax.axhline(0, color='black', lw=0.6); ax.set_xticks(range(ng)); ax.set_xticklabels([g[0] for g in groups]); ax.set_xlim(-0.5, ng - 0.5); ax.set_ylim(*ylim)
    ax.set_ylabel('Δ vs same-seed baseline (%)'); ax.set_title(title, loc='left'); ax.grid(axis='y', alpha=0.3, lw=0.4)
fig, axs = plt.subplots(3, 1, figsize=(7.4, 8.2))
# training-loss end window
groups = []
for k, name in LOSS:
    bv = [win(L[f'base{s}'], 1800, 2000, k) for s in (0, 1, 2)]; vals = {}
    vals['a'] = [(win(L['a'], 1800, 2000, k), bv[0])]; vals['b'] = [(win(L['b'], 1800, 2000, k), bv[0])]
    vals['c'] = [(win(L[f'c{s}'], 1800, 2000, k), bv[s]) for s in (0, 1, 2)]
    vals['d'] = [(win(L['d'], 1800, 2000, k), bv[0])] if L['d'] else None
    vals['e'] = [(win(L['e'], 1800, 2000, k), bv[0])] if (L['e'] and not k.startswith('id_')) else None
    if not k.startswith('id_'):
        e2 = []
        for slug, off, _ in E2:
            rows = L[slug]
            if not rows: continue
            n = len(rows); sd = 1 if 'heron-01' in slug else 0; e2.append((win(rows, n - 100, n, k), win(L[f'base{sd}'], n - 100, n, k)))
        vals['e2'] = e2 or None
        vals['e4'] = [(win(L['e4'], 1800, 2000, k), bv[0])] if L['e4'] else None
    groups.append((name, bv, vals))
panel(axs[0], groups, 'Training loss, end window 1800–1999 (identity-off runs have no identity terms)', (-75, 60), VAR)
for ax, res, ttl in ((axs[1], '512', 'Evaluation at 512² (registered protocol), 800 pairs'), (axs[2], '256', 'Evaluation at 256² (post-hoc protocol variant), 800 pairs')):
    groups = []
    for key, name in MET:
        bv = [metric(EVB[s], res, key) for s in (0, 1, 2)]
        vals = {v: [(metric(EV[v], res, key), bv[0])] for v in ('a', 'b', 'd', 'e')}
        vals['c'] = [(metric(EVC[s], res, key), bv[s]) for s in (0, 1, 2)]
        groups.append((name, bv, vals))
    panel(ax, groups, ttl, (-40, 40), VAR[:5])
handles = [Patch(facecolor=face, edgecolor='black', hatch=hatch, label=lab) for _, lab, face, hatch in VAR] + \
          [Patch(facecolor='0.85', edgecolor='none', label='baseline three-seed range [min, max], drawn relative to baseline s0 (a noise floor, not a confidence interval)'),
           Patch(facecolor='white', edgecolor=WARN, lw=1.2, label='beyond the range: |Δ vs same-seed baseline| > (max − min), hence outside [min, max]; for (c)/(e′) every run')]
fig.legend(handles=handles, loc='lower center', ncol=1, frameon=False, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.155, 1, 1)); fig.savefig(os.path.join(O, 'abl_eval_bars.svg')); plt.close(fig); print('abl_eval_bars.svg')
