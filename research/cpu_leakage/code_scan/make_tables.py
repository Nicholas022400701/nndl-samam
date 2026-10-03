"""Markdown tables for RESULTS_scan_boundary.md from metrics_<which>.csv (written by analyze.py). No hand-typed numbers."""
import csv, pathlib, statistics as st
root = pathlib.Path('/data/cpu2/out')
faces = ['cows_f0_s00', 'rhino_f0_s00', 'horsejump-high_f0_s00', 'soccerball_f0_s00', 'lady-running_f0_s00', 'rhino_f0_s05', 'soccerball_f0_s05', 'horsejump-high_f0_s06', 'lady-running_f0_s06']
def load(which):
    p = root / f'metrics_{which}.csv'
    return {r['case']: {k: (float(v) if v not in ('', None) and k != 'case' else v) for k, v in r.items()} for r in csv.DictReader(open(p))} if p.exists() else {}
def f(x, nd=2): return '—' if x in (None, '') else f'{x:.{nd}f}'
def name(c): s, sid = c.split('_f0_'); return f'{s} × {sid}'
sam, ada = load('samam'), load('adain')
lines = []
lines.append('### Face cases, SaMam (bands 64 px, mean |ΔRGB| on [0,1] arrays)')
lines.append('| case | d_L left band | d_R left band | **d_L/d_R** | rho_h | rho_h right (post-hoc) | rho_v | d_T/d_B top band | D_h band/int | D_v band/int |')
lines.append('|---|---|---|---|---|---|---|---|---|---|')
hits = 0
for c in faces:
    r = sam.get(c, {}); x = r.get('dL_over_dR_leftband'); hits += int(x is not None and x > 2)
    lines.append(f"| {name(c)} | {f(r.get('padL_left'),4)} | {f(r.get('padR_left'),4)} | **{f(x,1)}** | {f(r.get('rho_h'))} | {f(r.get('rho_h_right'))} | {f(r.get('rho_v'))} | {f(r.get('dT_over_dB_topband'),1)} | {f(r.get('Dh_band_over_interior'))} | {f(r.get('Dv_band_over_interior'))} |")
lines.append(f'\nP2 count: d_L/d_R > 2 in **{hits} of {len(faces)}** face cases.\n')
if ada:
    lines.append('### Face cases, AdaIN (same inputs, same bands)')
    lines.append('| case | d_L left band | d_R left band | d_L/d_R | rho_h | D_h band/int | D_v band/int |')
    lines.append('|---|---|---|---|---|---|---|')
    for c in faces:
        r = ada.get(c, {})
        lines.append(f"| {name(c)} | {f(r.get('padL_left'),4)} | {f(r.get('padR_left'),4)} | {f(r.get('dL_over_dR_leftband'),1)} | {f(r.get('rho_h'))} | {f(r.get('Dh_band_over_interior'))} | {f(r.get('Dv_band_over_interior'))} |")
    lines.append('')
def summary(d, label):
    dh = [r['Dh_band_over_interior'] for r in d.values() if r.get('Dh_band_over_interior') not in (None, '')]
    rh = [r['rho_h'] for r in d.values() if r.get('rho_h') not in (None, '')]
    return f"| {label} | {len(dh)} | {f(st.median(dh))} | {f(min(dh))} – {f(max(dh))} | {sum(1 for x in dh if x > 1.5)} | {f(st.median(rh))} | {sum(1 for x in rh if x > 1.5)} |"
lines.append('### All 29 cases: flip disagreement and style-flip ratio')
lines.append('| model | n | median D_h band/int | range | cases D_h > 1.5 | median rho_h | cases rho_h > 1.5 |')
lines.append('|---|---|---|---|---|---|---|')
lines.append(summary(sam, 'SaMam'))
if ada: lines.append(summary(ada, 'AdaIN'))
lines.append('\n### All 29 cases, per case (D_h band/int, rho_h)')
lines.append('| case | SaMam D_h | AdaIN D_h | SaMam rho_h | AdaIN rho_h |')
lines.append('|---|---|---|---|---|')
for c in sorted(sam):
    a = ada.get(c, {})
    lines.append(f"| {name(c)} | {f(sam[c].get('Dh_band_over_interior'))} | {f(a.get('Dh_band_over_interior'))} | {f(sam[c].get('rho_h'))} | {f(a.get('rho_h'))} |")
open(root / 'tables.md', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines[:14]))
