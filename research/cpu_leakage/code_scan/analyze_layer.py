"""Tables for the layer / warm-start study (PROTOCOL_scan_layer.md). Per case x variant: mean |dRGB| vs the original output in the
left / right 64-px bands, the top / bottom 64-px bands, a 64-px column band centred on column W//2 (branch 4's start under roll4),
and the interior (>= 64 px from the left / right edges, excluding the mid band). Q3: per module x branch statistics from stats_id.json."""
import json, pathlib, csv, statistics as st
import numpy as np
from PIL import Image
root = pathlib.Path('/data/cpu2'); out = root / 'out' / 'layer'; data = root / 'repo_add' / 'research' / 'cpu_leakage' / 'data_layer'; data.mkdir(parents=True, exist_ok=True)
CASES = ['cows_f0_s00', 'rhino_f0_s00', 'horsejump-high_f0_s00', 'soccerball_f0_s00', 'lady-running_f0_s00', 'rhino_f0_s05', 'soccerball_f0_s05', 'horsejump-high_f0_s06', 'lady-running_f0_s06']
VARS = ['roll4', 'W4', 'W4cyc', 'W123', 'Wall', 'E', 'G', 'E1', 'E2', 'G1M1', 'G1M2', 'G2M1', 'G2M2', 'W1', 'W2', 'W3']
rows = []
for c in CASES:
    d = out / c
    if not (d / 'id_raw.npy').exists(): continue
    base = np.load(d / 'id_raw.npy'); H, W = base.shape[1:]; m = W // 2
    for v in VARS:
        p = d / (v + '_raw.npy')
        if not p.exists(): continue
        diff = np.abs(np.load(p) - base).mean(0)
        inter = np.concatenate([diff[:, 64:m - 32], diff[:, m + 32:W - 64]], axis=1)
        rows.append({'case': c, 'variant': v, 'left': diff[:, :64].mean(), 'right': diff[:, -64:].mean(), 'top': diff[:64].mean(), 'bottom': diff[-64:].mean(), 'mid': diff[:, m - 32:m + 32].mean(), 'interior': inter.mean()})
with open(data / 'metrics_layer.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in rows: w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})
def table(variants, cases, title):
    lines = [f'### {title}', '| case | ' + ' | '.join(variants) + ' |', '|---|' + '---|' * len(variants)]
    for c in cases:
        cells = []
        for v in variants:
            r = next((r for r in rows if r['case'] == c and r['variant'] == v), None)
            cells.append(f"{r['left']:.3f} / {r['right']:.3f} / {r['mid']:.3f} / {r['interior']:.3f}" if r else '—')
        lines.append(f'| {c} | ' + ' | '.join(cells) + ' |')
    med = []
    for v in variants:
        rs = [r for r in rows if r['variant'] == v and r['case'] in cases]
        med.append(f"{st.median([r['left'] for r in rs]):.3f} / {st.median([r['right'] for r in rs]):.3f} / {st.median([r['mid'] for r in rs]):.3f} / {st.median([r['interior'] for r in rs]):.3f}" if rs else '—')
    lines.append('| **median** | ' + ' | '.join(med) + ' |')
    return '\n'.join(lines)
cases = sorted({r['case'] for r in rows}, key=CASES.index)
md = ['Cells: mean |ΔRGB| vs the original output, left / right / mid-column / interior (64-px bands; mid = 64-px band centred on column W//2).', table(['roll4', 'W4', 'W4cyc', 'W123', 'Wall'], cases, 'Start moved (roll4) and warm starts'), table(['E', 'G', 'E1', 'E2', 'G1M1', 'G1M2', 'G2M1', 'G2M2'], cases, 'rev4 per scope / per module')]
if any(r['variant'] in ('W1', 'W2', 'W3') for r in rows):
    lines = ['### Warm start per branch: change in each branch\'s own start segment (top row / bottom row / right column / left column), 64-px bands', '| case | W1 top | W2 bottom | W3 right | W4 left | W123 left | interior (W4) |', '|---|---|---|---|---|---|---|']
    for c in cases:
        g = lambda v, k: next((f"{r[k]:.3f}" for r in rows if r['case'] == c and r['variant'] == v), '—')
        lines.append(f"| {c} | {g('W1', 'top')} | {g('W2', 'bottom')} | {g('W3', 'right')} | {g('W4', 'left')} | {g('W123', 'left')} | {g('W4', 'interior')} |")
    md.append('\n'.join(lines))
# Q3
q3 = {}
for d in sorted(out.iterdir()):
    p = d / 'stats_id.json'
    if p.exists(): q3[d.name] = json.load(open(p))
if q3:
    names = list(next(iter(q3.values())).keys()); lines = ['### Q3 — unmodified forward, per module: branch (ratio first-segment/rest · memory tokens · mean|y|), median over cases; cases = ' + ', '.join(q3)]
    lines += ['| module | b1 (o1, top-left) | b2 (o2, bottom-right) | b3 (o3, top-right) | b4 (o4, bottom-left) | b4 anomalous (|log r4| − max |log r1..3| ≥ 0.4) |', '|---|---|---|---|---|---|']
    for n in names:
        cells = []; anom = 0
        for k in range(4):
            rs = [q3[c][n]['branches'][k] for c in q3]
            cells.append(f"{st.median([b['ratio'] for b in rs]):.2f} · {st.median([b['memory'] for b in rs]):.1f} · {st.median([b['meanAbs'] for b in rs]):.3f}")
        for c in q3:
            lr = [abs(np.log(b['ratio'])) for b in q3[c][n]['branches']]
            anom += lr[3] - max(lr[:3]) >= 0.4
        lines.append(f'| {n} | ' + ' | '.join(cells) + f' | {anom}/{len(q3)} cases |')
    md.append('\n'.join(lines))
    def rnd(o):
        if isinstance(o, float): return round(o, 5)
        if isinstance(o, list): return [rnd(x) for x in o]
        if isinstance(o, dict): return {k: rnd(v) for k, v in o.items()}
        return o
    json.dump(rnd(q3), open(data / 'stats_id_all.json', 'w'), separators=(',', ':'))  # compact: profiles rounded to 5 decimals, keeps the file under 1 MiB
open(data / 'tables_layer.md', 'w').write('\n\n'.join(md) + '\n'); print('\n\n'.join(md))
# --- post-hoc (added 2026-10-03 after the readings): structural similarity between each output band and the content band, as a
# non-visual proxy for "is the content still visible there"; a painted face lowers it. Gray SSIM, Gaussian window sigma 1.5, bands 64 px.
import cv2
def ssimMap(x, y):
    c1, c2 = 0.01 ** 2, 0.03 ** 2; g = lambda z: cv2.GaussianBlur(z, (0, 0), 1.5)
    mx, my = g(x), g(y); vx = g(x * x) - mx * mx; vy = g(y * y) - my * my; cxy = g(x * y) - mx * my
    return ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
ssimRows = []
for c in cases:
    d = out / c; content = np.asarray(Image.open(d / 'input.png').convert('L'), dtype=np.float32) / 255.0
    for v in ['id'] + VARS:
        p = d / (v + '_raw.npy')
        if not p.exists(): continue
        gray = np.load(p).mean(0).astype(np.float32); s = ssimMap(gray, content); W = s.shape[1]; m = W // 2
        ssimRows.append({'case': c, 'variant': v, 'ssimLeft': float(s[:, :64].mean()), 'ssimRight': float(s[:, -64:].mean()), 'ssimMid': float(s[:, m - 32:m + 32].mean()), 'ssimInterior': float(np.concatenate([s[:, 64:m - 32], s[:, m + 32:W - 64]], axis=1).mean())})
with open(data / 'ssim_layer.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(ssimRows[0])); w.writeheader()
    for r in ssimRows: w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})
sv = ['id', 'roll4', 'W4', 'W4cyc', 'W123', 'Wall', 'E', 'G']
lines = ['### Post-hoc proxy: gray SSIM of the left 64-px band against the content (interior SSIM of the original in the last column)', '| case | ' + ' | '.join(sv) + ' | id interior |', '|---|' + '---|' * (len(sv) + 1)]
for c in cases:
    cells = [next((f"{r['ssimLeft']:.3f}" for r in ssimRows if r['case'] == c and r['variant'] == v), '—') for v in sv]
    cells.append(next((f"{r['ssimInterior']:.3f}" for r in ssimRows if r['case'] == c and r['variant'] == 'id'), '—'))
    lines.append(f'| {c} | ' + ' | '.join(cells) + ' |')
lines.append('| **median** | ' + ' | '.join(f"{st.median([r['ssimLeft'] for r in ssimRows if r['variant'] == v]):.3f}" for v in sv) + f" | {st.median([r['ssimInterior'] for r in ssimRows if r['variant'] == 'id']):.3f} |")
lines += ['', '### Same proxy, mid 64-px band (column W//2): original vs roll4', '| case | id mid | roll4 mid |', '|---|---|---|']
for c in cases:
    lines.append(f"| {c} | " + ' | '.join(next((f"{r['ssimMid']:.3f}" for r in ssimRows if r['case'] == c and r['variant'] == v), '—') for v in ['id', 'roll4']) + ' |')
with open(data / 'tables_layer.md', 'a') as f: f.write('\n\n' + '\n'.join(lines) + '\n')
print('ssim rows', len(ssimRows))
