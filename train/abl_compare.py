#!/usr/bin/env python3
"""abl_compare.py — 消融 vs 基线按 step 对齐比较训练损失（content×7 / style×7；identity 项在消融里为 0 不比），
输出 results/r2/<name>_compare.json、<name>_table.md、<name>_curves.svg。
用法: python3 abl_compare.py --base st-r2-train-01 --abl st-r2-abl-e-01 --name abl_e [--win 100]"""
import argparse, json, os
ap = argparse.ArgumentParser()
ap.add_argument('--base', default='st-r2-train-01')
ap.add_argument('--abl', default='st-r2-abl-e-01')
ap.add_argument('--name', default='abl_e')
ap.add_argument('--win', type=int, default=100)
ap.add_argument('--out', default='/data/samam/results/r2')
a = ap.parse_args()
def load(slug):
    d = json.load(open(os.path.join(a.out, 'raw', slug, 'results', 'losses.json')))
    rows = sorted(d['rows'], key=lambda r: r[0])
    run = {}
    rp = os.path.join(a.out, 'raw', slug, 'results', 'run.json')
    if os.path.isfile(rp):
        run = json.load(open(rp))
    return rows, run
bRows, bRun = load(a.base)
xRows, xRun = load(a.abl)
n = min(len(bRows), len(xRows))
def winMeans(rows, n, w):
    out = []
    for s in range(0, n, w):
        seg = rows[s:min(s + w, n)]
        out.append([s, s + len(seg) - 1] + [round(sum(r[i] for r in seg) / len(seg), 4) for i in range(1, 5)])
    return out
bW, xW = winMeans(bRows, n, a.win), winMeans(xRows, n, a.win)
tail = min(n, a.win)
def mean(rows, i, lo, hi):
    seg = rows[lo:hi]
    return sum(r[i] for r in seg) / len(seg)
def cmpAt(lo, hi):
    return {'steps': [lo, hi - 1], 'base': {'content': round(mean(bRows, 1, lo, hi), 3), 'style': round(mean(bRows, 2, lo, hi), 3)}, 'abl': {'content': round(mean(xRows, 1, lo, hi), 3), 'style': round(mean(xRows, 2, lo, hi), 3)}}
marks = [m for m in (500, 1000, 1500, 2000, 3000, 4000, 5000, 6000) if m + 50 <= n]
summary = {'base': a.base, 'abl': a.abl, 'commonSteps': n, 'stepsBase': len(bRows), 'stepsAbl': len(xRows), 'win': a.win,
           'run': {'base': {k: bRun.get(k) for k in ('secPerStep', 'peakMemGB', 'stepsDone', 'trainSec', 'stopReason')}, 'abl': {k: xRun.get(k) for k in ('secPerStep', 'peakMemGB', 'stepsDone', 'trainSec', 'stopReason')}},
           'identityAbl': (xRun.get('config') or {}).get('identity'), 'variantAbl': (xRun.get('config') or {}).get('variant'),
           'atMarks': {str(m): cmpAt(m - 50, m + 50) for m in marks}, 'lastCommon': cmpAt(n - tail, n),
           'windows': {'columns': ['from', 'to', 'content', 'style', 'id1', 'id2'], 'base': bW, 'abl': xW}}
# 相同步数末段相对差
lc = summary['lastCommon']
summary['relDiffLastCommon'] = {k: round((lc['abl'][k] - lc['base'][k]) / lc['base'][k] * 100, 1) for k in ('content', 'style')}
json.dump(summary, open(os.path.join(a.out, f'{a.name}_compare.json'), 'w'), indent=1, ensure_ascii=False)
lines = [f'| 步（±50） | 基线 content×7 | 消融 content×7 | 基线 style×7 | 消融 style×7 |', '| ---: | ---: | ---: | ---: | ---: |']
for m in marks:
    c = summary['atMarks'][str(m)]
    lines.append(f"| {m} | {c['base']['content']:.2f} | {c['abl']['content']:.2f} | {c['base']['style']:.2f} | {c['abl']['style']:.2f} |")
lines.append(f"| 末 {tail}（{n - tail}–{n - 1}） | {lc['base']['content']:.2f} | {lc['abl']['content']:.2f} | {lc['base']['style']:.2f} | {lc['abl']['style']:.2f} |")
lines.append(f"\n相同步数（{n} 步）末 {tail} 步：content {summary['relDiffLastCommon']['content']:+.1f}%，style {summary['relDiffLastCommon']['style']:+.1f}%（消融相对基线）；基线 {summary['run']['base']['secPerStep']} s/step vs 消融 {summary['run']['abl']['secPerStep']} s/step。")
open(os.path.join(a.out, f'{a.name}_table.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, i, lab in ((axs[0], 2, 'content loss ×7'), (axs[1], 3, 'style loss ×7')):
        for W, name, col in ((bW, a.base + ' (base)', 'tab:blue'), (xW, a.abl + ' (no identity loss)', 'tab:red')):
            ax.plot([(w[0] + w[1]) / 2 for w in W], [w[i] for w in W], label=name, color=col, lw=1.6)
        ax.set_xlabel('step'); ax.set_title(f'{lab}, {a.win}-step means'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    axs[1].set_yscale('log')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f'{a.name}_curves.svg'))
    print('saved', f'{a.name}_curves.svg')
except Exception as e:
    print('no figure:', repr(e)[:200])
