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
ap.add_argument('--label', default=None, help='图例里消融的说明，默认按 run.json 的 variant/identity/patch 推断')
ap.add_argument('--abl-batch', type=int, default=None, help='消融 batch 与基线不同时给出（如 (d) 的 2），另按样本数对齐比较（窗口 = 800 张）')
ap.add_argument('--base-batch', type=int, default=8)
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
xc = xRun.get('config') or {}
if a.label is None:
    bits = []
    if xc.get('variant', 'base') != 'base': bits.append({'plainin': 'SAIN->IN', 'raster': 'zigzag->raster', 'noloe': 'no LoE'}.get(xc['variant'], xc['variant']))
    if xc.get('patch_size', 8) != 8: bits.append(f"patch {xc['patch_size']}")
    if xc.get('identity', 1) == 0: bits.append('no identity loss')
    if xc.get('batch_size', 8) != 8: bits.append(f"batch {xc['batch_size']}")
    a.label = ', '.join(bits) or 'ablation'
if a.abl_batch is None and xc.get('batch_size') and xc['batch_size'] != a.base_batch:
    a.abl_batch = xc['batch_size']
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
summary['label'] = a.label
sampleLines = []
if a.abl_batch and a.abl_batch != a.base_batch:
    def meanSamples(rows, batch, lo, hi):
        seg = [r for r in rows if lo <= r[0] * batch < hi]
        return (round(sum(r[1] for r in seg) / len(seg), 3), round(sum(r[2] for r in seg) / len(seg), 3), len(seg)) if seg else (None, None, 0)
    maxS = min(len(bRows) * a.base_batch, len(xRows) * a.abl_batch)
    W = 800
    bySamples = []
    for S in list(range(1000, int(maxS) + 1, 1000)):
        lo, hi = max(0, S - W // 2), S + W // 2
        if hi > maxS: break
        bc, bs, bn = meanSamples(bRows, a.base_batch, lo, hi)
        xcn, xs, xn = meanSamples(xRows, a.abl_batch, lo, hi)
        bySamples.append({'samples': S, 'baseSteps': [lo // a.base_batch, hi // a.base_batch - 1], 'ablSteps': [lo // a.abl_batch, hi // a.abl_batch - 1], 'base': {'content': bc, 'style': bs, 'n': bn}, 'abl': {'content': xcn, 'style': xs, 'n': xn}})
    lo, hi = max(0, maxS - W), maxS
    bc, bs, bn = meanSamples(bRows, a.base_batch, lo, hi)
    xcn, xs, xn = meanSamples(xRows, a.abl_batch, lo, hi)
    summary['bySamples'] = {'window': W, 'maxSamples': maxS, 'ablBatch': a.abl_batch, 'baseBatch': a.base_batch, 'marks': bySamples, 'lastCommon': {'samples': [lo, hi], 'base': {'content': bc, 'style': bs, 'n': bn}, 'abl': {'content': xcn, 'style': xs, 'n': xn}}}
    sampleLines = [f'\n按样本数对齐（窗口 {W} 张；基线 batch {a.base_batch}，消融 batch {a.abl_batch}）：', '| 已看样本 | 基线步 | 消融步 | 基线 content×7 | 消融 content×7 | 基线 style×7 | 消融 style×7 |', '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for m in bySamples:
        sampleLines.append(f"| {m['samples']} | {m['baseSteps'][0]}–{m['baseSteps'][1]} | {m['ablSteps'][0]}–{m['ablSteps'][1]} | {m['base']['content']:.2f} | {m['abl']['content']:.2f} | {m['base']['style']:.2f} | {m['abl']['style']:.2f} |")
    lc2 = summary['bySamples']['lastCommon']
    if lc2['base']['content'] is not None and lc2['abl']['content'] is not None:
        sampleLines.append(f"| 末 {W} 张（{lo}–{hi}） | | | {lc2['base']['content']:.2f} | {lc2['abl']['content']:.2f} | {lc2['base']['style']:.2f} | {lc2['abl']['style']:.2f} |")
        summary['relDiffLastCommonSamples'] = {k: round((lc2['abl'][k] - lc2['base'][k]) / lc2['base'][k] * 100, 1) for k in ('content', 'style')}
        sampleLines.append(f"\n相同样本数（{maxS} 张）末 {W} 张：content {summary['relDiffLastCommonSamples']['content']:+.1f}%，style {summary['relDiffLastCommonSamples']['style']:+.1f}%（消融相对基线）。")
json.dump(summary, open(os.path.join(a.out, f'{a.name}_compare.json'), 'w'), indent=1, ensure_ascii=False)
lines = [f'| 步（±50） | 基线 content×7 | 消融 content×7 | 基线 style×7 | 消融 style×7 |', '| ---: | ---: | ---: | ---: | ---: |']
for m in marks:
    c = summary['atMarks'][str(m)]
    lines.append(f"| {m} | {c['base']['content']:.2f} | {c['abl']['content']:.2f} | {c['base']['style']:.2f} | {c['abl']['style']:.2f} |")
lines.append(f"| 末 {tail}（{n - tail}–{n - 1}） | {lc['base']['content']:.2f} | {lc['abl']['content']:.2f} | {lc['base']['style']:.2f} | {lc['abl']['style']:.2f} |")
lines.append(f"\n相同步数（{n} 步）末 {tail} 步：content {summary['relDiffLastCommon']['content']:+.1f}%，style {summary['relDiffLastCommon']['style']:+.1f}%（消融相对基线）；基线 {summary['run']['base']['secPerStep']} s/step vs 消融 {summary['run']['abl']['secPerStep']} s/step；消融 = {a.label}。")
lines += sampleLines
open(os.path.join(a.out, f'{a.name}_table.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, i, lab in ((axs[0], 2, 'content loss ×7'), (axs[1], 3, 'style loss ×7')):
        for W, name, col in ((bW, a.base + ' (base)', 'tab:blue'), (xW, a.abl + f' ({a.label})', 'tab:red')):
            ax.plot([(w[0] + w[1]) / 2 for w in W], [w[i] for w in W], label=name, color=col, lw=1.6)
        ax.set_xlabel('step'); ax.set_title(f'{lab}, {a.win}-step means'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    axs[1].set_yscale('log')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f'{a.name}_curves.svg'))
    print('saved', f'{a.name}_curves.svg')
except Exception as e:
    print('no figure:', repr(e)[:200])
