#!/usr/bin/env python3
"""abl_cd_table.py — 把 post_eval.py 产出的 <slug>_summary.json 汇成一张消融对照表（512 与 256 两档），相对差以"基线 step 2000"（st-r2-eval-03）为参照；
缺哪份就跳过哪行。输出 results/r2/abl_cd_table.md + abl_cd_summary.json。
用法: python3 abl_cd_table.py [--out /data/samam/results/r2]"""
import argparse, json, os
ap = argparse.ArgumentParser()
ap.add_argument('--out', default='/data/samam/results/r2')
a = ap.parse_args()
ROWS = [('官方 x8（200k×8）', 'st-r2-eval-02', 'ref'), ('基线 step 6675（53.4k 张）', 'st-r2-eval-02', 'ours'), ('基线 step 2000（16k 张）', 'st-r2-eval-03', 'ours'),
        ('(c) SAIN→IN，2000 步 batch 8', 'st-r2-abl-c-ev-01', 'ours'), ('(d) patch 4，batch 2', 'st-r2-abl-d-ev-01', 'ours'), ('(e) 去 identity loss，4048 步', 'st-r2-abl-e-ev-01', 'ours')]
SAMPLES = {'st-r2-eval-02': ('53.4k', 8), 'st-r2-eval-03': ('16k', 8), 'st-r2-abl-c-ev-01': ('16k', 8), 'st-r2-abl-d-ev-01': ('5.4k', 2), 'st-r2-abl-e-ev-01': ('32.4k', 8)}
COLS = [('lpipsAlex', 'LPIPS↓'), ('fid', 'FID↓'), ('artFid', 'ArtFID↓'), ('cfsd', 'CFSD↓'), ('contentUp', '内容损失(上游)↓'), ('styleUp', '风格损失(上游 5 层)↓'), ('style14', 'style14(低层)↓'), ('ssim', 'SSIM↑')]
def load(slug):
    p = os.path.join(a.out, f'{slug}_summary.json')
    return json.load(open(p)) if os.path.isfile(p) else None
S = {slug: load(slug) for _, slug, _ in ROWS}
out = {'rows': [], 'note': '相对差 = (行 − 基线 step 2000)/基线 step 2000；基线 step 2000 缺时不给相对差'}
lines = []
for res in ('512', '256'):
    ref2k = None
    if S.get('st-r2-eval-03') and 'stages' in S['st-r2-eval-03']:
        ref2k = S['st-r2-eval-03']['stages'].get(res, {}).get('ours')
    lines += [f'\n**{res}²（800 对）**\n', '| 配置 | ' + ' | '.join(c[1] for c in COLS) + ' | 步 | 样本 | batch | 推理 s/对 |', '| --- | ' + ' | '.join('---:' for _ in COLS) + ' | ---: | ---: | ---: | ---: |']
    for label, slug, which in ROWS:
        d = S.get(slug)
        if not d or 'stages' not in d or res not in d['stages']:
            continue
        st = d['stages'][res]
        m = st.get(which)
        if not m:
            continue
        cells = []
        for k, _ in COLS:
            v = m.get(k)
            if v is None:
                cells.append('—'); continue
            cell = f'{v:.4f}' if k in ('lpipsAlex', 'cfsd') else f'{v:.3f}' if k in ('contentUp', 'styleUp', 'style14', 'ssim') else f'{v:.2f}'
            if ref2k and which == 'ours' and slug != 'st-r2-eval-03' and ref2k.get(k):
                cell += f" ({(v - ref2k[k]) / ref2k[k] * 100:+.0f}%)"
            cells.append(cell)
        step = d.get('globalStep') if which == 'ours' else '200k'
        smp, bs = (SAMPLES.get(slug, ('?', '?')) if which == 'ours' else ('1.6M', 8))
        sec = st.get('secPerPair') if which == 'ours' else m.get('sec')
        lines.append(f'| {label} | ' + ' | '.join(cells) + f" | {step} | {smp} | {bs} | {sec if sec is None else f'{sec:.3f}'} |")
        out['rows'].append({'res': res, 'label': label, 'slug': slug, 'which': which, 'globalStep': step, 'metrics': {k: m.get(k) for k, _ in COLS}})
txt = '\n'.join(lines).strip() + '\n'
open(os.path.join(a.out, 'abl_cd_table.md'), 'w').write(txt)
json.dump(out, open(os.path.join(a.out, 'abl_cd_summary.json'), 'w'), indent=1, ensure_ascii=False)
print(txt)
