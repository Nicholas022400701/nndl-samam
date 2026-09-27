"""st-r1-eval-01 拿回后聚合：results/r1/raw/st-r1-eval-01/results/metrics_*.json → results/r1/metrics_summary.json + metrics_table.md；样例网格图拷到 results/r1/。"""
import glob
import json
import os
import shutil
import sys
root = '/data/samam'
slug = sys.argv[1] if len(sys.argv) > 1 else 'st-r1-eval-01'
raw = f'{root}/results/r1/raw/{slug}'
rows = []
for p in sorted(glob.glob(f'{raw}/results/metrics_*.json')):
    m = json.load(open(p))
    tag = os.path.basename(p)[8:-5]
    a = m['agg']
    r = {'tag': tag, 'n': m['n']}
    for k in ('contentUp', 'content41', 'styleUp', 'style14', 'lpipsAlex', 'ssim', 'sec', 'peakMemMB'):
        r[k] = a.get(k, {}).get('mean')
        r[k + 'Std'] = a.get(k, {}).get('std')
    rows.append(r)
man = json.load(open(f'{raw}/results/manifest_{slug}.json')) if os.path.exists(f'{raw}/results/manifest_{slug}.json') else {}
json.dump({'slug': slug, 'manifest': {k: v for k, v in man.items() if k != 'runs'}, 'runs': man.get('runs'), 'table': rows}, open(f'{root}/results/r1/metrics_summary.json', 'w'), indent=1)
def f(x, d=4):
    return '—' if x is None else f'{x:.{d}f}'
lines = ['| 模型_分辨率_路径 | 对数 | 内容损失(上游 relu4_1+relu5_1) | 内容 relu4_1 | 风格损失(上游 5 层) | 风格 relu1_1–4_1 | LPIPS(alex)↓ | SSIM↑ | 延迟 s/张 | 峰值显存 MB |', '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
for r in rows:
    lines.append(f"| {r['tag']} | {r['n']} | {f(r['contentUp'])} ± {f(r['contentUpStd'],3)} | {f(r['content41'])} | {f(r['styleUp'])} ± {f(r['styleUpStd'],3)} | {f(r['style14'])} | {f(r['lpipsAlex'])} | {f(r['ssim'])} | {f(r['sec'],3)} | {f(r['peakMemMB'],0)} |")
open(f'{root}/results/r1/metrics_table.md', 'w').write('\n'.join(lines) + '\n')
for p in glob.glob(f'{raw}/samples/grid_*.jpg'):
    shutil.copy(p, f'{root}/results/r1/')
print('\n'.join(lines))
