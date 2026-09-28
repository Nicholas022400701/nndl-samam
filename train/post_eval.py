#!/usr/bin/env python3
"""post_eval.py — 评测 kernel 收尾：只拉 results/*.json、samples/*.jpg、日志（不拉 1600 张 PNG），
把本方短程 ckpt 的指标与 A 的 R1 官方 x8 权重（同评测集 800 对、同 metrics.py、同 T4）并排成表，写 results/r2/<tag>_eval_summary.json + 表格 markdown 片段。
用法: python3 post_eval.py --slug st-r2-eval-02 --tag short [--ref x8] [--no-fetch]"""
import argparse, glob, json, os, re, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('--slug', required=True)
ap.add_argument('--tag', default='short')
ap.add_argument('--ref', default='x8', help='A 的 R1 表里对比的权重 x8|x4')
ap.add_argument('--out', default='/data/samam/results/r2')
ap.add_argument('--no-fetch', action='store_true')
ap.add_argument('--user', default='oppenheimersith')
a = ap.parse_args()
raw = os.path.join(a.out, 'raw', a.slug)
os.makedirs(raw, exist_ok=True)
if not a.no_fetch:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    t = time.time()
    got = api.kernels_output(f'{a.user}/{a.slug}', raw, file_pattern=r'(results/[^/]*\.json|samples/[^/]*\.jpg|[^/]*\.log|[^/]*\.txt)$')
    print('fetched', len(got) if hasattr(got, '__len__') else got, f'{time.time() - t:.0f}s', flush=True)
    try:  # kernel 日志（stdout）单独拉
        log = api.kernels_output(f'{a.user}/{a.slug}', raw, file_pattern=r'\.log$')
    except Exception as e:
        print('log pull', repr(e)[:200])
print('raw files:', sorted(os.path.relpath(p, raw) for p in glob.glob(os.path.join(raw, '**', '*'), recursive=True) if os.path.isfile(p)))
rep = None
for p in glob.glob(os.path.join(raw, '**', 'eval_report.json'), recursive=True):
    rep = json.load(open(p))
if rep is None:
    sys.exit('no eval_report.json in ' + raw)
refPath = next(p for p in ['/data/samam/results/r1/metrics_summary.json', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ext_a', 'metrics_summary_r1.json')] if os.path.isfile(p))  # A 的 R1 汇总（repo results/r1/metrics_summary.json）
ref = json.load(open(refPath))
refRows = {r['tag']: r for r in ref['table']}
paper = ref['paperTable1']
keys = [('lpipsAlex', 'LPIPS↓'), ('fid', 'FID↓'), ('artFid', 'ArtFID↓'), ('cfsd', 'CFSD↓'), ('contentUp', 'content loss(up)↓'), ('styleUp', 'style loss(up)↓'), ('content41', 'content41↓'), ('style14', 'style14↓'), ('ssim', 'SSIM↑'), ('sec', 's/pair'), ('peakMemMB', 'peak MB')]
def ours(res):
    st = rep['stages'].get(f'{a.tag}_r{res}', {})
    m = {}
    for p in glob.glob(os.path.join(raw, '**', f'metrics_{a.tag}_r{res}.json'), recursive=True):
        j = json.load(open(p))
        m = {k: v['mean'] for k, v in j.get('agg', {}).items()}
        m.update({k: j['setLevel'][k] for k in ('fid', 'artFid') if j.get('setLevel') and k in j['setLevel']})
        m['n'] = j.get('n')
    if not m and st.get('metrics'):
        m = dict(st['metrics'].get('agg', {}))
        m.update({k: st['metrics']['setLevel'][k] for k in ('fid', 'artFid') if st['metrics'].get('setLevel')})
        m['n'] = st['metrics'].get('n')
    return st, m
summary = {'slug': a.slug, 'tag': a.tag, 'ckpt': rep.get('ckpt'), 'globalStep': rep.get('globalStep'), 'status': rep.get('status'), 'inputMounts': rep.get('inputMounts'), 'mamba': rep.get('mamba'), 'env': rep.get('env'), 'stages': {}, 'ref': f'{a.ref} (A R1 st-r1-eval-01)', 'paperTable1': paper}
lines = []
for res in (512, 256):
    st, m = ours(res)
    rr = refRows.get(f'{a.ref}_r{res}_mamba', {})
    summary['stages'][res] = {'ours': m, 'ref': {k: rr.get(k) for k, _ in keys}, 'stylizeSec': st.get('stylizeSec'), 'secPerPair': st.get('secPerPair'), 'peakMemGB': st.get('peakMemGB'), 'n': st.get('n'), 'partial': st.get('partial'), 'error': st.get('error'), 'skipped': st.get('skipped'), 'metricsRc': st.get('metricsRc'), 'metricsSec': st.get('metricsSec')}
    lines.append(f'\n**{res}×{res}**（800 对 = 20 内容 × 40 风格，本方 n={st.get("n")}, partial={st.get("partial")}, metricsRc={st.get("metricsRc")}）\n')
    lines.append('| 指标 | 本方短程 ckpt (step %s) | 官方 %s 权重（A R1） | 相对差 | 论文 Table 1 (512) |' % (rep.get('globalStep'), a.ref))
    lines.append('| --- | ---: | ---: | ---: | ---: |')
    for k, lab in keys:
        o, r = m.get(k), rr.get(k)
        rel = '' if (o is None or r in (None, 0)) else f'{(o - r) / abs(r) * 100:+.0f}%'
        pk = {'lpipsAlex': 'lpips', 'fid': 'fid', 'artFid': 'artFid', 'cfsd': 'cfsd', 'sec': 'sec'}.get(k)
        pv = paper.get(pk) if (pk and res == 512) else None
        f = (lambda v: '' if v is None else (f'{v:.4f}' if abs(v) < 100 else f'{v:.1f}'))
        lines.append(f'| {lab} | {f(o)} | {f(r)} | {rel} | {f(pv)} |')
md = '\n'.join(lines)
json.dump(summary, open(os.path.join(a.out, f'{a.slug}_summary.json'), 'w'), indent=1, ensure_ascii=False)
open(os.path.join(a.out, f'{a.slug}_table.md'), 'w').write(md + '\n')
print(md)
print('status', rep.get('status'), 'ckpt', rep.get('ckpt'), 'step', rep.get('globalStep'), 'mounts', rep.get('inputMounts'))
