"""R3 聚合（agent C）：读 results/r3/raw/<slug>/out/*.json，写 results/r3/summary.json、REPORT.md 与小图。纯本机、无 torch。
用法：python3 aggregate.py [--raw /data/samam/results/r3/raw --out /data/samam/results/r3]"""
import argparse
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
cjk = [f.name for f in fm.fontManager.ttflist if 'Noto Sans CJK' in f.name or f.name in ('Noto Sans SC', 'Noto Sans TC', 'Noto Sans JP')]
plt.rcParams['font.sans-serif'] = (cjk[:1] if cjk else []) + ['DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
def load(pattern):
    p = sorted(glob.glob(pattern, recursive=True))
    return json.load(open(p[-1])) if p else None
def fitSlope(px, y):
    if len(px) < 2:
        return None
    b, a = np.polyfit(np.log(px), np.log(y), 1)
    return {'slope': round(float(b), 3), 'n': len(px), 'note': 'log-log 最小二乘；n=2 时只是两点连线' if len(px) == 2 else 'log-log 最小二乘'}
def benchTables(b, out):
    rows, fits = {}, {}
    for k, v in b['methods'].items():
        if 'buildError' in v:
            rows[k] = {'buildError': v['buildError']}
            continue
        r = {'paramsM': round(v['paramsM'], 2), 'scan': v.get('scan'), 'res': {}}
        px, sec, mem = [], [], []
        for R, e in v['res'].items():
            if e.get('oom'):
                r['res'][R] = {'oom': True}
            elif 'sec' in e:
                r['res'][R] = {'ms': round(e['sec'] * 1000, 1), 'peakMemMB': round(e['peakMemMB']), 'runs': e['runs'], 'macsThopG': round(e['macsThopG'], 1) if e.get('macsThopG') else None, 'macsTorchG': round(e['macsTorchG'], 1) if e.get('macsTorchG') else None}
                if 'full' in e and 'sec' in e['full']:
                    r['res'][R]['fullMs'] = round(e['full']['sec'] * 1000, 1); r['res'][R]['fullMacsThopG'] = round(e['full'].get('macsThopG') or 0, 1); r['res'][R]['fullMacsTorchG'] = round(e['full'].get('macsTorchG') or 0, 1)
                px.append(int(R) ** 2); sec.append(e['sec']); mem.append(e['peakMemMB'])
            else:
                r['res'][R] = {'error': str(e.get('error'))[:120]}
        r['fit'] = {'latency': fitSlope(px, sec), 'memory': fitSlope(px, mem)}
        rows[k] = r
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    label = {'samam:mamba': 'SaMam (mamba-ssm)', 'samam:chunk': 'SaMam (torch, chunk)', 'samam:loop': 'SaMam (torch, loop)', 'adain': 'AdaIN', 'stytr2': 'StyTR²'}
    for k, v in b['methods'].items():
        if 'buildError' in v:
            continue
        pts = [(int(R) ** 2, e['sec'] * 1000, e['peakMemMB']) for R, e in v['res'].items() if 'sec' in e and not e.get('oom')]
        ooms = [int(R) ** 2 for R, e in v['res'].items() if e.get('oom')]
        if not pts:
            continue
        px, ms, mb = zip(*pts)
        sl = rows[k]['fit']['latency']['slope'] if rows[k]['fit']['latency'] else None
        axs[0].loglog(px, ms, 'o-', label=f"{label.get(k, k)}" + (f" (斜率 {sl})" if sl is not None else ''))
        axs[1].loglog(px, mb, 'o-', label=label.get(k, k))
        for o in ooms:
            axs[0].axvline(o, color=axs[0].lines[-1].get_color(), ls=':', lw=0.8); axs[1].axvline(o, color=axs[1].lines[-1].get_color(), ls=':', lw=0.8)
    for ax, t in zip(axs, ['延迟 (ms, 中位数, 内容分支)', '峰值显存 (MB)']):
        ax.set_xlabel('像素数 (方形输出, 256²…2048²)'); ax.set_title(t); ax.grid(True, which='both', alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle(f"效率随分辨率扩展 — {b['env'].get('gpu')} · 虚线 = 该方法 OOM 的分辨率", fontsize=10); fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_bench_scaling.png'), dpi=130); fig.savefig(os.path.join(out, 'fig_bench_scaling.svg')); plt.close(fig)
    return rows
def hiresTable(h):
    t = {}
    for r in h['runs']:
        if 'buildError' in r:
            continue
        key = f"{r['method']}@{r['long']}"
        e = t.setdefault(key, {'method': r['method'], 'long': r['long'], 'size': r['size'], 'secs': [], 'memMB': [], 'oom': 0, 'skipped': 0})
        if r.get('oom'):
            e['oom'] += 1
        elif r.get('skipped'):
            e['skipped'] += 1
        elif 'sec' in r:
            e['secs'].append(r['sec']); e['memMB'].append(r['peakMemMB'])
    for e in t.values():
        e['meanSec'] = round(float(np.mean(e['secs'])), 2) if e['secs'] else None; e['peakMemMB'] = round(max(e['memMB'])) if e['memMB'] else None; e['nStyles'] = len(e['secs']); del e['secs']; del e['memMB']
    return t
def videoTables(v, out):
    streams = list(v['summary'].keys())
    per = {s: {} for s in streams}
    for r in v['runs']:
        per[r['stream']][f"{r['seq']}/{r['style']}"] = {k: round(r[k], 5) for k in ('warpErr', 'contentLoss', 'styleLoss', 'lpips') if r.get(k) is not None}
    summ = {s: {k: round(x, 5) for k, x in v['summary'][s].items()} for s in streams}
    for s in streams:
        if s in v['timing']:
            summ[s]['msPerFrame'] = round(v['timing'][s]['medianSec'] * 1000, 1)
    # 相对输入帧的 warpErr 倍数（输入帧的 warpErr 是光流误差下限）
    base = v['summary']['input']['warpErr']
    for s in streams:
        if s != 'input':
            summ[s]['warpErrOverInput'] = round(v['summary'][s]['warpErr'] / base, 2)
    order = [s for s in ['input', 'samam', 'samam+blend', 'samam+feat', 'adain', 'adain+blend', 'stytr2', 'stytr2+blend'] if s in streams]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.arange(len(order))
    axs[0].bar(xs, [v['summary'][s]['warpErr'] for s in order], color=['gray' if s == 'input' else ('tab:blue' if s.startswith('samam') else 'tab:orange' if s.startswith('adain') else 'tab:green') for s in order])
    for s, x in zip(order, xs):
        if s != 'input':
            ys = [r['warpErr'] for r in v['runs'] if r['stream'] == s]
            axs[0].plot([x] * len(ys), ys, 'k.', ms=3, alpha=0.5)
    axs[0].set_xticks(xs); axs[0].set_xticklabels(order, rotation=30, ha='right', fontsize=8); axs[0].set_title('时序 warping error（越低越稳；点 = 15 个 序列×风格）'); axs[0].grid(True, axis='y', alpha=0.3)
    for s in order:
        if s == 'input':
            continue
        axs[1].scatter(v['summary'][s]['styleLoss'], v['summary'][s]['warpErr'], s=50, label=s, marker='o' if '+' not in s else ('s' if 'blend' in s else '^'))
    axs[1].set_xlabel('风格损失（越低越像风格图）'); axs[1].set_ylabel('warping error'); axs[1].set_title('稳定 vs 风格化 权衡（均值）'); axs[1].grid(True, alpha=0.3); axs[1].legend(fontsize=7)
    fig.suptitle(f"DAVIS {len(v['seqs'])} 段 × {v['config']['nFrames']} 帧 × {len(v['styles'])} 风格，{v['frameSize'][1]}×{v['frameSize'][0]}，{v['env'].get('gpu')}", fontsize=10); fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_video_stability.png'), dpi=130); fig.savefig(os.path.join(out, 'fig_video_stability.svg')); plt.close(fig)
    return summ, per
def md(summary):
    L = ['# R3 应用与效率 · 聚合结果（agent C，自动生成于 aggregate.py）', '']
    b = summary['bench']
    L += [f"## 1. 效率基准（{b['env']['gpu']}, torch {b['env']['torch']}, mamba-ssm {b['mambaVersion']}）", '', '| 方法 | 参数 (M) | 256² ms | 512² ms | 512² full ms | 1024² ms | 2048² ms | 512² 峰值 MB | 2048² 峰值 MB | 延迟斜率 | 显存斜率 |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for k, r in b['methods'].items():
        if 'buildError' in r:
            L.append(f"| {k} | build error | | | | | | | | | |"); continue
        g = lambda R, f: (r['res'].get(R, {}).get(f) if not r['res'].get(R, {}).get('oom') else 'OOM')
        L.append(f"| {k} | {r['paramsM']} | {g('256', 'ms')} | {g('512', 'ms')} | {g('512', 'fullMs')} | {g('1024', 'ms')} | {g('2048', 'ms')} | {g('512', 'peakMemMB')} | {g('2048', 'peakMemMB')} | {r['fit']['latency']['slope'] if r['fit']['latency'] else ''} | {r['fit']['memory']['slope'] if r['fit']['memory'] else ''} |")
    F, C = b['ratio'].get('full', {}), b['ratio'].get('content', {})
    # 口径：bench.py 顶层 ratio.secSamamOverStytr2At512 = 内容分支 84.67/363.47 ms = 0.233；full（内容 + 风格分支，论文协议）= 108.42/472.92 ms = 0.229。此前这句把 0.233 标成了 full，08:2xZ 改正。
    L += ['', f"- 512² SaMam/StyTR² 延迟比：**full 口径（内容 + 风格分支，论文协议）{F.get('secSamamOverStytr2At512', float('nan')):.3f}**（{F.get('samamMs')} / {F.get('stytr2Ms')} ms，中位数）；内容分支口径 {C.get('secSamamOverStytr2At512', float('nan')):.3f}（{C.get('samamMs')} / {C.get('stytr2Ms')} ms）；论文 0.034/0.385 = {b['ratio']['paperSecRatio']:.3f}（RTX 3090）。MACs 比：full 口径 thop {F.get('macsThopSamamOverStytr2At512', float('nan')):.3f} / torch 算子 {F.get('macsTorchSamamOverStytr2At512', float('nan')):.3f}，内容分支 thop {C.get('macsThopSamamOverStytr2At512', float('nan')):.3f} / torch 算子 {C.get('macsTorchSamamOverStytr2At512', float('nan')):.3f}（论文 {b['ratio']['paperMacsRatio']:.3f}）。",
          '- 斜率 = log(延迟或显存) 对 log(像素数) 的最小二乘斜率；1.0 = 线性。StyTR² 只有 256²/512² 两点（1024² 起 OOM）。', '']
    L += ['## 2. 高分辨率样例（内容图 4:3，长边 1024/2048/3072/4032，3 个风格取均值）', '', '| 方法 | 长边 | 尺寸 | 单张 s | 峰值 MB | 风格数 | OOM |', '|---|---|---|---|---|---|---|']
    for e in summary['hires'].values():
        L.append(f"| {e['method']} | {e['long']} | {e['size'][0]}×{e['size'][1]} | {e['meanSec']} | {e['peakMemMB']} | {e['nStyles']} | {e['oom']} |")
    v = summary['video']
    L += ['', f"## 3. 视频时序一致性（DAVIS 2017 val {v['nSeqs']} 段 × {v['nFrames']} 帧 × {v['nStyles']} 风格，{v['frameSize']}，α = {v['alpha']}）", '', '| 流 | warping error | /输入帧 | 内容损失 | 风格损失 | LPIPS(O,C) | ms/帧 |', '|---|---|---|---|---|---|---|']
    for s, e in v['summary'].items():
        L.append(f"| {s} | {e['warpErr']:.5f} | {e.get('warpErrOverInput', '')} | {e.get('contentLoss', '')} | {e.get('styleLoss', '')} | {e.get('lpips', '')} | {e.get('msPerFrame', '')} |")
    L += ['', '- warping error：非遮挡像素上 ‖O_t − W_t(O_{t−1})‖² 均值（RGB [0,1]），RAFT-Large 光流，Ruder 2016 掩码；"输入帧"行是对原始内容帧算同一指标 = 光流误差下限。', '- +blend：像素级递推融合 O_t ← O_t + α·M·(W(O_{t−1}) − O_t)；+feat：SaMam 解码器前特征级同式融合。二者都不训练。', '- 内容/风格损失按上游 LOSS/losses.py 定义（VGG relu4_1/5_1 归一化特征 MSE；5 层 μ/σ MSE）；LPIPS(O, C) AlexNet。ArtFID/CFSD 由 A 的脚本另算。', '']
    L += ['## 4. 图（GitHub 上放 svg，本机另有 png）', '', '![bench](fig_bench_scaling.svg)', '', '![video](fig_video_stability.svg)', '']
    return '\n'.join(L)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='/data/samam/results/r3/raw')
    ap.add_argument('--out', default='/data/samam/results/r3')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b = load(os.path.join(a.raw, 'st-r3-bench-01', '**', 'bench.json')); h = load(os.path.join(a.raw, 'st-r3-bench-01', '**', 'hires.json')); v = load(os.path.join(a.raw, 'st-r3-video-01', '**', 'video_metrics.json'))
    mb = load(os.path.join(a.raw, 'st-r3-bench-01', '**', 'manifest_*.json')); mv = load(os.path.join(a.raw, 'st-r3-video-01', '**', 'manifest_*.json'))
    summary = {'generatedFrom': {'bench': 'st-r3-bench-01', 'video': 'st-r3-video-01'}, 'wallH': {'bench': round((mb or {}).get('elapsedSec', 0) / 3600, 3), 'video': round((mv or {}).get('elapsedSec', 0) / 3600, 3)}}
    if b:
        rat = dict(b['ratio'])
        s5c, t5c = b['methods'].get('samam:mamba', {}).get('res', {}).get('512', {}), b['methods'].get('stytr2', {}).get('res', {}).get('512', {})
        s5, t5 = s5c.get('full', {}), t5c.get('full', {})
        if s5.get('macsTorchG') and t5.get('macsTorchG'):
            rat['macsTorchSamamOverStytr2At512'] = s5['macsTorchG'] / t5['macsTorchG']
        # 口径说明：bench.py 写入的 secSamamOverStytr2At512 / macsThopSamamOverStytr2At512 是内容分支（content branch）口径；
        # macsTorchSamamOverStytr2At512（上面）是 full 口径。下面把两套口径各自完整给出，REPORT.md 的比值句只用 full / content 两个子表。
        def ratios(s, t):
            r = {}
            if s.get('sec') and t.get('sec'):
                r['secSamamOverStytr2At512'] = s['sec'] / t['sec']; r['samamMs'] = round(s['sec'] * 1000, 1); r['stytr2Ms'] = round(t['sec'] * 1000, 1)
            for k in ('macsThopG', 'macsTorchG'):
                if s.get(k) and t.get(k):
                    r[k.replace('G', 'SamamOverStytr2At512')] = s[k] / t[k]
            return r
        rat['note'] = 'secSamamOverStytr2At512 与 macsThopSamamOverStytr2At512 = 内容分支口径（bench.py 原字段）；macsTorchSamamOverStytr2At512 = full 口径；full / content 两个子表各给完整口径（full = 内容 + 风格分支，论文 Table 1 协议）。'
        rat['full'] = ratios(s5, t5); rat['content'] = ratios(s5c, t5c)
        summary['bench'] = {'env': b['env'], 'paper': b['paper'], 'mambaVersion': (mb or {}).get('steps', {}).get('mamba', {}).get('version'), 'ratio': rat, 'methods': benchTables(b, a.out)}
    if h:
        summary['hires'] = hiresTable(h)
    if v:
        summ, per = videoTables(v, a.out)
        summary['video'] = {'nSeqs': len(v['seqs']), 'nFrames': v['config']['nFrames'], 'nStyles': len(v['styles']), 'frameSize': f"{v['frameSize'][1]}×{v['frameSize'][0]}", 'alpha': v['alpha'], 'scan': v['env'].get('scan'), 'truncated': v['truncated'], 'summary': summ, 'perSeqStyle': per, 'timing': v['timing']}
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, 'REPORT.md'), 'w') as f:
        f.write(md(summary))
    print('wrote', a.out, 'summary.json REPORT.md fig_bench_scaling.png fig_video_stability.png')
    for k, r in summary.get('bench', {}).get('methods', {}).items():
        print(f"  {k:13s} slope latency {r.get('fit', {}).get('latency')} memory {r.get('fit', {}).get('memory')}")
if __name__ == '__main__':
    main()
