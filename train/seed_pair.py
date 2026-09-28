#!/usr/bin/env python3
"""seed_pair.py — (c) SAIN→IN 的成对 seed 复制分析（协调者 08:25Z）：
  基线 s0 (st-r2-train-01 @2000 / eval st-r2-eval-03)  vs  (c) s0 (st-r2-abl-c-01 / st-r2-abl-c-ev-01)
  基线 s1 (st-r2-base-s1-01 / st-r2-base-s1-ev-01)      vs  (c) s1 (st-r2-abl-c-s1-01 / st-r2-abl-c-s1-ev-01)
逐指标列：seed 差 = 基线 s1 − 基线 s0；效应 = (c) − 基线（同 seed）s0 / s1；一致 = 两 seed 上效应同向且都是“更好”方向；超过 seed 差 = min|效应| > |seed 差|。
训练损失同样处理（末 100 步窗均值，四项）。结论按“两 seed 一致 / 如实降级”模板自动生成。
输出 results/r2/seed_pair.md、seed_pair.json、seed_pair_curves.svg。缺文件时只出能出的部分。"""
import argparse, json, os, statistics as st
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/data/samam/results/r2'); a = ap.parse_args(); O = a.out
def J(p):
    p = os.path.join(O, p); return json.load(open(p)) if os.path.isfile(p) else None
EV = {('base', 0): 'st-r2-eval-03', ('c', 0): 'st-r2-abl-c-ev-01', ('base', 1): 'st-r2-base-s1-ev-01', ('c', 1): 'st-r2-abl-c-s1-ev-01'}
TR = {('base', 0): 'st-r2-train-01', ('c', 0): 'st-r2-abl-c-01', ('base', 1): 'st-r2-base-s1-01', ('c', 1): 'st-r2-abl-c-s1-01'}
COLS = [('lpipsAlex', 'LPIPS', -1), ('fid', 'FID', -1), ('artFid', 'ArtFID', -1), ('cfsd', 'CFSD', -1), ('contentUp', '内容损失(上游)', -1), ('styleUp', '风格损失(上游)', -1), ('style14', 'style14', -1), ('ssim', 'SSIM', +1)]
LOSS = [('loss_content', 'content×7'), ('loss_style', 'style×7'), ('id_loss1', 'id1×70'), ('id_loss2', 'id2×1')]
ev = {k: J(f'{s}_summary.json') for k, s in EV.items()}
def metric(k, res, key):
    d = ev.get(k)
    try: return d['stages'][res]['ours'][key]
    except Exception: return None
def losses(k):
    d = J(f'raw/{TR[k]}/results/losses.json')
    if not d: return None
    cols = d['columns']; return [dict(zip(cols, r)) for r in d['rows']]
LS = {k: losses(k) for k in TR}
steps = {k: (LS[k][-1]['step'] + 1 if LS[k] else None) for k in TR}
def win(rows, lo, hi, key):
    v = [r[key] for r in rows if lo <= r['step'] < hi]; return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else (None, None, 0)
out = {'evalSlugs': {f'{k[0]}_s{k[1]}': v for k, v in EV.items()}, 'trainSlugs': {f'{k[0]}_s{k[1]}': v for k, v in TR.items()}, 'stepsDone': {f'{k[0]}_s{k[1]}': steps[k] for k in TR}, 'eval': {}, 'train': {}, 'missing': []}
for k, s in EV.items():
    if not ev[k]: out['missing'].append(s + '_summary.json')
for k, s in TR.items():
    if not LS[k]: out['missing'].append(f'raw/{s}/results/losses.json')
L = [f"# (c) SAIN→IN 成对 seed 复制（seed 0 与 seed 1；seed 只改初始化 + 数据顺序；同 seed 的基线与 (c) 共享初始化与数据顺序）\n",
     f"训练步数：基线 s0 {steps[('base',0)]}（取前 2000 步）/ (c) s0 {steps[('c',0)]} / 基线 s1 {steps[('base',1)]} / (c) s1 {steps[('c',1)]}。" + (f" 缺：{', '.join(out['missing'])}" if out['missing'] else '')]
def fmt(v, key=None):
    if v is None: return '—'
    return f'{v:.4f}' if key in ('lpipsAlex', 'cfsd') else f'{v:.3f}' if key in ('contentUp', 'styleUp', 'style14', 'ssim') else f'{v:.2f}'
verdict = {}
for res in ('512', '256'):
    L += [f"\n## 评测 {res}²（800 对；效应 = (c) − 基线，同 seed；负号 = 更低）\n",
          "| 指标 | 基线 s0 | (c) s0 | 基线 s1 | (c) s1 | seed 差（基线 s1−s0） | 效应 s0 | 效应 s1 | 两 seed 同向且更好 | min\\|效应\\| > \\|seed 差\\| |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"]
    rows = []; nCons = nExceed = nAvail = 0
    for key, name, sgn in COLS:
        b0, c0, b1, c1 = (metric(('base', 0), res, key), metric(('c', 0), res, key), metric(('base', 1), res, key), metric(('c', 1), res, key))
        sd = (b1 - b0) if (b0 is not None and b1 is not None) else None
        e0 = (c0 - b0) if (b0 is not None and c0 is not None) else None
        e1 = (c1 - b1) if (b1 is not None and c1 is not None) else None
        cons = exceed = None
        if e0 is not None and e1 is not None:
            nAvail += 1
            cons = (e0 * sgn > 0) and (e1 * sgn > 0)   # 更好方向：sgn=-1 → 效应为负；sgn=+1 → 效应为正
            nCons += cons
            if sd is not None:
                exceed = min(abs(e0), abs(e1)) > abs(sd); nExceed += (cons and exceed)
        rows.append({'metric': key, 'base_s0': b0, 'c_s0': c0, 'base_s1': b1, 'c_s1': c1, 'seedDiff': sd, 'effect_s0': e0, 'effect_s1': e1, 'consistentBetter': cons, 'exceedsSeedDiff': exceed})
        pct = lambda e, b: f' ({e / b * 100:+.0f}%)' if (e is not None and b) else ''
        L.append(f"| {name} | {fmt(b0, key)} | {fmt(c0, key)} | {fmt(b1, key)} | {fmt(c1, key)} | {fmt(sd, key)}{pct(sd, b0)} | {fmt(e0, key)}{pct(e0, b0)} | {fmt(e1, key)}{pct(e1, b1)} | {'—' if cons is None else ('✓' if cons else '✗')} | {'—' if exceed is None else ('✓' if exceed else '✗')} |")
    out['eval'][res] = {'rows': rows, 'nAvailable': nAvail, 'nConsistentBetter': nCons, 'nConsistentAndExceed': nExceed}
    verdict[res] = (nAvail, nCons, nExceed)
    if nAvail: L.append(f"\n{res}²：{nAvail} 项里 {nCons} 项两 seed 同向更好，其中 {nExceed} 项差值在两个 seed 上都大于 seed 差。")
# 训练损失
L += ["\n## 训练损失（末 100 步窗均值 ± 逐步 std；步窗 = 各自 stepsDone 前 100 步，基线 s0 取 1900–1999）\n",
      "| 项 | 基线 s0 | (c) s0 | 基线 s1 | (c) s1 | seed 差 | 效应 s0 | 效应 s1 | 两 seed 都更低 | min\\|效应\\| > \\|seed 差\\| |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"]
trows = []; tCons = tExceed = tAvail = 0
def lastwin(k, key):
    if not LS[k]: return (None, None, 0)
    n = 2000 if k == ('base', 0) else steps[k]
    return win(LS[k], n - 100, n, key)
for key, name in LOSS:
    w = {k: lastwin(k, key) for k in TR}
    b0, c0, b1, c1 = (w[('base', 0)][0], w[('c', 0)][0], w[('base', 1)][0], w[('c', 1)][0])
    sd = (b1 - b0) if (b0 is not None and b1 is not None) else None
    e0 = (c0 - b0) if (b0 is not None and c0 is not None) else None
    e1 = (c1 - b1) if (b1 is not None and c1 is not None) else None
    cons = exceed = None
    if e0 is not None and e1 is not None:
        tAvail += 1; cons = e0 < 0 and e1 < 0; tCons += cons
        if sd is not None: exceed = min(abs(e0), abs(e1)) > abs(sd); tExceed += (cons and exceed)
    trows.append({'term': key, 'base_s0': b0, 'c_s0': c0, 'base_s1': b1, 'c_s1': c1, 'std': {f'{k[0]}_s{k[1]}': w[k][1] for k in TR}, 'seedDiff': sd, 'effect_s0': e0, 'effect_s1': e1, 'consistentLower': cons, 'exceedsSeedDiff': exceed})
    f2 = lambda k: '—' if w[k][0] is None else f'{w[k][0]:.2f}±{w[k][1]:.2f}'
    f1 = lambda v: '—' if v is None else f'{v:+.2f}'
    L.append(f"| {name} | {f2(('base',0))} | {f2(('c',0))} | {f2(('base',1))} | {f2(('c',1))} | {f1(sd)} | {f1(e0)} | {f1(e1)} | {'—' if cons is None else ('✓' if cons else '✗')} | {'—' if exceed is None else ('✓' if exceed else '✗')} |")
out['train'] = {'rows': trows, 'nAvailable': tAvail, 'nConsistentLower': tCons, 'nConsistentAndExceed': tExceed}
if tAvail: L.append(f"\n训练损失：{tAvail} 项里 {tCons} 项两 seed 都更低，其中 {tExceed} 项差值在两个 seed 上都大于 seed 差。")
# 结论模板
concl = []
if all(verdict[r][0] == 8 for r in verdict) and tAvail == 4:
    ok = all(verdict[r][1] >= 7 and verdict[r][2] >= 7 for r in verdict)
    if ok:
        concl.append("**结论升级为“两 seed 一致”**：512² 与 256² 上 (c) 在 ≥7/8 指标上于两个 seed 都更好，且每项差值都大于基线 seed 0 vs seed 1 的差；训练四项损失同样两 seed 都更低（表见上）。仍是 n=2 seed、2000 步（官方 200k 的 1%）；不推断收敛后的结论（论文 Table 2）。")
    else:
        bad = {r: [row['metric'] for row in out['eval'][r]['rows'] if not (row['consistentBetter'] and row['exceedsSeedDiff'])] for r in verdict}
        concl.append(f"**结论如实降级**：两 seed 一致且差值大于 seed 差的指标数 512² {verdict['512'][2]}/8、256² {verdict['256'][2]}/8（不满足“≥7/8”）；不满足的项：512² {bad['512']}，256² {bad['256']}。写法：“(c) 在 2000 步同步数上多数指标更好，但 seed 间方差与效应量同量级，单独指标不作结论”；训练损失 {tCons}/4 两 seed 都更低（{tExceed}/4 超过 seed 差）。")
else:
    concl.append(f"（部分结果未到，暂不出结论；缺 {len(out['missing'])} 个文件。）")
L += ["\n## 结论（脚本按模板生成，阈值：两档各 ≥7/8 指标两 seed 同向更好且 min|效应| > |seed 差|）\n"] + concl
out['conclusion'] = concl
open(os.path.join(O, 'seed_pair.md'), 'w').write('\n'.join(L) + '\n')
json.dump(out, open(os.path.join(O, 'seed_pair.json'), 'w'), indent=1, ensure_ascii=False)
# 曲线
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    sty = {('base', 0): ('tab:blue', '-', '基线 s0'), ('c', 0): ('tab:red', '-', '(c) SAIN→IN s0'), ('base', 1): ('tab:blue', '--', '基线 s1'), ('c', 1): ('tab:red', '--', '(c) SAIN→IN s1')}
    for ax, (key, name) in zip(axs, LOSS[:2]):
        for k, rows in LS.items():
            if not rows: continue
            rows = [r for r in rows if r['step'] < 2000]
            xs = [r['step'] for r in rows]; ys = [r[key] for r in rows]
            W = 100; ma = [st.mean(ys[max(0, i - W + 1):i + 1]) for i in range(len(ys))]
            c, ls, lab = sty[k]; ax.plot(xs, ma, color=c, ls=ls, lw=1.4, label=lab)
        ax.set_title(f'{name}（100 步滑动均值）'); ax.set_xlabel('step'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(O, 'seed_pair_curves.svg')); print('curves saved')
except Exception as e:
    print('curves skipped:', repr(e)[:200])
print('\n'.join(L[-3:]))
print('missing:', out['missing'])
