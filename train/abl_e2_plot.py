#!/usr/bin/env python3
"""abl_e2_plot.py — (e′) identity 前 N 步开、之后关：与基线 seed 0（st-r2-train-01）和 (e) 全程关（st-r2-abl-e-01）同步数比较。
输入 results/r2/raw/<slug>/results/{losses,run}.json；输出 results/r2/abl_e2_curves.svg、abl_e2_table.md、abl_e2_summary.json、abl_e2.md（REPORT §6.8 正文，mkreport6.py 嵌入）。
判据（事先定）：关掉 identity 后若 content×7 在末 100 步窗回到 (e) 平台值（13.87±0.3）且输出 std < 1e-3 → “塔回去 = identity 持续必需”；
若 content/style 末窗与基线 seed 0 同步数窗之差 < 基线自身 100 步窗的逐步 std 的 2 倍且 std 保持 > 0.05 → “未塔回、沿基线轨迹 = 破对称角色”；其余写“中间态”。
用法: python3 abl_e2_plot.py [--e2 st-r2-abl-e2-01] [--off 500]"""
import argparse, json, os, statistics as st
ap = argparse.ArgumentParser(); ap.add_argument('--base', default='st-r2-train-01'); ap.add_argument('--e', default='st-r2-abl-e-01'); ap.add_argument('--e2', default='st-r2-abl-e2-01')
ap.add_argument('--base1', default='st-r2-base-s1-01', help='基线 seed 1（可选，只作 seed 噪声参照；缺则跳过）'); ap.add_argument('--off', type=int, default=500); ap.add_argument('--out', default='/data/samam/results/r2'); a = ap.parse_args()
R = os.path.join(a.out, 'raw')
def load(slug):
    d = json.load(open(os.path.join(R, slug, 'results', 'losses.json'))); cols = d['columns']
    rows = [dict(zip(cols, r)) for r in d['rows']]
    run = json.load(open(os.path.join(R, slug, 'results', 'run.json')))
    return rows, run
B, runB = load(a.base); E, runE = load(a.e); X, runX = load(a.e2)
S1 = load(a.base1)[0] if a.base1 and os.path.exists(os.path.join(R, a.base1, 'results', 'losses.json')) else None
n = len(X); off = a.off
def win(rows, lo, hi, k):
    v = [r[k] for r in rows if lo <= r['step'] < hi and k in r and r[k] is not None]
    return (st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)) if v else (None, None, 0)
wins = [(0, 100), (off - 100, off), (off, off + 100), (off + 100, off + 300), (off + 300, off + 600)]
wins = [w for w in wins if w[1] <= n]
if (n - 100, n) not in wins: wins.append((n - 100, n))
rowsT = []
for lo, hi in wins:
    r = {'win': [lo, hi - 1]}
    for name, rows in (('base', B), ('e', E), ('e2', X)) + ((('b1', S1),) if S1 else ()):
        c = win(rows, lo, hi, 'loss_content'); s_ = win(rows, lo, hi, 'loss_style')
        r[name] = {'content': None if c[0] is None else round(c[0], 3), 'contentStd': None if c[1] is None else round(c[1], 3), 'style': None if s_[0] is None else round(s_[0], 3), 'styleStd': None if s_[1] is None else round(s_[1], 3)}
    sd = win(X, lo, hi, 'out_std'); r['e2']['outStd'] = None if sd[0] is None else round(sd[0], 5)
    idw = win(X, lo, hi, 'identity_on'); r['e2']['identityOn'] = None if idw[0] is None else round(idw[0], 2)
    rowsT.append(r)
# 判据
plateau = win(E, len(E) - 1000, len(E), 'loss_content')[0]  # (e) 的常数平台值（末 1000 步）
last = rowsT[-1]; lastStd = last['e2']['outStd']
bC, bS = last['base']['content'], last['base']['style']; xC, xS = last['e2']['content'], last['e2']['style']
bCsd, bSsd = last['base']['contentStd'], last['base']['styleStd']
collapsed = (xC is not None and abs(xC - plateau) < 0.3) and (lastStd is not None and lastStd < 1e-3)
onTrack = (xC is not None and abs(xC - bC) < 2 * bCsd and abs(xS - bS) < 2 * bSsd) and (lastStd is not None and lastStd > 0.05)
verdict = 'collapsed' if collapsed else ('on_baseline_track' if onTrack else 'intermediate')
# 关掉后的首个 100 步窗 vs 关前 100 步窗（跳变）
pre = next(r for r in rowsT if r['win'][0] == off - 100); post = next((r for r in rowsT if r['win'][0] == off), None)
seedRef = None
if S1 and post and last.get('b1', {}).get('content') is not None and post.get('b1', {}).get('content') is not None:
    seedRef = {'base1': a.base1, 'lastWin': {'content': last['b1']['content'], 'style': last['b1']['style']},
               'seedDiffLastWin': {'content': round(abs(bC - last['b1']['content']), 3), 'style': round(abs(bS - last['b1']['style']), 3)},
               'e2MinusBase': {'content': round(xC - bC, 3), 'style': round(xS - bS, 3)}, 'e2MinusBase1': {'content': round(xC - last['b1']['content'], 3), 'style': round(xS - last['b1']['style'], 3)},
               'driftAfterOff': {k: {'content': round(last[k]['content'] - post[k]['content'], 3), 'style': round(last[k]['style'] - post[k]['style'], 3)} for k in ('base', 'b1', 'e2')}}
summary = {'base': a.base, 'e': a.e, 'e2': a.e2, 'offStep': off, 'stepsDone': {'base': len(B), 'e': len(E), 'e2': n}, 'run': {k: {kk: rr.get(kk) for kk in ('stepsDone', 'trainSec', 'secPerStep', 'peakMemGB', 'stopReason')} for k, rr in (('base', runB), ('e', runE), ('e2', runX))},
           'plateauContentE': round(plateau, 3), 'windows': rowsT, 'verdict': verdict,
           'criteria': {'collapsed': '末 100 步 |content − (e) 平台| < 0.3 且 out_std < 1e-3', 'on_baseline_track': '末 100 步 |content − 基线| < 2×基线窗 std 且 |style − 基线| < 2×基线窗 std 且 out_std > 0.05'},
           'preOff': pre, 'postOff': post, 'seedRef': seedRef}
json.dump(summary, open(os.path.join(a.out, 'abl_e2_summary.json'), 'w'), ensure_ascii=False, indent=1)
# 表
L = ['| 步窗 | 基线 s0 content×7 | 基线 s1 content×7 | (e) content×7 | (e′) content×7 | 基线 s0 style×7 | 基线 s1 style×7 | (e) style×7 | (e′) style×7 | (e′) 输出 std | (e′) identity |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |'] if S1 else ['| 步窗 | 基线 s0 content×7 | (e) content×7 | (e′) content×7 | 基线 style×7 | (e) style×7 | (e′) style×7 | (e′) 输出 std | (e′) identity |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |']
f = lambda v: '—' if v is None else (f'{v:.2f}' if abs(v) >= 0.01 else f'{v:.1e}')
for r in rowsT:
    b1c = f" {f(r['b1']['content'])} |" if S1 else ''; b1s = f" {f(r['b1']['style'])} |" if S1 else ''
    L.append(f"| {r['win'][0]}–{r['win'][1]} | {f(r['base']['content'])} |{b1c} {f(r['e']['content'])} | {f(r['e2']['content'])} | {f(r['base']['style'])} |{b1s} {f(r['e']['style'])} | {f(r['e2']['style'])} | {f(r['e2']['outStd'])} | {'开' if (r['e2']['identityOn'] or 0) > 0.5 else '关'} |")
open(os.path.join(a.out, 'abl_e2_table.md'), 'w').write('\n'.join(L) + '\n')
# 图
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']; matplotlib.rcParams['axes.unicode_minus'] = False
def smooth(rows, k, w=100, N=None):
    v = [r[k] for r in rows if k in r][:N]; out = []
    for i in range(len(v)):
        lo = max(0, i - w + 1); out.append(sum(v[lo:i + 1]) / (i + 1 - lo))
    return out
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, k, name in ((axs[0], 'loss_content', 'content×7'), (axs[1], 'loss_style', 'style×7')):
    for rows, lab, c, ls in ((B, 'baseline seed 0 (identity on throughout)', 'C0', '-'), (E, '(e) identity off throughout', 'C3', '-'), (X, f"(e′) identity on for the first {off} steps, then off", 'C2', '-')) + (((S1, 'baseline seed 1 (seed-noise reference)', 'C0', '--'),) if S1 else ()):
        y = smooth(rows, k, N=n); ax.plot(range(0, len(y), 2), y[::2], label=lab, color=c, lw=1.4 if ls == '-' else 0.9, ls=ls)
    ax.axvline(off, color='k', ls='--', lw=.8); ax.set_title(f'{name} (100-step running mean, steps 0–{n - 1})'); ax.set_xlabel('training step'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    if k == 'loss_content': ax.axhline(plateau, color='C3', ls=':', lw=.8)
ax = axs[2]; v = [r['out_std'] for r in X if 'out_std' in r]
ax.plot(v, color='C2', lw=.8, label="(e′) output pixel std (per step, batch mean)"); ax.set_yscale('log'); ax.axvline(off, color='k', ls='--', lw=.8); ax.axhline(1e-4, color='C3', ls=':', lw=.8, label='(e) collapse level 1e-4')
ax.set_title('(e′) output pixel std'); ax.set_xlabel('training step'); ax.grid(alpha=.3, which='both'); ax.legend(fontsize=8)
fig.suptitle(f"(e′) identity on→off at step {off} vs baseline seed 0 / (e)", fontsize=11); fig.tight_layout()
fig.savefig(os.path.join(a.out, 'abl_e2_curves.svg'))
# §6.8 正文
vtext = {'collapsed': f"**塔回去了**：关掉 identity 后 content×7 回到 (e) 的常数平台（末 100 步 {f(xC)} vs 平台 {plateau:.2f}），输出像素 std 掉到 {f(lastStd)}（(e) 量级 1e-4）→ 在这套代码/超参下 identity 项是**持续必需**的，不只是破对称。",
         'on_baseline_track': f"**没有塔回去**：关掉 identity 后 content×7 / style×7 末 100 步 {f(xC)} / {f(xS)}，基线 seed 0 同步数 {f(bC)} / {f(bS)}（基线窗逐步 std {f(bCsd)} / {f(bSsd)}），输出像素 std {f(lastStd)} 远离 1e-4 → identity 项在这里的角色是**破对称 / 把输出拉出常数平台**，脱离平台后不再必需（{n - off} 步尺度）。",
         'intermediate': f"**中间态**：关掉 identity 后没有回到常数平台（末 100 步 content×7 {f(xC)} vs (e) 平台 {plateau:.2f}，输出 std {f(lastStd)}），但 content/style 也没有贴着基线 seed 0 走（基线同步数 {f(bC)} / {f(bS)}，(e′) {f(xC)} / {f(xS)}）→ identity 项既是破对称项、也在脱离平台后继续影响轨迹；只有 {n - off} 步，不下更强结论。"}[verdict]
s1text = ''
if seedRef:
    d = seedRef['driftAfterOff']; s1text = (f"seed 噪声参照（基线 seed 1 `{a.base1}` 同步数）：末窗 content×7 基线 s0 {f(bC)} / s1 {f(seedRef['lastWin']['content'])}（两 seed 差 {seedRef['seedDiffLastWin']['content']:.2f}），(e′) {f(xC)}，高出 s0 {seedRef['e2MinusBase']['content']:+.2f}、s1 {seedRef['e2MinusBase1']['content']:+.2f}；"
                                         f"style×7 基线 s0 {f(bS)} / s1 {f(seedRef['lastWin']['style'])}（两 seed 差 {seedRef['seedDiffLastWin']['style']:.2f}），(e′) {f(xS)}。"
                                         f"关后走势（关后首 100 步窗 → 末 100 步窗 的 content×7 变化）：基线 s0 {d['base']['content']:+.2f}、s1 {d['b1']['content']:+.2f}、(e′) {d['e2']['content']:+.2f}；style×7：s0 {d['base']['style']:+.2f}、s1 {d['b1']['style']:+.2f}、(e′) {d['e2']['style']:+.2f}。")
preSeed = f"，两 seed 基线同窗差 {abs(pre['base']['content'] - pre['b1']['content']):.2f}" if S1 and pre.get('b1', {}).get('content') is not None else ''
reading = ''
if seedRef and verdict == 'intermediate':
    d = seedRef['driftAfterOff']; b1S_ = seedRef['lastWin']['style']
    stalled = d['e2']['content'] > -0.5 and max(d['base']['content'], d['b1']['content']) < -1.5
    styleIn = min(bS, b1S_) - 0.5 <= xS <= max(bS, b1S_) + 0.5
    reading = ('读法：关掉 identity 后 content×7 基本停止下降（两 seed 基线同期继续降），' if stalled else '读法：关后 content×7 的走势与基线差别不大，') + ('而 style×7 继续与基线同幅下降、末窗落在两 seed 基线之间' if styleIn else 'style×7 末窗也偏离两 seed 基线') + '。' + ('倾向：identity 项脱离平台后不再是防塌缩必需，但仍持续贡献 content 项的下降——单 seed、一次切换，作为假设记录，不作结论。' if stalled and styleIn else '单 seed、一次切换，作为观察记录，不作结论。')
jump = '' if not post else f"切换处：关前 100 步窗 content×7 {f(pre['e2']['content'])} / style×7 {f(pre['e2']['style'])} / std {f(pre['e2']['outStd'])} → 关后首 100 步窗 {f(post['e2']['content'])} / {f(post['e2']['style'])} / {f(post['e2']['outStd'])}（基线同窗 {f(pre['base']['content'])}→{f(post['base']['content'])} / {f(pre['base']['style'])}→{f(post['base']['style'])}）。"
md = f"""(e′) `st-r2-abl-e2-01`（协调者 11:46Z 决定，本周余量 1.455 h；只训不评）：基线协议 seed 0，identity 前 {off} 步开（70/1）、第 {off + 1} 步起关（0/0），`--iterations {runX['config']['iterations']} --max-seconds {runX['config']['max_seconds']:.0f}`；实际 **{n} 步 / {runX['trainSec']:.0f} s，{runX['secPerStep']} s/step**，峰值 {runX['peakMemGB']} GB，停因 `{runX['stopReason']}`。前 {off} 步与基线 seed 0 同命令同 seed，但 GPU 非确定性使逐步轨迹并不相同（关前 100 步窗 content×7 基线 s0 {f(pre['base']['content'])} vs (e′) {f(pre['e2']['content'])}{preSeed}），所以只做 100 步窗比较，不比单步。问题只有一个：脱离常数平台后再去掉 identity，会不会塔回去。
{jump}
{vtext}
{s1text}{reading}
判据（事先写在 `train/abl_e2_plot.py`）：塔回 = 末 100 步 |content×7 − (e) 平台 {plateau:.2f}| < 0.3 且输出 std < 1e-3；沿基线 = 末窗 content/style 与基线 seed 0 同步数窗之差 < 2× 基线窗逐步 std 且 std > 0.05；其余为中间态。局限：单 seed、{n} 步、一个切换点（{off}）；(e′) 关掉 identity 后每步前向量为基线 1/3，不是算力匹配对比。

{chr(10).join(L)}

图 `abl_e2_curves.svg`（content×7 / style×7 100 步滑动均值 + (e′) 输出像素 std 对数轴，竖线 = 切换步），数字 `abl_e2_summary.json`。"""
open(os.path.join(a.out, 'abl_e2.md'), 'w').write(md + '\n')
print('verdict', verdict, 'steps', n, 'last content/style/std', xC, xS, lastStd, '| base', bC, bS, '| plateau', round(plateau, 3))
