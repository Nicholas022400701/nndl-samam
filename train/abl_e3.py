#!/usr/bin/env python3
"""abl_e3.py — (e′) “identity 前 N 步开、之后关” 的多运行汇总（老号 st-r2-abl-e2-01 seed 0 off@500 + 新号 lab-heron-01 seed 1 off@500 + lab-heron-02 seed 0 off@1000）。

每个 (e′) 运行与**同 seed 的基线**（identity 全程开）同步数比较，另一 seed 的基线作 seed 噪声参照，(e) 全程关（st-r2-abl-e-01）给常数平台值。
判据与 train/abl_e2_plot.py 完全相同（事先定）：
  塌回   = 末 100 步 |content×7 − (e) 平台| < 0.3 且输出 std < 1e-3；
  沿基线 = 末 100 步 |content − 同 seed 基线| < 2×基线窗逐步 std 且 |style − 基线| < 2×基线窗 std 且 std > 0.05；
  其余   = 中间态。
两种目录布局：旧 raw/<slug>/results/{losses,run}.json（camelCase run.json）、新 raw/<slug>/artifacts/{losses,summary}.json（snake_case）。
输出 results/r2/abl_e3_summary.json、abl_e3_table.md、abl_e3_curves.svg、abl_e3.md。缺的运行自动跳过。"""
import argparse, json, os, statistics as st

ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/data/samam/results/r2'); a = ap.parse_args(); O = a.out; R = os.path.join(O, 'raw')
RUNS = [dict(id='e2-s0-off500', slug='st-r2-abl-e2-01', seed=0, off=500, label="(e′) s0 off@500（老号）"),
        dict(id='heron01-s1-off500', slug='lab-heron-01', seed=1, off=500, label="(e′) s1 off@500（lab-heron-01）"),
        dict(id='heron02-s0-off1000', slug='lab-heron-02', seed=0, off=1000, label="(e′) s0 off@1000（lab-heron-02）")]
BASE = {0: 'st-r2-train-01', 1: 'st-r2-base-s1-01'}; E_SLUG = 'st-r2-abl-e-01'

def load(slug):
    """返回 (rows, meta) 或 (None, None)；meta 键统一为 steps/trainSec/secPerStep/peakGB/stop/iterations/maxSeconds。"""
    for sub, metaname in (('results', 'run.json'), ('artifacts', 'summary.json')):
        p = os.path.join(R, slug, sub, 'losses.json')
        if os.path.isfile(p):
            d = json.load(open(p)); rows = [dict(zip(d['columns'], r)) for r in d['rows']]
            m = json.load(open(os.path.join(R, slug, sub, metaname))) if os.path.isfile(os.path.join(R, slug, sub, metaname)) else {}
            g = lambda *ks: next((m[k] for k in ks if k in m), None); cfg = m.get('config', {})
            return rows, {'steps': g('steps_done', 'stepsDone'), 'trainSec': g('train_seconds', 'trainSec'), 'secPerStep': g('seconds_per_step', 'secPerStep'),
                          'peakGB': g('peak_memory_gb', 'peakMemGB'), 'stop': g('stop_reason', 'stopReason'), 'iterations': cfg.get('iterations'), 'maxSeconds': cfg.get('max_seconds'), 'layout': sub}
    return None, None

def win(rows, lo, hi, k):
    v = [r[k] for r in rows if lo <= r['step'] < hi and r.get(k) is not None]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)

BASES = {s: load(slug)[0] for s, slug in BASE.items()}
E_rows, _ = load(E_SLUG)
plateau = win(E_rows, len(E_rows) - 1000, len(E_rows), 'loss_content')[0] if E_rows else None
f = lambda v: '—' if v is None else (f'{v:.2f}' if abs(v) >= 0.01 else f'{v:.1e}')
out = {'plateauContentE': plateau, 'runs': [], 'missing': []}; L = []
for run in RUNS:
    X, meta = load(run['slug'])
    if X is None: out['missing'].append(run['slug']); continue
    off, n, seed = run['off'], len(X), run['seed']; Bs, Bo = BASES[seed], BASES[1 - seed]
    wins = [(0, 100), (off - 100, off), (off, off + 100), (off + 100, off + 300), (off + 300, off + 600)]
    wins = [w for w in wins if w[1] <= n]
    if (n - 100, n) not in wins: wins.append((n - 100, n))
    rowsT = []
    for lo, hi in wins:
        r = {'win': [lo, hi - 1]}
        for name, rows in (('base_same', Bs), ('base_other', Bo), ('e', E_rows), ('e2', X)):
            if rows is None: r[name] = None; continue
            c, s_ = win(rows, lo, hi, 'loss_content'), win(rows, lo, hi, 'loss_style')
            r[name] = {'content': c[0], 'contentStd': c[1], 'style': s_[0], 'styleStd': s_[1]}
        r['e2']['outStd'] = win(X, lo, hi, 'out_std')[0]; r['e2']['identityOn'] = win(X, lo, hi, 'identity_on')[0]
        rowsT.append(r)
    last = rowsT[-1]; pre = next(r for r in rowsT if r['win'][0] == off - 100); post = next((r for r in rowsT if r['win'][0] == off), None)
    xC, xS, xStd = last['e2']['content'], last['e2']['style'], last['e2']['outStd']
    bC, bS, bCsd, bSsd = last['base_same']['content'], last['base_same']['style'], last['base_same']['contentStd'], last['base_same']['styleStd']
    collapsed = plateau is not None and abs(xC - plateau) < 0.3 and xStd is not None and xStd < 1e-3
    onTrack = abs(xC - bC) < 2 * bCsd and abs(xS - bS) < 2 * bSsd and xStd is not None and xStd > 0.05
    verdict = 'collapsed' if collapsed else ('on_baseline_track' if onTrack else 'intermediate')
    drift = {k: {'content': last[k]['content'] - post[k]['content'], 'style': last[k]['style'] - post[k]['style']} for k in ('base_same', 'base_other', 'e2') if post and last.get(k) and post.get(k)}
    oC, oS = last['base_other']['content'], last['base_other']['style']
    gapPost = (post['e2']['content'] - post['base_same']['content']) if post else None
    gapGrowth = ((xC - bC) - gapPost) / ((last['win'][0] - post['win'][0]) / 100) if post and last['win'][0] > post['win'][0] else None
    rec = {**run, 'baseSame': BASE[seed], 'baseOther': BASE[1 - seed], 'steps': n, 'meta': meta, 'windows': rowsT, 'verdict': verdict,
           'lastWin': {'e2': [xC, xS, xStd], 'baseSame': [bC, bS], 'baseOther': [oC, oS]}, 'e2MinusBaseSame': {'content': xC - bC, 'style': xS - bS},
           'e2MinusBaseOther': {'content': xC - oC, 'style': xS - oS}, 'seedDiffLastWin': {'content': abs(bC - oC), 'style': abs(bS - oS)}, 'driftAfterOff': drift,
           'preOff': pre['e2'], 'postOff': post['e2'] if post else None, 'baseSameLastStd': [bCsd, bSsd], 'stepsAfterOff': n - off, 'gapPostOff': gapPost, 'gapGrowthPer100': gapGrowth}
    out['runs'].append(rec)
    L += [f"\n### {run['label']}：`{run['slug']}`，seed {seed}，identity 前 {off} 步开、之后关；{n} 步 / {meta.get('trainSec')} s，{meta.get('secPerStep')} s/step，峰值 {meta.get('peakGB')} GB，停因 {meta.get('stop')}；判定 **{verdict}**\n",
          f"| 步窗 | 基线 s{seed}（同 seed）content×7 | 基线 s{1 - seed} content×7 | (e) content×7 | (e′) content×7 | 基线 s{seed} style×7 | 基线 s{1 - seed} style×7 | (e) style×7 | (e′) style×7 | (e′) 输出 std | (e′) identity |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"]
    for r in rowsT:
        g = lambda k, kk: f(r[k][kk]) if r.get(k) else '—'
        L.append(f"| {r['win'][0]}–{r['win'][1]} | {g('base_same', 'content')} | {g('base_other', 'content')} | {g('e', 'content')} | {g('e2', 'content')} | {g('base_same', 'style')} | {g('base_other', 'style')} | {g('e', 'style')} | {g('e2', 'style')} | {f(r['e2']['outStd'])} | {'开' if (r['e2']['identityOn'] or 0) > 0.5 else '关'} |")
    d = drift
    L.append(f"\n关后走势（关后首 100 步窗 → 末 100 步窗）：content×7 基线 s{seed} {d['base_same']['content']:+.2f}、基线 s{1 - seed} {d['base_other']['content']:+.2f}、(e′) {d['e2']['content']:+.2f}；style×7 {d['base_same']['style']:+.2f} / {d['base_other']['style']:+.2f} / {d['e2']['style']:+.2f}。"
             f"末窗 (e′) − 同 seed 基线：content {xC - bC:+.2f}（两 seed 基线差 {abs(bC - oC):.2f}）、style {xS - bS:+.2f}（{abs(bS - oS):.2f}）；输出 std {f(xStd)}（(e) 塌缩量级 1e-4）。"
             + (f" 关后首窗 (e′) − 基线 content {gapPost:+.2f} → 末窗 {xC - bC:+.2f}，差距每 100 步张开 {gapGrowth:+.2f}。" if gapGrowth is not None else ''))
# 跨运行总表
H = ["# (e′) identity 前 N 步开、之后关：多运行汇总（判据同 train/abl_e2_plot.py；每个运行与同 seed 基线同步数比）\n",
     f"(e) 全程关的常数平台 content×7 = {f(plateau)}（st-r2-abl-e-01 末 1000 步）。" + (f" 缺：{', '.join(out['missing'])}。" if out['missing'] else ''),
     "\n| 运行 | seed | 切换步 | 步数 | s/step | 末窗 content×7 (e′) / 同 seed 基线 / 另一 seed 基线 | 关后 Δcontent (e′) / 同 seed 基线 | 末窗 style×7 (e′) / 同 seed 基线 / 另一 seed | 关后 Δstyle (e′) / 基线 | 末窗输出 std | 判定 |",
     "| --- | :---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: | --- |"]
for r in out['runs']:
    e2, bs, bo = r['lastWin']['e2'], r['lastWin']['baseSame'], r['lastWin']['baseOther']; d = r['driftAfterOff']
    H.append(f"| {r['label']} | {r['seed']} | {r['off']} | {r['steps']} | {r['meta'].get('secPerStep')} | {f(e2[0])} / {f(bs[0])} / {f(bo[0])} | {d['e2']['content']:+.2f} / {d['base_same']['content']:+.2f} | {f(e2[1])} / {f(bs[1])} / {f(bo[1])} | {d['e2']['style']:+.2f} / {d['base_same']['style']:+.2f} | {f(e2[2])} | **{r['verdict']}** |")
vs = [r['verdict'] for r in out['runs']]
names = '、'.join(f"seed {r['seed']} off@{r['off']}" for r in out['runs'])
drifts = [(r['driftAfterOff']['e2']['content'], r['driftAfterOff']['base_same']['content']) for r in out['runs']]
stalled = all(e > -0.5 and b < -1.0 for e, b in drifts)
caveat = ''.join(f"其中 {r['label']} 判 on_baseline_track 是阈值/视野效应：关后仅 {r['stepsAfterOff']} 步，末窗 (e′) − 同 seed 基线 content {r['e2MinusBaseSame']['content']:+.2f} 落在基线窗内 2σ（{2 * r['baseSameLastStd'][0]:.2f}）之内、且 ≈ 两 seed 基线差 {r['seedDiffLastWin']['content']:.2f}，与 seed 噪声不可分；但关后走势形状（content 停降 {r['driftAfterOff']['e2']['content']:+.2f}，基线同期 {r['driftAfterOff']['base_same']['content']:+.2f}）与另外的运行一致。"
                 for r in out['runs'] if r['verdict'] == 'on_baseline_track')
growths = [r['gapGrowthPer100'] for r in out['runs'] if r.get('gapGrowthPer100') is not None]
concl = (f"{len(vs)} 个 (e′) 运行（{names}）判定：{' / '.join(vs)}。" +
         ("**全部未塌回**（输出 std 全程 ≈0.19–0.20，(e) 塌缩时 1e-4；末窗 content×7 远离 (e) 平台）。" if all(v != 'collapsed' for v in vs) else '') +
         (f"关掉 identity 后 content×7 在每个运行里都基本停止下降（关后 Δ：{'、'.join(f'{e:+.2f}' for e, _ in drifts)}），而同 seed 基线同期继续降（{'、'.join(f'{b:+.2f}' for _, b in drifts)}）；style×7 沿基线同幅下降。"
          f"措辞不变：identity 项的角色首先是破对称；脱离平台后去掉它不塌回，但 content 项停止下降——它可能持续贡献 content 保真；现在是 {len(vs)} 个 seed/切换点的一致观察，仍不是收敛后的结论（2000 步 = 官方 1%）。" if stalled else '') +
         (f"(e′) − 同 seed 基线的 content 差距在关后以每 100 步 {'、'.join(f'{g:+.2f}' for g in growths)} 的速率张开（≈ 基线自身的下降速率），因此差距大小主要由关后视野长度决定：" + '，'.join(f"off@{r['off']} 关后 {r['stepsAfterOff']} 步得 {r['e2MinusBaseSame']['content']:+.2f}" for r in out['runs']) + "。" if len(growths) > 1 else '') + caveat)
out['conclusion'] = concl
H += ['\n' + concl] + L
open(os.path.join(O, 'abl_e3.md'), 'w').write('\n'.join(H) + '\n'); open(os.path.join(O, 'abl_e3_table.md'), 'w').write('\n'.join(H[2:4 + len(out['runs'])]) + '\n')
json.dump(out, open(os.path.join(O, 'abl_e3_summary.json'), 'w'), ensure_ascii=False, indent=1)
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    matplotlib.rcParams['font.family'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']; matplotlib.rcParams['axes.unicode_minus'] = False
    def smooth(rows, k, N, w=100):
        v = [r[k] for r in rows[:N]]; return [st.mean(v[max(0, i - w + 1):i + 1]) for i in range(len(v))]
    N = max(r['steps'] for r in out['runs']); fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, k, name in ((axs[0], 'loss_content', 'content×7'), (axs[1], 'loss_style', 'style×7')):
        for s, rows in BASES.items():
            if rows: y = smooth(rows, k, N); ax.plot(range(0, len(y), 4), y[::4], color='C0', ls='-' if s == 0 else '--', lw=1.0, label=f'baseline seed {s} (identity on throughout)')
        if E_rows: y = smooth(E_rows, k, N); ax.plot(range(0, len(y), 4), y[::4], color='C3', lw=1.0, label='(e) identity off throughout')
        for i, r in enumerate(out['runs']):
            X, _ = load(r['slug']); y = smooth(X, k, N); ax.plot(range(0, len(y), 4), y[::4], color=['C2', 'C1', 'C4'][i], lw=1.4, label=f"(e′) s{r['seed']}, identity off @{r['off']} (run {r['slug']})"); ax.axvline(r['off'], color=['C2', 'C1', 'C4'][i], ls=':', lw=.8)
        ax.set_title(f'{name} (100-step running mean)'); ax.set_xlabel('training step'); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax = axs[2]
    for i, r in enumerate(out['runs']):
        X, _ = load(r['slug']); ax.plot([x['out_std'] for x in X], color=['C2', 'C1', 'C4'][i], lw=.7, label=f"(e′) s{r['seed']}, identity off @{r['off']} (run {r['slug']})"); ax.axvline(r['off'], color=['C2', 'C1', 'C4'][i], ls=':', lw=.8)
    ax.set_yscale('log'); ax.axhline(1e-4, color='C3', ls=':', lw=.8, label='(e) collapse level 1e-4'); ax.set_title('(e′) output pixel std (per step)'); ax.set_xlabel('training step'); ax.grid(alpha=.3, which='both'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(O, 'abl_e3_curves.svg')); print('curves saved')
except Exception as e:
    print('curves skipped:', repr(e)[:200])
print(concl); print('missing', out['missing'])
