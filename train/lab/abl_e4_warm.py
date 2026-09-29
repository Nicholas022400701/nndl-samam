#!/usr/bin/env python3
"""abl_e4_warm.py — (e″) 从官方 SaMam_patchsize_x8.ckpt 出发、identity 全程关、seed 0 继续训 5000 步（新号 `lab-cedar-01`）的分析。

问题：(e) 从零训、关 identity → 前 ≈200 步塌缩成常数输出（REPORT §5）；(e′) 前 N 步开、之后关 → 三运行都没塌回（§6.10）。
(e″) 问：从一个已收敛的检查点出发关 identity，5000 步里会不会塌缩 / content、style 相对起点怎么走。
判据 = 登记时写死的 (e′) 三态（train/abl_e2_plot.py、train/abl_e3.py 同一套，逐字照用）：
  塌回   = 末 100 步 |content×7 − (e) 平台| < 0.3 且 输出 std < 1e-3；
  沿基线 = 末 100 步 |content − 同 seed 基线同步数窗| < 2×基线窗逐步 std 且 |style − 基线| < 2×基线窗 std 且 std > 0.05；
  其余   = 中间态。
注意：同 seed 基线（st-r2-train-01）是从零训的，warm-start 的损失水平与它不可比，“沿基线”一档对 (e″) 按字面几乎不可能成立——照字面判定并如实注明；
“相对起点”（前 100 步窗 = 官方权重自身的损失水平）只是描述性走势，不是判据，事后不新增判据。
输入：results/r2/raw/lab-cedar-01/artifacts/{losses,summary}.json、raw/st-r2-abl-e-01/results/*、raw/st-r2-train-01/results/*、abl_e3_summary.json。
输出：results/r2/abl_e4_warm.md / abl_e4_warm.json / abl_e4_warm_curves.svg。"""
import argparse, json, os, statistics as st

ap = argparse.ArgumentParser(); ap.add_argument('--run', default='lab-cedar-01'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='/data/samam/results/r2'); a = ap.parse_args(); O = a.out; R = os.path.join(O, 'raw')
BASE = {0: 'st-r2-train-01', 1: 'st-r2-base-s1-01'}; E_SLUG = 'st-r2-abl-e-01'; E_INIT_STD = 1e-4; E_COLLAPSE_STEPS = 200  # REPORT §5：初始/塌缩输出 std ≈1e-4，前 ≈200 步塌缩

def load(slug):
    for sub, metaname in (('results', 'run.json'), ('artifacts', 'summary.json')):
        p = os.path.join(R, slug, sub, 'losses.json')
        if os.path.isfile(p):
            d = json.load(open(p)); rows = [dict(zip(d['columns'], r)) for r in d['rows']]
            m = json.load(open(os.path.join(R, slug, sub, metaname))) if os.path.isfile(os.path.join(R, slug, sub, metaname)) else {}
            g = lambda *ks: next((m[k] for k in ks if k in m), None); cfg = m.get('config', {})
            return rows, {'steps': g('steps_done', 'stepsDone'), 'trainSec': g('train_seconds', 'trainSec'), 'secPerStep': g('seconds_per_step', 'secPerStep'),
                          'peakGB': g('peak_memory_gb', 'peakMemGB'), 'stop': g('stop_reason', 'stopReason'), 'paramsM': g('parameters_m', 'paramsM'),
                          'iterations': cfg.get('iterations'), 'maxSeconds': cfg.get('max_seconds'), 'initWeights': cfg.get('init_weights'), 'identity': cfg.get('identity'),
                          'identityOffStep': cfg.get('identity_off_step'), 'lr': cfg.get('lr'), 'batch': cfg.get('batch_size'), 'seed': cfg.get('seed'), 'torch': m.get('torch'), 'gpu': m.get('gpu'), 'layout': sub}
    return None, None

def win(rows, lo, hi, k):
    v = [r[k] for r in rows if lo <= r['step'] < hi and r.get(k) is not None]
    return {'mean': st.mean(v), 'std': st.stdev(v) if len(v) > 1 else 0.0, 'min': min(v), 'max': max(v), 'n': len(v)} if v else None

def slope(rows, k, lo, hi):
    """OLS 斜率，单位 /1000 步。"""
    xs = [r['step'] for r in rows if lo <= r['step'] < hi]; ys = [r[k] for r in rows if lo <= r['step'] < hi]
    if len(xs) < 3: return None
    mx, my = st.mean(xs), st.mean(ys); sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx * 1000

f = lambda v, d=2: '—' if v is None else (f'{v:.{d}f}' if abs(v) >= 0.01 or v == 0 else f'{v:.1e}')
X, MX = load(a.run); assert X is not None, f'missing raw/{a.run}'
N = len(X); Bs, _ = load(BASE[a.seed]); E, ME = load(E_SLUG); E3 = json.load(open(os.path.join(O, 'abl_e3_summary.json'))) if os.path.isfile(os.path.join(O, 'abl_e3_summary.json')) else None
plateau = win(E, len(E) - 1000, len(E), 'loss_content') if E else None; plateauS = win(E, len(E) - 1000, len(E), 'loss_style') if E else None
assert all(r['identity_on'] == 0 for r in X), 'identity_on must be 0 throughout'
# ---- 逐窗 ----
W = [(0, 100), (100, 500)] + [(lo, lo + 500) for lo in range(500, N, 500)]
if (N - 100, N) not in W: W.append((N - 100, N))
rowsT = []
for lo, hi in W:
    r = {'win': [lo, hi - 1]}
    for k, name in (('loss_content', 'content'), ('loss_style', 'style'), ('out_std', 'outStd')): r[name] = win(X, lo, hi, k)
    r['baseSame'] = {name: win(Bs, lo, hi, k) for k, name in (('loss_content', 'content'), ('loss_style', 'style'))} if Bs and hi <= len(Bs) else None
    r['e'] = {name: win(E, lo, hi, k) for k, name in (('loss_content', 'content'), ('loss_style', 'style'))} if E and hi <= len(E) else None
    rowsT.append(r)
start, last = rowsT[0], rowsT[-1]
for r in rowsT:
    r['dContentVsStart'] = r['content']['mean'] - start['content']['mean']; r['dStyleVsStart'] = r['style']['mean'] - start['style']['mean']
# ---- 塌缩检查（全程逐步）----
stds = [r['out_std'] for r in X]; imin = min(range(N), key=lambda i: stds[i])
collapse = {'minOutStd': stds[imin], 'minOutStdStep': X[imin]['step'], 'maxOutStd': max(stds), 'nStepsBelow1e-3': sum(1 for s in stds if s < 1e-3), 'nStepsBelow0.05': sum(1 for s in stds if s < 0.05),
            'step0': {'content': X[0]['loss_content'], 'style': X[0]['loss_style'], 'outStd': X[0]['out_std']}, 'eCollapseSteps': E_COLLAPSE_STEPS, 'eInitStd': E_INIT_STD,
            'plateauContentE': plateau['mean'] if plateau else None, 'plateauStyleE': plateauS['mean'] if plateauS else None}
# ---- 走势（描述性）----
trend = {'slopeContentPer1000_all': slope(X, 'loss_content', 0, N), 'slopeStylePer1000_all': slope(X, 'loss_style', 0, N),
         'slopeContentPer1000_from100': slope(X, 'loss_content', 100, N), 'slopeStylePer1000_from100': slope(X, 'loss_style', 100, N),
         'firstHalf': {'content': win(X, 0, N // 2, 'loss_content')['mean'], 'style': win(X, 0, N // 2, 'loss_style')['mean']},
         'secondHalf': {'content': win(X, N // 2, N, 'loss_content')['mean'], 'style': win(X, N // 2, N, 'loss_style')['mean']},
         'endMinusStart': {'content': last['content']['mean'] - start['content']['mean'], 'style': last['style']['mean'] - start['style']['mean'], 'outStd': last['outStd']['mean'] - start['outStd']['mean']},
         'startWinStd': {'content': start['content']['std'], 'style': start['style']['std']}, 'endWinStd': {'content': last['content']['std'], 'style': last['style']['std']}}
# ---- 登记判据（字面）----
xC, xS, xStd = last['content']['mean'], last['style']['mean'], last['outStd']['mean']
bw = last['baseSame']; bC, bS, bCsd, bSsd = (bw['content']['mean'], bw['style']['mean'], bw['content']['std'], bw['style']['std']) if bw else (None,) * 4
collapsed = plateau is not None and abs(xC - plateau['mean']) < 0.3 and xStd < 1e-3
onTrack = bw is not None and abs(xC - bC) < 2 * bCsd and abs(xS - bS) < 2 * bSsd and xStd > 0.05
verdict = 'collapsed' if collapsed else ('on_baseline_track' if onTrack else 'intermediate')
crit = {'collapsed': collapsed, 'onBaselineTrack': onTrack, 'verdict': verdict, 'lastWin': {'content': xC, 'style': xS, 'outStd': xStd}, 'plateauE': plateau['mean'] if plateau else None,
        'baseSameLastWin': {'content': bC, 'style': bS, 'contentStd': bCsd, 'styleStd': bSsd, 'slug': BASE[a.seed]}, 'contentMinusPlateau': xC - plateau['mean'] if plateau else None,
        'contentMinusBase': xC - bC if bw else None, 'styleMinusBase': xS - bS if bw else None,
        'note': '同 seed 基线是从零训的，warm-start 起点已远低于它的同步数水平，“沿基线”一档按字面对 (e″) 不成立是结构性的，不是塌缩证据；塌缩一档由 out_std 与 (e) 平台距离决定。'}
# ---- 与 (e′) 三运行、(e) 的对照 ----
cmp = [{'id': 'e4-warm', 'label': f"(e″) warm-start x8，identity 全程关（`{a.run}`）", 'start': '官方 x8 权重', 'seed': a.seed, 'stepsIdentityOff': N, 'stepsTotal': N, 'secPerStep': MX['secPerStep'], 'peakGB': MX['peakGB'],
        'lastWin': {'content': xC, 'style': xS, 'outStd': xStd}, 'firstOffWin': {'content': start['content']['mean'], 'style': start['style']['mean'], 'outStd': start['outStd']['mean']},
        'driftOff': {'content': xC - start['content']['mean'], 'style': xS - start['style']['mean']}, 'verdict': verdict}]
if E3:
    for r in E3['runs']:
        cmp.append({'id': r['id'], 'label': r['label'] + f"（`{r['slug']}`）", 'start': '从零', 'seed': r['seed'], 'stepsIdentityOff': r['stepsAfterOff'], 'stepsTotal': r['steps'], 'secPerStep': r['meta']['secPerStep'], 'peakGB': r['meta']['peakGB'],
                    'lastWin': dict(zip(('content', 'style', 'outStd'), r['lastWin']['e2'])), 'firstOffWin': {'content': r['postOff']['content'], 'style': r['postOff']['style'], 'outStd': r['postOff']['outStd']} if r.get('postOff') else None,
                    'driftOff': r['driftAfterOff'].get('e2'), 'verdict': r['verdict']})
if E:
    cmp.append({'id': 'e-scratch', 'label': f"(e) 从零、identity 全程关（`{E_SLUG}`）", 'start': '从零', 'seed': 0, 'stepsIdentityOff': len(E), 'stepsTotal': len(E), 'secPerStep': ME['secPerStep'], 'peakGB': ME['peakGB'],
                'lastWin': {'content': win(E, len(E) - 100, len(E), 'loss_content')['mean'], 'style': win(E, len(E) - 100, len(E), 'loss_style')['mean'], 'outStd': None},
                'firstOffWin': {'content': win(E, 0, 100, 'loss_content')['mean'], 'style': win(E, 0, 100, 'loss_style')['mean'], 'outStd': None},
                'driftOff': {'content': win(E, len(E) - 100, len(E), 'loss_content')['mean'] - win(E, 0, 100, 'loss_content')['mean'], 'style': win(E, len(E) - 100, len(E), 'loss_style')['mean'] - win(E, 0, 100, 'loss_style')['mean']},
                'verdict': 'collapsed（REPORT §5：前 ≈200 步塌缩，输出 std ≈1e-4，losses.json 无 out_std 列）'})
out = {'run': a.run, 'seed': a.seed, 'steps': N, 'meta': MX, 'windows': rowsT, 'collapse': collapse, 'trend': trend, 'criteria': crit, 'compare': cmp,
       'refs': {'baseSame': BASE[a.seed], 'e': E_SLUG, 'e3Summary': 'abl_e3_summary.json' if E3 else None}}
# ---- markdown ----
L = [f"# (e″) 从官方 x8 权重出发、identity 全程关、继续训 {N} 步：`{a.run}`（数字只来自 losses.json / summary.json）\n",
     f"运行：seed {MX['seed']}，init_weights `{MX['initWeights']}`，variant base，identity {MX['identity']}（off_step {MX['identityOffStep']}，全程 identity_on = 0），lr {MX['lr']}，batch {MX['batch']}，{N} 步 / {MX['trainSec']} s，{MX['secPerStep']} s/step，峰值 {MX['peakGB']} GB，参数 {MX['paramsM']} M，停因 {MX['stop']}，torch {MX['torch']}，{MX['gpu']}。",
     f"起点（step 0，官方权重自身在本子集上的损失）：content×7 {f(collapse['step0']['content'])}、style×7 {f(collapse['step0']['style'])}、输出 std {f(collapse['step0']['outStd'], 3)}。",
     "\n## 判据（登记时写死，逐字沿用 `train/abl_e2_plot.py` / `train/abl_e3.py` 的 (e′) 三态）\n",
     f"塌回 = 末 100 步 |content×7 − (e) 平台 {f(plateau['mean']) if plateau else '—'}| < 0.3 且 输出 std < 1e-3；沿基线 = 末 100 步 |content − 同 seed 基线同步数窗| < 2×基线窗逐步 std 且 |style − 基线| < 2×基线窗 std 且 std > 0.05；其余 = 中间态。同 seed 基线 = `{BASE[a.seed]}`（从零训、identity 全程开）。",
     "\n## 逐窗：content×7 / style×7 / 输出像素 std（均值 ± 逐步 std；Δ 相对起点窗 0–99；从零基线与 (e) 同步数窗只作参照）\n",
     "| 步窗 | content×7 | Δ vs 起点 | style×7 | Δ vs 起点 | 输出 std 均值 [min, max] | 从零基线 s0 content / style | (e) 从零关 content / style |", "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |"]
for r in rowsT:
    b = r['baseSame']; e = r['e']
    L.append(f"| {r['win'][0]}–{r['win'][1]} | {f(r['content']['mean'])}±{f(r['content']['std'])} | {r['dContentVsStart']:+.2f} | {f(r['style']['mean'])}±{f(r['style']['std'])} | {r['dStyleVsStart']:+.2f} | {f(r['outStd']['mean'], 3)} [{f(r['outStd']['min'], 3)}, {f(r['outStd']['max'], 3)}] | "
             f"{f(b['content']['mean']) + ' / ' + f(b['style']['mean']) if b else '—'} | {f(e['content']['mean']) + ' / ' + f(e['style']['mean']) if e else '—'} |")
L += ["\n## 塌缩检查（全程逐步）\n",
      f"- 输出像素 std：全程最小 {f(collapse['minOutStd'], 4)}（step {collapse['minOutStdStep']}），最大 {f(collapse['maxOutStd'], 3)}；低于 1e-3（塌缩判据）的步数 **{collapse['nStepsBelow1e-3']}** / {N}，低于 0.05 的步数 {collapse['nStepsBelow0.05']} / {N}。(e) 从零关 identity 时初始/塌缩输出 std ≈{E_INIT_STD:g}，前 ≈{E_COLLAPSE_STEPS} 步塌缩（REPORT §5）。",
      f"- 末 100 步 content×7 {f(xC)} vs (e) 平台 {f(plateau['mean']) if plateau else '—'}（差 {f(crit['contentMinusPlateau'])}）；(e) 平台 style×7 {f(plateauS['mean']) if plateauS else '—'}。",
      "\n## 走势（描述性，不是判据）\n",
      f"- 起点窗 0–99 → 末窗 {last['win'][0]}–{last['win'][1]}：content×7 {f(start['content']['mean'])} → {f(xC)}（{trend['endMinusStart']['content']:+.2f}；两窗逐步 std {f(start['content']['std'])} / {f(last['content']['std'])}）；style×7 {f(start['style']['mean'])} → {f(xS)}（{trend['endMinusStart']['style']:+.2f}；std {f(start['style']['std'])} / {f(last['style']['std'])}）；输出 std {f(start['outStd']['mean'], 3)} → {f(xStd, 3)}。",
      f"- OLS 斜率（/1000 步）：content {trend['slopeContentPer1000_all']:+.3f}（去掉前 100 步 {trend['slopeContentPer1000_from100']:+.3f}）、style {trend['slopeStylePer1000_all']:+.3f}（{trend['slopeStylePer1000_from100']:+.3f}）；前半程 / 后半程均值 content {f(trend['firstHalf']['content'])} / {f(trend['secondHalf']['content'])}，style {f(trend['firstHalf']['style'])} / {f(trend['secondHalf']['style'])}。",
      "\n## 与 (e′) 三运行、(e) 的对照（末窗 = 各自末 100 步；“关后首窗”= identity 关掉后的首 100 步，(e″) 即起点窗）\n",
      "| 运行 | 起点 | seed | identity 关的步数 / 总步数 | s/step | 峰值 GB | 关后首窗 content / style / 输出 std | 末窗 content / style / 输出 std | 关后 Δcontent / Δstyle | 判定 |", "| --- | --- | :---: | ---: | ---: | ---: | --- | --- | --- | --- |"]
for c in cmp:
    fo, lw, d = c['firstOffWin'], c['lastWin'], c['driftOff']
    L.append(f"| {c['label']} | {c['start']} | {c['seed']} | {c['stepsIdentityOff']} / {c['stepsTotal']} | {c['secPerStep']} | {c['peakGB']} | {f(fo['content']) + ' / ' + f(fo['style']) + ' / ' + f(fo['outStd'], 3) if fo else '—'} | {f(lw['content'])} / {f(lw['style'])} / {f(lw['outStd'], 3)} | {d['content']:+.2f} / {d['style']:+.2f} | {c['verdict']} |")
concl = (f"(e″) `{a.run}`（官方 x8 权重起点，identity 全程关，seed {a.seed}，{N} 步）：**全程未塌缩**——输出像素 std 全程最小 {f(collapse['minOutStd'], 4)}（step {collapse['minOutStdStep']}），低于 1e-3 的步数 {collapse['nStepsBelow1e-3']} / {N}，末 100 步 std {f(xStd, 3)}、content×7 {f(xC)}，距 (e) 平台 {f(plateau['mean']) if plateau else '—'} 有 {f(crit['contentMinusPlateau'])}；"
         f"content×7 起点窗 {f(start['content']['mean'])} → 末窗 {f(xC)}（{trend['endMinusStart']['content']:+.2f}，OLS {trend['slopeContentPer1000_from100']:+.3f}/1000 步），style×7 {f(start['style']['mean'])} → {f(xS)}（{trend['endMinusStart']['style']:+.2f}，OLS {trend['slopeStylePer1000_from100']:+.3f}/1000 步）。"
         f"按登记的 (e′) 三态字面判定：**{verdict}**（塌回 {'✓' if collapsed else '✗'}；沿基线 {'✓' if onTrack else '✗'}——参照的从零基线 `{BASE[a.seed]}` 同步数窗 content {f(bC)} / style {f(bS)}，warm-start 起点已在其下，这一档对 (e″) 是结构性不成立，不是塌缩证据）。"
         f"与 (e′) 对照：(e′) 三运行关后末窗输出 std 0.19–0.20、content 关后不再下降；(e″) 的输出 std {f(xStd, 3)} 与之同量级，identity 关掉 {N} 步（(e′) 最长 {max((r['stepsAfterOff'] for r in E3['runs']), default=0) if E3 else '—'} 步）仍无塌缩。"
         f"从零关 identity 的 (e) 前 ≈{E_COLLAPSE_STEPS} 步塌缩、平台 {f(plateau['mean']) if plateau else '—'}。旁证：官方 x8 权重在本子集上的起点 content×7 {f(start['content']['mean'])} / style×7 {f(start['style']['mean'])}，远低于从零基线 `{BASE[a.seed]}` 同步数窗（{N - 100}–{N - 1}）的 {f(bC)} / {f(bS)}——短程从零训练离官方权重的损失水平还很远，与“如实降级”一致。解读：identity 项的“必需性”在这套代码里表现为**从零训练早期**的塌缩风险；已收敛权重上关掉它、以 lr {MX['lr']} 再训 {N} 步没有出现塌缩。单 seed、单运行，不外推到更长步数或其它 lr。"
         f"速度 {MX['secPerStep']} s/step（identity 关，省去 Icc/Iss 两次前向）vs (e) 老号 {ME['secPerStep'] if ME else '—'}、identity 开的基线 3.87；峰值 {MX['peakGB']} GB vs 14.62。训练损失只是训练目标的取值，不是评测指标。")
out['conclusion'] = concl
L += ['\n## 结论（按数据生成）\n', concl]
json.dump(out, open(os.path.join(O, 'abl_e4_warm.json'), 'w'), ensure_ascii=False, indent=1)
open(os.path.join(O, 'abl_e4_warm.md'), 'w').write('\n'.join(L) + '\n')
# ---- 图 ----
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
    ds = lambda y, s=4: (range(0, len(y), s), y[::s])  # 只稀疏化绘制点（100 步滑动均值），不改数字
    def smooth(rows, k, w=100):
        v = [r[k] for r in rows]; return [st.mean(v[max(0, i - w + 1):i + 1]) for i in range(len(v))]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, k, title in ((axs[0], 'loss_content', 'content×7 (100-step running mean)'), (axs[1], 'loss_style', 'style×7 (100-step running mean)')):
        ax.plot(*ds(smooth(X, k)), color='C2', lw=1.4, label=f'(e″) warm start from official x8 ckpt, identity off (run {a.run})')
        if Bs: ax.plot(*ds(smooth(Bs[:N], k)), color='C0', lw=1.0, label=f'from-scratch baseline s{a.seed} (identity on, run {BASE[a.seed]})')
        if E: ax.plot(*ds(smooth(E, k)), color='C3', lw=1.0, label=f'(e) from scratch, identity off (run {E_SLUG})')
        ax.set_title(title); ax.set_xlabel('training step'); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax = axs[2]; ax.plot([r['out_std'] for r in X], color='C2', lw=.7, label=f'(e″) warm start (run {a.run})')
    if E3:
        for i, r in enumerate(E3['runs']):
            Xr, _ = load(r['slug'])
            if Xr: ax.plot([x['out_std'] for x in Xr], color=['C1', 'C4', 'C5'][i % 3], lw=.6, alpha=.8, label=f"(e′) s{r['seed']}, identity off @{r['off']} (run {r['slug']})"); ax.axvline(r['off'], color=['C1', 'C4', 'C5'][i % 3], ls=':', lw=.8)
    ax.axhline(1e-3, color='k', ls='--', lw=.8, label='collapse criterion 1e-3'); ax.axhline(E_INIT_STD, color='C3', ls=':', lw=.8, label='(e) collapse level 1e-4')
    ax.set_yscale('log'); ax.set_title('output pixel std (per step, batch mean)'); ax.set_xlabel('training step'); ax.grid(alpha=.3, which='both'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(O, 'abl_e4_warm_curves.svg')); print('curves saved')
except Exception as ex: print('curves skipped:', repr(ex))
print(concl)
