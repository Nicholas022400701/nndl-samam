#!/usr/bin/env python3
"""abl_train_compare.py — 新号消融的训练曲线对照（数字只来自 raw/<slug>/{artifacts|results}/{losses,summary|run}.json）。

用法：python3 train/lab/abl_train_compare.py --run lab-maple-02 --tag b --label "(b) 去 LoE（noloe）" --seed 0
参照（同步数窗口均值 ± 逐步 std）：
  同 seed 基线   st-r2-train-01（老号 seed 0，identity 全程开，取前 2000 步）；
  其它 seed 基线 st-r2-base-s1-01（老号 seed 1）、lab-otter-01（新号 seed 2）→ 三 seed 极差 = 基线 seed 噪声尺度；
  同号同 seed    lab-heron-02（identity 前 1000 步开，0–999 步等价于新号 seed 0 基线，之后不再可比）；
  已知效应尺度   (c) SAIN→IN 三 seed（st-r2-abl-c-01 s0、st-r2-abl-c-s1-01 s1、lab-otter-02 s2），只作量级参照。
判据（与 seed_pair3.py 训练损失部分同源）：末窗 Δ = 运行 − 同 seed 基线；|Δ| > 基线三 seed 极差 且 运行落在基线三 seed 区间之外 → “超出 seed 噪声”。
输出 results/r2/abl_<tag>_train.md / abl_<tag>_train.json / abl_<tag>_train_curves.svg。缺的参照自动跳过。"""
import argparse, json, os, statistics as st

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True); ap.add_argument('--tag', required=True); ap.add_argument('--label', required=True)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=2000)
ap.add_argument('--out', default='/data/samam/results/r2')
a = ap.parse_args(); O = a.out; R = os.path.join(O, 'raw')
BASE = {0: 'st-r2-train-01', 1: 'st-r2-base-s1-01', 2: 'lab-otter-01'}
SAME_ACCOUNT = {0: ('lab-heron-02', 1000)}  # (slug, 可比步数上限)
CONTEXT = [('(c) SAIN→IN s0', 'st-r2-abl-c-01'), ('(c) SAIN→IN s1', 'st-r2-abl-c-s1-01'), ('(c) SAIN→IN s2', 'lab-otter-02')]
LOSS = [('loss_content', 'content×7'), ('loss_style', 'style×7'), ('id_loss1', 'id1×70'), ('id_loss2', 'id2×1')]
WINS = [(0, 100), (400, 500), (900, 1000), (1400, 1500), (a.steps - 200, a.steps)]


def load(slug):
    """返回 (rows, meta)；meta 键统一 steps/trainSec/secPerStep/peakGB/paramsM/torch/gpu/stop/variant/identity。"""
    for sub, metaname in (('artifacts', 'summary.json'), ('results', 'run.json')):
        p = os.path.join(R, slug, sub, 'losses.json')
        if os.path.isfile(p):
            d = json.load(open(p)); rows = [dict(zip(d['columns'], r)) for r in d['rows']]
            mp = os.path.join(R, slug, sub, metaname); m = json.load(open(mp)) if os.path.isfile(mp) else {}
            g = lambda *ks: next((m[k] for k in ks if k in m), None); cfg = m.get('config', {}); mo = m.get('model', {})
            return rows, {'slug': slug, 'layout': sub, 'steps': g('steps_done', 'stepsDone'), 'trainSec': g('train_seconds', 'trainSec'),
                          'secPerStep': g('seconds_per_step', 'secPerStep'), 'peakGB': g('peak_memory_gb', 'peakMemGB'), 'paramsM': g('parameters_m', 'paramsM'),
                          'torch': g('torch'), 'gpu': g('gpu'), 'stop': g('stop_reason', 'stopReason'),
                          'variant': cfg.get('variant') or mo.get('variant') or 'base', 'identity': cfg.get('identity', mo.get('identity')),
                          'identityOffStep': cfg.get('identity_off_step', mo.get('identity_off_step'))}
    return None, None


def win(rows, lo, hi, k):
    v = [r[k] for r in rows if lo <= r['step'] < hi and r.get(k) is not None]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else (None, None, 0)


f2 = lambda w: '—' if w is None or w[0] is None else f'{w[0]:.2f}±{w[1]:.2f}'
f1 = lambda v, d=2: '—' if v is None else f'{v:+.{d}f}'
X, MX = load(a.run)
if X is None: raise SystemExit(f'missing raw/{a.run}')
N = min(len(X), a.steps); X = X[:N]
REF = {}
for s, slug in BASE.items():
    rows, m = load(slug)
    if rows: REF[f'base_s{s}'] = {'label': f'基线 s{s}' + ('（新号）' if slug.startswith('lab-') else '（老号）'), 'rows': rows[:a.steps], 'meta': m, 'limit': a.steps}
if a.seed in SAME_ACCOUNT:
    slug, lim = SAME_ACCOUNT[a.seed]; rows, m = load(slug)
    if rows: REF['same_account'] = {'label': f'{slug}（新号 s{a.seed}，identity 开至 {lim} 步）', 'rows': rows[:lim], 'meta': m, 'limit': lim}
CTX = {}
for label, slug in CONTEXT:
    rows, m = load(slug)
    if rows: CTX[slug] = {'label': label, 'rows': rows[:a.steps], 'meta': m}

out = {'run': a.run, 'label': a.label, 'seed': a.seed, 'steps': N, 'meta': MX, 'refs': {k: v['meta'] for k, v in REF.items()}, 'context': {k: v['meta'] for k, v in CTX.items()},
       'windows': [], 'endWindow': {}, 'verdict': {}}
L = [f"# {a.label}：`{a.run}` 训练曲线对照（同步数窗口；数字只来自 losses.json / summary.json）\n",
     f"运行：seed {a.seed}，variant `{MX['variant']}`，identity {MX['identity']}（off_step {MX['identityOffStep']}），{MX['steps']} 步 / {MX['trainSec']} s，{MX['secPerStep']} s/step，峰值 {MX['peakGB']} GB，参数 {MX['paramsM']} M，停因 {MX['stop']}，torch {MX['torch']}，{MX['gpu']}。\n",
     "## 运行事实\n", "| 运行 | seed | variant | 步数 | s/step | 峰值 GB | 参数 M | 停因 | 账号/布局 |", "| --- | :---: | --- | ---: | ---: | ---: | ---: | --- | --- |"]
facts = [(a.label, a.seed, MX)] + [(v['label'], int(k[-1]) if k.startswith('base_s') else a.seed, v['meta']) for k, v in REF.items()] + [(v['label'], None, v['meta']) for v in CTX.values()]
for label, s, m in facts:
    L.append(f"| {label} | {s if s is not None else label[-2:]} | {m['variant']} | {m['steps']} | {m['secPerStep']} | {m['peakGB']} | {m['paramsM']} | {m['stop']} | {'新号 artifacts/' if m['layout'] == 'artifacts' else '老号 results/'} |")
L += ["\n## 窗口均值 ± 逐步 std（同步数）\n"]
for k, name in LOSS:
    L += [f"### {name}\n", "| 步窗 | " + a.label + " | " + " | ".join(v['label'] for v in REF.values()) + " | Δ vs 同 seed 基线 | 基线三 seed 极差 |",
          "| --- | " + " | ".join(['---:'] * (len(REF) + 3)) + " |"]
    for lo, hi in WINS:
        if hi > N: continue
        wr = win(X, lo, hi, k); row = {'win': [lo, hi - 1], 'loss': k, 'run': wr}
        vals = {}
        for rk, v in REF.items():
            vals[rk] = win(v['rows'], lo, hi, k) if hi <= v['limit'] else (None, None, 0)
        row['refs'] = vals
        same = vals.get(f'base_s{a.seed}', (None,))[0]
        bases = [vals[f'base_s{s}'][0] for s in BASE if f'base_s{s}' in vals and vals[f'base_s{s}'][0] is not None]
        rng = (max(bases) - min(bases)) if len(bases) >= 2 else None
        row['delta'] = (wr[0] - same) if (wr[0] is not None and same is not None) else None; row['baseRange'] = rng
        row['baseMin'] = min(bases) if bases else None; row['baseMax'] = max(bases) if bases else None
        out['windows'].append(row)
        L.append(f"| {lo}–{hi - 1} | {f2(wr)} | " + " | ".join(f2(vals[rk]) for rk in REF) + f" | {f1(row['delta'])}{f' ({row[chr(100)+chr(101)+chr(108)+chr(116)+chr(97)] / same * 100:+.0f}%)' if row['delta'] is not None and same else ''} | {'—' if rng is None else f'{rng:.2f}'} |")
    L.append('')
# 末窗判定
lo, hi = WINS[-1]
L += ["## 末窗判定（{}–{} 步；|Δ| > 基线三 seed 极差 且 落在基线区间外 → 超出 seed 噪声）\n".format(lo, hi - 1),
      "| 损失 | " + a.label + " | 基线 s0 / s1 / s2 | Δ vs 同 seed | 极差 | 区间外 | 超出 seed 噪声 |", "| --- | ---: | --- | ---: | ---: | :---: | :---: |"]
for k, name in LOSS:
    row = next(r for r in out['windows'] if r['loss'] == k and r['win'][0] == lo)
    bs = [row['refs'].get(f'base_s{s}', (None,))[0] for s in BASE]
    outside = row['run'][0] is not None and row['baseMin'] is not None and (row['run'][0] < row['baseMin'] or row['run'][0] > row['baseMax'])
    beyond = bool(outside and row['delta'] is not None and row['baseRange'] is not None and abs(row['delta']) > row['baseRange'])
    out['endWindow'][k] = {'run': row['run'][0], 'bases': bs, 'delta': row['delta'], 'baseRange': row['baseRange'], 'outside': outside, 'beyondSeedNoise': beyond}
    L.append(f"| {name} | {row['run'][0]:.2f} | {' / '.join('—' if b is None else f'{b:.2f}' for b in bs)} | {f1(row['delta'])} ({row['delta'] / bs[a.seed] * 100:+.0f}%) | {row['baseRange']:.2f} | {'✓' if outside else '✗'} | {'**✓**' if beyond else '✗'} |")
# (c) 参照量级
if CTX:
    L += ["\n## 已知效应量级参照：(c) SAIN→IN 三 seed 的末窗值（同一窗口）\n", "| 损失 | " + " | ".join(v['label'] for v in CTX.values()) + " | (c) 均值 − 基线均值 |", "| --- | " + " | ".join(['---:'] * (len(CTX) + 1)) + " |"]
    for k, name in LOSS:
        cv = [win(v['rows'], lo, hi, k)[0] for v in CTX.values()]; bs = [b for b in out['endWindow'][k]['bases'] if b is not None]
        cm = st.mean([c for c in cv if c is not None]) if any(c is not None for c in cv) else None
        out['endWindow'][k]['contextC'] = cv; out['endWindow'][k]['contextCMinusBaseMean'] = (cm - st.mean(bs)) if (cm is not None and bs) else None
        L.append(f"| {name} | " + " | ".join('—' if c is None else f'{c:.2f}' for c in cv) + f" | {f1(out['endWindow'][k]['contextCMinusBaseMean'])} |")
# 前 1000 步同号同 seed 对照
if 'same_account' in REF:
    lim = REF['same_account']['limit']; L += [f"\n## 同号同 seed 对照（前 {lim} 步；{REF['same_account']['label']}）\n", "| 损失 | 步窗 | " + a.label + " | 同号参照 | 同 seed 老号基线 | Δ(运行 − 同号参照) | Δ(运行 − 老号基线) |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    out['sameAccount'] = []
    for k, name in LOSS:
        for lo2, hi2 in [(w[0], w[1]) for w in WINS if w[1] <= lim]:
            wr, ws, wb = win(X, lo2, hi2, k), win(REF['same_account']['rows'], lo2, hi2, k), win(REF[f'base_s{a.seed}']['rows'], lo2, hi2, k) if f'base_s{a.seed}' in REF else (None, None, 0)
            out['sameAccount'].append({'loss': k, 'win': [lo2, hi2 - 1], 'run': wr[0], 'same': ws[0], 'base': wb[0]})
            L.append(f"| {name} | {lo2}–{hi2 - 1} | {f2(wr)} | {f2(ws)} | {f2(wb)} | {f1(wr[0] - ws[0]) if wr[0] is not None and ws[0] is not None else '—'} | {f1(wr[0] - wb[0]) if wr[0] is not None and wb[0] is not None else '—'} |")
# 结论句（按数据生成）
ew = out['endWindow']; parts = []
for k, name in LOSS:
    e = ew[k]; d = e['delta']; b = e['bases'][a.seed]
    parts.append(f"{name} {e['run']:.2f} vs 基线 s{a.seed} {b:.2f}（Δ {d:+.2f}，{d / b * 100:+.0f}%；三 seed 极差 {e['baseRange']:.2f}，{'超出' if e['beyondSeedNoise'] else '未超出'} seed 噪声）")
speed = f"{MX['secPerStep']} s/step vs 基线 " + " / ".join(f"s{s} {REF[f'base_s{s}']['meta']['secPerStep']}" for s in BASE if f'base_s{s}' in REF)
mem = f"峰值 {MX['peakGB']} GB vs " + " / ".join(f"{REF[f'base_s{s}']['meta']['peakGB']}" for s in BASE if f'base_s{s}' in REF)
par = f"参数 {MX['paramsM']} M vs 基线 {REF[f'base_s{a.seed}']['meta']['paramsM']} M" if f'base_s{a.seed}' in REF else ''
nb = sum(1 for k, _ in LOSS if ew[k]['beyondSeedNoise'])
concl = (f"{a.label}（`{a.run}`，seed {a.seed}，{N} 步）末窗 {lo}–{hi - 1}：" + '；'.join(parts) + f"。{nb}/4 项超出基线三 seed 噪声。{speed}；{mem}；{par}。"
         f"训练损失只是训练目标的取值，不是评测指标；({a.tag}) 的评测结论等评测 kernel 出数。")
out['conclusion'] = concl
L += ['\n## 结论（按数据生成）\n', concl]
tag = f'abl_{a.tag}_train'
open(os.path.join(O, tag + '.md'), 'w').write('\n'.join(L) + '\n'); json.dump(out, open(os.path.join(O, tag + '.json'), 'w'), ensure_ascii=False, indent=1)
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    matplotlib.rcParams['font.family'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']; matplotlib.rcParams['axes.unicode_minus'] = False
    def smooth(rows, k, w=100):
        v = [r[k] for r in rows]; return [st.mean(v[max(0, i - w + 1):i + 1]) for i in range(len(v))]
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.2))
    for ax, (k, name) in zip(axs, LOSS):
        for s in BASE:
            if f'base_s{s}' in REF: y = smooth(REF[f'base_s{s}']['rows'], k); ax.plot(range(0, len(y), 4), y[::4], color='C0', ls=['-', '--', ':'][s], lw=1.0, label=f'baseline s{s} (run {BASE[s]})')
        if 'same_account' in REF: y = smooth(REF['same_account']['rows'], k); ax.plot(range(0, len(y), 4), y[::4], color='C4', lw=1.0, label=f'seed-{a.seed} reference run {SAME_ACCOUNT[a.seed][0]} (identity on until step {SAME_ACCOUNT[a.seed][1]})')
        for i, v in enumerate(CTX.values()): y = smooth(v['rows'], k); ax.plot(range(0, len(y), 4), y[::4], color='C7', ls=['-', '--', ':'][i % 3], lw=.8, label=v['label'])
        y = smooth(X, k); ax.plot(range(0, len(y), 4), y[::4], color='C1', lw=1.6, label={'a': '(a) zigzag→raster scan', 'b': '(b) no LoE'}.get(a.tag, a.label))
        ax.set_title(f'{name} (100-step running mean)'); ax.set_xlabel('training step'); ax.grid(alpha=.3); ax.legend(fontsize=6)
        if k == 'loss_style': ax.set_yscale('log')
    fig.tight_layout(); fig.savefig(os.path.join(O, tag + '_curves.svg')); print('curves saved')
except Exception as e:
    print('curves skipped:', repr(e)[:200])
print(concl)
