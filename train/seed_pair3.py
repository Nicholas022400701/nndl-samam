#!/usr/bin/env python3
"""seed_pair3.py — (c) SAIN→IN 的三 seed 成对复制分析（seed 0/1 旧账号旧脚本 + seed 2 新账号 train/lab 移植版）。

数据源（同 seed 的基线与 (c) 共享初始化与数据顺序；seed 只改初始化 + 数据顺序）：
  seed 0: 基线 st-r2-train-01@2000 / eval st-r2-eval-03；(c) st-r2-abl-c-01 / st-r2-abl-c-ev-01           （旧 summary：stages[res]['ours'][camelCase]）
  seed 1: 基线 st-r2-base-s1-01 / st-r2-base-s1-ev-01；(c) st-r2-abl-c-s1-01 / st-r2-abl-c-s1-ev-01       （同上）
  seed 2: 基线 lab-otter-01 / eval lab-otter-03；(c) lab-otter-02 / lab-otter-04                          （新 summary：stages['r512']['metrics']['aggregate'|'set_level'][snake_case]）
规则（train/seed_pair.py 事先登记的两 seed 规则的自然推广）：逐指标，效应 = (c) − 基线（同 seed）；
  “全部 seed 同向更好” 且 “min|效应| > 基线 seed 极差（max−min，两 seed 时即 |s1−s0|）”；两档各 ≥7/8 才升级。
另给三组两 seed 成对判定（s0s1 = 原结论、s0s2、s1s2）作稳健性对照；训练损失同样处理（末 100 步窗均值）。
输出 results/r2/seed_pair3.md / seed_pair3.json / seed_pair3_curves.svg。缺文件时只出能出的部分。"""
import argparse, itertools, json, os, statistics as st

ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/data/samam/results/r2'); a = ap.parse_args(); O = a.out
SEEDS = (0, 1, 2)
EV = {('base', 0): 'st-r2-eval-03_summary.json', ('c', 0): 'st-r2-abl-c-ev-01_summary.json',
      ('base', 1): 'st-r2-base-s1-ev-01_summary.json', ('c', 1): 'st-r2-abl-c-s1-ev-01_summary.json',
      ('base', 2): 'raw/lab-otter-03/artifacts/summary.json', ('c', 2): 'raw/lab-otter-04/artifacts/summary.json'}
TR = {('base', 0): 'raw/st-r2-train-01/results/losses.json', ('c', 0): 'raw/st-r2-abl-c-01/results/losses.json',
      ('base', 1): 'raw/st-r2-base-s1-01/results/losses.json', ('c', 1): 'raw/st-r2-abl-c-s1-01/results/losses.json',
      ('base', 2): 'raw/lab-otter-01/artifacts/losses.json', ('c', 2): 'raw/lab-otter-02/artifacts/losses.json'}
RUNMETA = {('base', 2): 'raw/lab-otter-01/artifacts/summary.json', ('c', 2): 'raw/lab-otter-02/artifacts/summary.json',
           ('base', 0): 'raw/st-r2-train-01/results/run.json', ('c', 0): 'raw/st-r2-abl-c-01/results/run.json',
           ('base', 1): 'raw/st-r2-base-s1-01/results/run.json', ('c', 1): 'raw/st-r2-abl-c-s1-01/results/run.json'}
COLS = [('lpipsAlex', 'LPIPS', -1), ('fid', 'FID', -1), ('artFid', 'ArtFID', -1), ('cfsd', 'CFSD', -1),
        ('contentUp', '内容损失(上游)', -1), ('styleUp', '风格损失(上游)', -1), ('style14', 'style14', -1), ('ssim', 'SSIM', +1)]
SNAKE = {'lpipsAlex': 'lpips_alex', 'contentUp': 'content_upstream', 'styleUp': 'style_upstream', 'style14': 'style_relu1_4', 'cfsd': 'cfsd', 'ssim': 'ssim'}
LOSS = [('loss_content', 'content×7'), ('loss_style', 'style×7'), ('id_loss1', 'id1×70'), ('id_loss2', 'id2×1')]
NAME = {k: n for k, n, _ in COLS}
tag = lambda k: f'{k[0]}_s{k[1]}'

def J(p):
    p = os.path.join(O, p); return json.load(open(p)) if os.path.isfile(p) else None

def metric(d, res, key):
    """两种 summary 结构的适配器：返回 float 或 None。"""
    if not d: return None
    try:
        if res in d.get('stages', {}):                       # 旧结构（camelCase）
            return d['stages'][res]['ours'][key]
        s = d['stages'][f'r{res}']['metrics']                # 新结构（snake_case）
        if key == 'fid': return s['set_level']['fid']
        if key == 'artFid': return s['set_level']['art_fid']
        return s['aggregate'][SNAKE[key]]
    except Exception:
        return None

def losses(p):
    d = J(p)
    if not d: return None
    cols = d['columns']; return [dict(zip(cols, r)) for r in d['rows']]

def runmeta(k):
    d = J(RUNMETA[k])
    if not d: return {}
    g = lambda *ks: next((d[x] for x in ks if x in d), None)
    return {'steps': g('steps_done', 'stepsDone'), 'secPerStep': g('seconds_per_step', 'secPerStep'), 'peakGB': g('peak_memory_gb', 'peakMemGB'),
            'paramsM': g('parameters_m', 'paramsM'), 'torch': g('torch'), 'gpu': g('gpu'), 'stop': g('stop_reason', 'stopReason'), 'trainSec': g('train_seconds', 'trainSec')}

ev = {k: J(p) for k, p in EV.items()}
LS = {k: losses(p) for k, p in TR.items()}
META = {k: runmeta(k) for k in EV}
steps = {k: (LS[k][-1]['step'] + 1 if LS[k] else None) for k in TR}
out = {'evalFiles': {tag(k): v for k, v in EV.items()}, 'trainFiles': {tag(k): v for k, v in TR.items()},
       'stepsDone': {tag(k): steps[k] for k in TR}, 'runMeta': {tag(k): META[k] for k in EV}, 'eval': {}, 'train': {}, 'pairwise': {}, 'missing': []}
for k, p in list(EV.items()) + list(TR.items()):
    if (ev.get(k) if p in EV.values() else LS.get(k)) is None: out['missing'].append(p)

def fmt(v, key=None):
    if v is None: return '—'
    return f'{v:.4f}' if key in ('lpipsAlex', 'cfsd') else f'{v:.3f}' if key in ('contentUp', 'styleUp', 'style14', 'ssim') else f'{v:.2f}'
mark = lambda b: '—' if b is None else ('✓' if b else '✗')
pct = lambda e, b: f' ({e / b * 100:+.0f}%)' if (e is not None and b) else ''

L = ["# (c) SAIN→IN 三 seed 成对复制（seed 0、1：旧账号旧脚本；seed 2：新账号 train/lab 移植版，CPU 逐步 parity 见 train/lab/PARITY.md）\n",
     "seed 只改初始化 + 数据顺序；同 seed 的基线与 (c) 共享初始化与数据顺序。全部 2000 步、batch 8、identity 开、T4。" + (f" **缺：{', '.join(out['missing'])}**" if out['missing'] else ''),
     "\n| 运行 | 步数 | s/step | 峰值显存 GB | 参数 M | torch | 停止原因 |", "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
for k in sorted(EV, key=lambda k: (k[1], k[0] != 'base')):
    m = META[k]; L.append(f"| {'基线' if k[0] == 'base' else '(c) SAIN→IN'} s{k[1]} | {m.get('steps') or '—'} | {m.get('secPerStep') or '—'} | {m.get('peakGB') or '—'} | {m.get('paramsM') or '—'} | {m.get('torch') or '—'} | {m.get('stop') or '—'} |")

# ---- §1 P1：seed 2 单独 ----
L += ["\n## 1. P1 新账号复制（seed 2 单独）：基线 lab-otter-01 vs (c) lab-otter-02（800 对；Δ = (c) − 基线）\n",
      "| 指标 | 512² 基线 | 512² (c) | Δ | 256² 基线 | 256² (c) | Δ |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
p1 = {}
for key, name, sgn in COLS:
    row = {}
    cells = []
    for res in ('512', '256'):
        b, c = metric(ev[('base', 2)], res, key), metric(ev[('c', 2)], res, key)
        e = (c - b) if (b is not None and c is not None) else None
        row[res] = {'base': b, 'c': c, 'delta': e, 'better': (None if e is None else e * sgn > 0)}
        cells += [fmt(b, key), fmt(c, key), (fmt(e, key) + pct(e, b) + ('' if e is None else (' ✓' if e * sgn > 0 else ' ✗')))]
    p1[key] = row; L.append(f"| {name} | " + ' | '.join(cells) + ' |')
out['p1_seed2'] = p1
nb = {res: sum(1 for k in p1 if p1[k][res]['better']) for res in ('512', '256')}
L.append(f"\nseed 2 单独：(c) 更好的指标数 512² {nb['512']}/8、256² {nb['256']}/8（✓ = 更好方向）。")

# ---- §2 三 seed 表 ----
verdict = {}
for res in ('512', '256'):
    L += [f"\n## 2. 评测 {res}²：三 seed 成对表（效应 = (c) − 基线，同 seed；极差 = 基线三 seed 的 max−min）\n",
          "| 指标 | 基线 s0 | (c) s0 | 基线 s1 | (c) s1 | 基线 s2 | (c) s2 | 效应 s0 | 效应 s1 | 效应 s2 | 基线 seed 极差 | 三 seed 同向更好 | min\\|效应\\| > 极差 |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"]
    rows = []; nAvail = nCons = nExceed = 0
    for key, name, sgn in COLS:
        b = {s: metric(ev[('base', s)], res, key) for s in SEEDS}; c = {s: metric(ev[('c', s)], res, key) for s in SEEDS}
        e = {s: (c[s] - b[s]) if (b[s] is not None and c[s] is not None) else None for s in SEEDS}
        bs = [v for v in b.values() if v is not None]
        rng = (max(bs) - min(bs)) if len(bs) == len(SEEDS) else None
        cons = exceed = None
        if all(v is not None for v in e.values()):
            nAvail += 1; cons = all(e[s] * sgn > 0 for s in SEEDS); nCons += cons
            if rng is not None: exceed = min(abs(v) for v in e.values()) > rng; nExceed += (cons and exceed)
        rows.append({'metric': key, **{f'base_s{s}': b[s] for s in SEEDS}, **{f'c_s{s}': c[s] for s in SEEDS}, **{f'effect_s{s}': e[s] for s in SEEDS},
                     'baseRange': rng, 'consistentBetter': cons, 'exceedsBaseRange': exceed,
                     'consistentWorse': (all(e[s] * sgn < 0 for s in SEEDS) if all(v is not None for v in e.values()) else None)})
        L.append(f"| {name} | " + ' | '.join(f"{fmt(b[s], key)} | {fmt(c[s], key)}" for s in SEEDS) + ' | ' +
                 ' | '.join(f"{fmt(e[s], key)}{pct(e[s], b[s])}" for s in SEEDS) + f" | {fmt(rng, key)}{pct(rng, b[0])} | {mark(cons)} | {mark(exceed)} |")
    out['eval'][res] = {'rows': rows, 'nAvailable': nAvail, 'nConsistentBetter': nCons, 'nConsistentAndExceed': nExceed}
    verdict[res] = (nAvail, nCons, nExceed)
    if nAvail: L.append(f"\n{res}²：{nAvail} 项里 {nCons} 项三 seed 同向更好，其中 {nExceed} 项 min|效应| 大于基线 seed 极差。")
    # 两 seed 成对对照
    pw = {}
    for i, j in itertools.combinations(SEEDS, 2):
        cnt = [0, 0, 0]; passed = []
        for key, name, sgn in COLS:
            r = next(x for x in rows if x['metric'] == key)
            ei, ej, bi, bj = r[f'effect_s{i}'], r[f'effect_s{j}'], r[f'base_s{i}'], r[f'base_s{j}']
            if None in (ei, ej, bi, bj): continue
            cnt[0] += 1; cons2 = ei * sgn > 0 and ej * sgn > 0; cnt[1] += cons2
            ex2 = cons2 and min(abs(ei), abs(ej)) > abs(bj - bi); cnt[2] += ex2
            if ex2: passed.append(key)
        pw[f's{i}s{j}'] = {'nAvailable': cnt[0], 'nConsistentBetter': cnt[1], 'nConsistentAndExceed': cnt[2], 'passed': passed}
    out['pairwise'][res] = pw
    L.append(f"两 seed 成对对照（同向更好且 min|效应| > |seed 差| 的指标数 / 8）：" + '；'.join(f"{p} {v['nConsistentAndExceed']}/8（{'、'.join(NAME[k] for k in v['passed'])}）" for p, v in pw.items()))

# ---- §3 训练损失 ----
L += ["\n## 3. 训练损失（末 100 步窗均值 ± 逐步 std；基线 s0 取 1900–1999，其余取各自最后 100 步）\n",
      "| 项 | 基线 s0 | (c) s0 | 基线 s1 | (c) s1 | 基线 s2 | (c) s2 | 效应 s0 | 效应 s1 | 效应 s2 | 基线极差 | 三 seed 都更低 | min\\|效应\\| > 极差 |",
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"]
def win(rows, lo, hi, key):
    v = [r[key] for r in rows if lo <= r['step'] < hi]; return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else (None, None, 0)
def lastwin(k, key):
    if not LS[k]: return (None, None, 0)
    n = 2000 if k == ('base', 0) else steps[k]; return win(LS[k], n - 100, n, key)
trows = []; tAvail = tCons = tExceed = 0
for key, name in LOSS:
    w = {k: lastwin(k, key) for k in TR}
    b = {s: w[('base', s)][0] for s in SEEDS}; c = {s: w[('c', s)][0] for s in SEEDS}
    e = {s: (c[s] - b[s]) if (b[s] is not None and c[s] is not None) else None for s in SEEDS}
    bs = [v for v in b.values() if v is not None]; rng = (max(bs) - min(bs)) if len(bs) == len(SEEDS) else None
    cons = exceed = None
    if all(v is not None for v in e.values()):
        tAvail += 1; cons = all(v < 0 for v in e.values()); tCons += cons
        if rng is not None: exceed = min(abs(v) for v in e.values()) > rng; tExceed += (cons and exceed)
    trows.append({'term': key, **{f'base_s{s}': b[s] for s in SEEDS}, **{f'c_s{s}': c[s] for s in SEEDS}, 'std': {tag(k): w[k][1] for k in TR},
                  **{f'effect_s{s}': e[s] for s in SEEDS}, 'baseRange': rng, 'consistentLower': cons, 'exceedsBaseRange': exceed})
    f2 = lambda k: '—' if w[k][0] is None else f'{w[k][0]:.2f}±{w[k][1]:.2f}'
    f1 = lambda v: '—' if v is None else f'{v:+.2f}'
    L.append(f"| {name} | " + ' | '.join(f"{f2(('base', s))} | {f2(('c', s))}" for s in SEEDS) + ' | ' + ' | '.join(f1(e[s]) for s in SEEDS) +
             f" | {'—' if rng is None else f'{rng:.2f}'} | {mark(cons)} | {mark(exceed)} |")
out['train'] = {'rows': trows, 'nAvailable': tAvail, 'nConsistentLower': tCons, 'nConsistentAndExceed': tExceed}
if tAvail: L.append(f"\n训练损失：{tAvail} 项里 {tCons} 项三 seed 都更低，其中 {tExceed} 项 min|效应| 大于基线极差。")
# 尖峰检查：窗内 max > 均值 + 3·std 且均值 > 1.2×中位数 的运行，附中位数（窗均值被瞬态尖峰抬高）
spikes = []
for key, name in LOSS:
    for k in TR:
        if not LS[k]: continue
        n = 2000 if k == ('base', 0) else steps[k]; v = [(r[key], r['step']) for r in LS[k] if n - 100 <= r['step'] < n]
        m, sd = st.mean(x for x, _ in v), st.stdev(x for x, _ in v)
        mx = max(v)
        if mx[0] > m + 3 * sd and m > 1.2 * st.median(x for x, _ in v):   # 均值被抬高 >20% 才提示
            spikes.append(f"{name} {'基线' if k[0] == 'base' else '(c)'} s{k[1]}：窗内尖峰 {mx[0]:.2f}@step {mx[1]}（均值 {m:.2f}，中位数 {st.median(x for x, _ in v):.2f}）")
out['train']['spikes'] = spikes
if spikes: L.append("尖峰提示（窗内 max > 均值 + 3·std 且均值 > 1.2×中位数，即窗均值被瞬态尖峰明显抬高）：" + '；'.join(spikes) + '。')

# ---- §4 结论模板 ----
concl = []
if all(verdict[r][0] == 8 for r in verdict) and tAvail == 4:
    ok = all(verdict[r][1] >= 7 and verdict[r][2] >= 7 for r in verdict)
    passed = {r: [x['metric'] for x in out['eval'][r]['rows'] if x['consistentBetter'] and x['exceedsBaseRange']] for r in verdict}
    consOnly = {r: [x['metric'] for x in out['eval'][r]['rows'] if x['consistentBetter'] and not x['exceedsBaseRange']] for r in verdict}
    incons = {r: [x['metric'] for x in out['eval'][r]['rows'] if not x['consistentBetter'] and not x['consistentWorse']] for r in verdict}
    worse = {r: [x['metric'] for x in out['eval'][r]['rows'] if x['consistentWorse']] for r in verdict}
    both = [k for k, _, _ in COLS if k in passed['512'] and k in passed['256']]
    fmtl = lambda ks: '、'.join(NAME[k] for k in ks) if ks else '无'
    old = {r: out['pairwise'][r]['s0s1']['nConsistentAndExceed'] for r in verdict}
    if ok:
        concl.append(f"**结论升级为“三 seed 一致”**：512² 与 256² 上 (c) 在 ≥7/8 指标上于三个 seed 都更好，且每项 min|效应| 大于基线三 seed 极差（{verdict['512'][2]}/8、{verdict['256'][2]}/8）。仍是 2000 步（官方 200k 的 1%）；不推断收敛后的结论（论文 Table 2）。")
    else:
        concl.append(f"**结论维持“如实降级”（三 seed 仍未达事先阈值 两档各 ≥7/8）**：三 seed 同向更好且 min|效应| 大于基线 seed 极差的指标数 512² {verdict['512'][2]}/8、256² {verdict['256'][2]}/8"
                     f"（两 seed 成对对照：s0s1 = 原结论 512² {old['512']}/8、256² {old['256']}/8；s0s2 512² {out['pairwise']['512']['s0s2']['nConsistentAndExceed']}/8、256² {out['pairwise']['256']['s0s2']['nConsistentAndExceed']}/8；s1s2 512² {out['pairwise']['512']['s1s2']['nConsistentAndExceed']}/8、256² {out['pairwise']['256']['s1s2']['nConsistentAndExceed']}/8）。"
                     f"两档都通过的指标：**{fmtl(both)}**（{len(both)} 项）；只同向更好、min|效应| 未超过极差：512² {fmtl(consOnly['512'])}，256² {fmtl(consOnly['256'])}；三 seed 不同向：512² {fmtl(incons['512'])}，256² {fmtl(incons['256'])}；三 seed 同向**更差**：512² {fmtl(worse['512'])}，256² {fmtl(worse['256'])}。")
        ST = next(r for r in trows if r['term'] == 'loss_style')
        concl.append(f"可写的结论：“2000 步同步数上，SAIN→IN 在 {fmtl(both)} 上于三个 seed 都更好，且差值大于三个基线 seed 之间的极差；"
                     f"{'Inception 族（FID/ArtFID，800 vs 40 张、噪声大）三 seed 不同向或差值在 seed 极差之内，不作结论；' if any(k in incons['512'] + consOnly['512'] + worse['512'] for k in ('fid', 'artFid')) else ''}"
                     f"{'CFSD 三 seed 不同向（seed 2 反号），512² 不作结论。' if 'cfsd' in incons['512'] else ''}”"
                     f"训练四项损失 {tCons}/4 三 seed 都更低（{tExceed}/4 超过基线极差；style 项基线三 seed 末段 {ST['base_s0']:.1f}/{ST['base_s1']:.1f}/{ST['base_s2']:.1f}，极差 {ST['baseRange']:.1f}）。"
                     f"seed 2 的基线与 (c) 在新账号、train/lab 移植代码、torch {META[('base', 2)].get('torch')} 上跑（seed 0/1 为旧脚本；CPU 6 步 parity 逐位一致，见 PARITY.md），因此 seed 2 同时是代码移植的复现。仍是 n=3 seed、2000 步（官方 200k 的 1%）；不推断收敛后的结论（论文 Table 2）。")
else:
    concl.append(f"（部分结果未到，暂不出结论；缺 {len(out['missing'])} 个文件。）")
L += ["\n## 4. 结论（脚本按模板生成；阈值：两档各 ≥7/8 指标三 seed 同向更好且 min|效应| > 基线 seed 极差）\n"] + concl
out['conclusion'] = concl
open(os.path.join(O, 'seed_pair3.md'), 'w').write('\n'.join(L) + '\n')
json.dump(out, open(os.path.join(O, 'seed_pair3.json'), 'w'), indent=1, ensure_ascii=False)
# ---- 曲线 ----
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    matplotlib.rcParams['font.family'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']; matplotlib.rcParams['axes.unicode_minus'] = False
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    LSTY = {0: '-', 1: '--', 2: ':'}; COL = {'base': 'tab:blue', 'c': 'tab:red'}
    for ax, (key, name) in zip(axs, LOSS[:2]):
        for k, rows in LS.items():
            if not rows: continue
            rows = [r for r in rows if r['step'] < 2000]; xs = [r['step'] for r in rows]; ys = [r[key] for r in rows]
            W = 100; ma = [st.mean(ys[max(0, i - W + 1):i + 1]) for i in range(len(ys))]
            ax.plot(xs[::4], ma[::4], color=COL[k[0]], ls=LSTY[k[1]], lw=1.3, label=f"{'baseline' if k[0] == 'base' else '(c) SAIN→IN'} s{k[1]}")
        ax.set_title(f'{name} (100-step running mean)'); ax.set_xlabel('training step'); ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=2)
    plt.tight_layout(); plt.savefig(os.path.join(O, 'seed_pair3_curves.svg')); print('curves saved')
except Exception as e:
    print('curves skipped:', repr(e)[:200])
print('\n'.join(L[-2:])); print('missing:', out['missing'])
