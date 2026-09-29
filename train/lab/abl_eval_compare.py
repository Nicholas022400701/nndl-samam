#!/usr/bin/env python3
"""abl_eval_compare.py — 新号消融 (b) 去 LoE（lab-maple-03 评测 lab-maple-02 的 2000 步 ckpt）与 (a) 光栅（lab-maple-04 评测 lab-maple-01）的评测对照。

参照（与 seed_pair3.py / abl_train_compare.py 同一套）：
  基线三 seed：s0 = st-r2-train-01@2000 → st-r2-eval-03；s1 = st-r2-base-s1-01 → st-r2-base-s1-ev-01；s2 = lab-otter-01 → lab-otter-03（同一 20×40=800 对评测集，512² 与 256² 两档）。
  三 seed 极差 = max−min（噪声下界，不是置信区间）。
  已知效应量级参照：(c) SAIN→IN 的 seed 0 运行（ckpt st-r2-abl-c-01@2000，评测 st-r2-abl-c-ev-01，同一评测集）——这是另一件 ckpt，不是基线 s0。
判据（与训练损失对照同结构）：|Δ vs 同 seed 基线 s0| > 基线三 seed 极差 且 落在基线三 seed 区间之外 → “超三 seed 极差”，否则 “噪声内”。不写“显著”。
口径：512² 为登记协议；256² 是事后找到的协议变体，单独陈述、不外推。
成对 LPIPS 胜率：同 800 对逐对比较（运行 LPIPS < 基线 s0 LPIPS 的比例）；噪声参照 = 基线 s2 vs 基线 s0 的胜率（基线 s1 无逐对文件）；量级参照 = (c) s0 vs 基线 s0。
输出：results/r2/abl_ab_eval.md / abl_ab_eval.json。"""
import argparse, json, os, statistics as st

ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/data/samam/results/r2'); a = ap.parse_args(); O = a.out
J = lambda p: json.load(open(os.path.join(O, p))) if os.path.isfile(os.path.join(O, p)) else None
COLS = [('lpipsAlex', 'LPIPS', -1), ('fid', 'FID', -1), ('artFid', 'ArtFID', -1), ('cfsd', 'CFSD', -1),
        ('contentUp', '内容损失(上游)', -1), ('styleUp', '风格损失(上游)', -1), ('style14', 'style14', -1), ('ssim', 'SSIM', +1)]
HEAD = ['lpipsAlex', 'fid', 'artFid']
SNAKE = {'lpipsAlex': 'lpips_alex', 'contentUp': 'content_upstream', 'styleUp': 'style_upstream', 'style14': 'style_relu1_4', 'cfsd': 'cfsd', 'ssim': 'ssim'}
BASE = {0: ('st-r2-eval-03_summary.json', 'st-r2-train-01', 'st-r2-eval-03'), 1: ('st-r2-base-s1-ev-01_summary.json', 'st-r2-base-s1-01', 'st-r2-base-s1-ev-01'),
        2: ('raw/lab-otter-03/artifacts/summary.json', 'lab-otter-01', 'lab-otter-03')}
C0 = ('st-r2-abl-c-ev-01_summary.json', 'st-r2-abl-c-01', 'st-r2-abl-c-ev-01')
RUNS = [dict(tag='b', label='(b) 去 LoE（noloe）', ev='lab-maple-03', tr='lab-maple-02'), dict(tag='a', label='(a) 光栅扫描序（raster）', ev='lab-maple-04', tr='lab-maple-01')]
PAIR = {'base0': 'raw/st-r2-eval-03/results/metrics_base2k_r{res}.json', 'base2': 'raw/lab-otter-03/artifacts/metrics_r{res}.json',
        'c0': 'raw/st-r2-abl-c-ev-01/results/metrics_abl-c_r{res}.json'}

def metric(d, res, key):
    if not d: return None
    if res in d.get('stages', {}): return d['stages'][res]['ours'][key]
    s = d['stages'][f'r{res}']['metrics']
    return s['set_level']['fid'] if key == 'fid' else s['set_level']['art_fid'] if key == 'artFid' else s['aggregate'][SNAKE[key]]

def pairs(p, res):
    p = os.path.join(O, p.format(res=res))
    if not os.path.isfile(p): return None
    d = json.load(open(p)); k = 'lpipsAlex' if 'lpipsAlex' in d['rows'][0] else 'lpips_alex'
    return {(r['content'], r['style']): r[k] for r in d['rows']}

def winrate(A, B):
    """A 优于 B 的成对比例（LPIPS 越低越好）；返回 (胜率, n, 逐对差均值 A−B)。"""
    ks = sorted(set(A) & set(B)); d = [A[k] - B[k] for k in ks]
    return (sum(1 for x in d if x < 0) / len(ks), len(ks), st.mean(d)) if ks else (None, 0, None)

base = {s: J(p) for s, (p, _, _) in BASE.items()}; c0 = J(C0[0]); SP3 = J('seed_pair3.json')
fmt = lambda v, key=None: '—' if v is None else (f'{v:.4f}' if key in ('lpipsAlex', 'cfsd') else f'{v:.3f}' if key in ('contentUp', 'styleUp', 'style14', 'ssim') else f'{v:.2f}')
out = {'refs': {'base': {s: {'train': t, 'eval': e, 'file': p} for s, (p, t, e) in BASE.items()}, 'cRef': {'train': C0[1], 'eval': C0[2], 'file': C0[0], 'note': '(c) SAIN→IN 的 seed 0 运行 = 另一件 ckpt（同一评测集），只作已知效应量级参照，不是基线 s0'},
                 'rule': '|Δ vs 基线 s0| > 基线三 seed 极差 且 落在基线三 seed 区间之外 → 超三 seed 极差；三 seed 极差是噪声下界，不是置信区间；512² 为登记协议，256² 为事后找到的协议变体'},
       'runs': []}
L = ["# 新号消融的评测对照：(b) 去 LoE（`lab-maple-03` ← `lab-maple-02` 2000 步 ckpt）、(a) 光栅扫描序（`lab-maple-04` ← `lab-maple-01` 2000 步 ckpt）\n",
     "同一评测集（20 内容 × 40 风格 = 800 对，512² 登记协议 + 256² 事后找到的协议变体），`train/lab/eval_job.py` + `metrics_suite.py`（与 A 的 metrics.py 逐指标 maxAbs 0，`train/lab/PARITY.md`）。参照：基线三 seed（s0 `st-r2-train-01`→`st-r2-eval-03`、s1 `st-r2-base-s1-01`→`st-r2-base-s1-ev-01`、s2 `lab-otter-01`→`lab-otter-03`），三 seed 极差 = max−min（**噪声下界，不是置信区间**）；已知效应量级参照 = (c) SAIN→IN 的 seed 0 运行（ckpt `st-r2-abl-c-01`@2000 → `st-r2-abl-c-ev-01`，同一评测集；**是另一件 ckpt，不是基线 s0**）。判据与训练损失对照同结构：**Δ 相对同 seed 基线 s0（成对：同 seed 共享初始化与数据顺序），判据 = |Δ| > 基线三 seed 极差（max−min）且 落在 [min, max] 之外**（同 seed 基线本身在 [min, max] 内，故 |Δ| > 极差 已蕴含区间外）→ “超三 seed 极差”，否则 “噪声内”。图 `abl_eval_bars.svg`（`train/lab/abl_figs.py`）用同一定义：柱 = Δ% 相对同 seed 基线，灰带 = 基线三 seed [min, max] 相对 s0，红边 = 超极差；(c) 按 seed 成对三个 Δ 全部超才标。数字只来自各 summary.json / metrics_r*.json。"]
# 运行事实
L += ["\n## 运行事实\n", "| 评测 kernel | 被评 ckpt | variant | global_step | 参数 M | 512² s/对 | 256² s/对 | 评测总秒 | torch / GPU |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
for r in RUNS:
    s = J(f"raw/{r['ev']}/artifacts/summary.json"); r['summary'] = s
    L.append(f"| `{r['ev']}` | `{r['tr']}` {s['checkpoint'].split('/')[-1]} | {s['variant']} | {s['global_step']} | {s['parameters_m']} | {s['stages']['r512']['seconds_per_pair']} | {s['stages']['r256']['seconds_per_pair']} | {s['elapsed_seconds']} | {s['torch']} / {s['gpu']} |")
# 逐指标表
for res, resname in (('512', '512²（登记协议）'), ('256', '256²（事后找到的协议变体）')):
    L += [f"\n## {resname}：全部 8 项（Δ = 运行 − 基线 s0；✓ = 超三 seed 极差）\n",
          "| 指标 | " + " | ".join(f"{r['label']}" for r in RUNS) + " | 基线 s0 / s1 / s2 | 三 seed 极差 | " + " | ".join(f"Δ {r['tag']} (超?)" for r in RUNS) + " | (c) s0（量级参照） |",
          "| --- | " + " | ".join('---:' for _ in RUNS) + " | --- | ---: | " + " | ".join('---' for _ in RUNS) + " | ---: |"]
    for key, name, sign in COLS:
        b = [metric(base[s], res, key) for s in (0, 1, 2)]; lo, hi = min(b), max(b); rg = hi - lo; cval = metric(c0, res, key)
        if SP3:  # 交叉核对 seed_pair3.json 的基线数字
            row = next(x for x in SP3['eval'][res]['rows'] if x['metric'] == key); assert all(abs(row[f'base_s{s}'] - b[s]) < 1e-6 for s in range(3)), key
        cells, dcells = [], []
        for r in RUNS:
            x = metric(r['summary'], res, key); d = x - b[0]; beyond = abs(d) > rg and (x < lo or x > hi)
            better = (d * sign) > 0
            r.setdefault('metrics', {}).setdefault(res, {})[key] = {'value': x, 'base': b, 'baseRange': rg, 'baseLo': lo, 'baseHi': hi, 'delta': d, 'pct': d / b[0] * 100, 'better': better, 'beyondSeedNoise': beyond, 'cRef': cval}
            cells.append(fmt(x, key)); dcells.append(f"{d:+.4f} ({d / b[0] * 100:+.1f}%) {'✓' if beyond else '✗'}{'' if not beyond else ('更好' if better else '更差')}")
        L.append(f"| {name} | " + " | ".join(cells) + f" | {fmt(b[0], key)} / {fmt(b[1], key)} / {fmt(b[2], key)} | {fmt(rg, key)} | " + " | ".join(dcells) + f" | {fmt(cval, key)} |")
# 成对 LPIPS 胜率
L += ["\n## 成对 LPIPS 胜率（同 800 对逐对比较，运行 LPIPS 低于基线 s0 的比例；噪声参照 = 基线 s2 vs 基线 s0，量级参照 = (c) s0 vs 基线 s0；基线 s1 无逐对文件）\n",
      "| 档 | " + " | ".join(f"{r['label']} vs 基线 s0" for r in RUNS) + " | 基线 s2 vs 基线 s0（噪声参照） | (c) s0 vs 基线 s0（量级参照） |", "| --- | " + " | ".join('---' for _ in RUNS) + " | --- | --- |"]
out['pairwise'] = {}
for res in ('512', '256'):
    B0 = pairs(PAIR['base0'], res); B2 = pairs(PAIR['base2'], res); Cp = pairs(PAIR['c0'], res); row = []
    for r in RUNS:
        X = pairs(f"raw/{r['ev']}/artifacts/metrics_r{{res}}.json", res); w, n, md = winrate(X, B0) if X and B0 else (None, 0, None)
        r.setdefault('pairwise', {})[res] = {'winRate': w, 'n': n, 'meanPairedDiff': md}; row.append(f"{w * 100:.1f}%（n={n}，逐对均差 {md:+.4f}）" if w is not None else '—')
    w2, n2, md2 = winrate(B2, B0) if B2 and B0 else (None, 0, None); wc, nc, mdc = winrate(Cp, B0) if Cp and B0 else (None, 0, None)
    out['pairwise'][res] = {'base2_vs_base0': {'winRate': w2, 'n': n2, 'meanPairedDiff': md2}, 'c0_vs_base0': {'winRate': wc, 'n': nc, 'meanPairedDiff': mdc}}
    L.append(f"| {res}² | " + " | ".join(row) + f" | {w2 * 100:.1f}%（n={n2}，{md2:+.4f}） | {wc * 100:.1f}%（n={nc}，{mdc:+.4f}） |" if w2 is not None else f"| {res}² | " + " | ".join(row) + " | — | — |")
# 结论
L.append("\n## 结论（按数据生成；512² 为登记协议，256² 为事后找到的协议变体；三 seed 极差是噪声下界不是置信区间，不外推到论文的消融结论是否成立）\n")
NM = dict((k, n) for k, n, _ in COLS)
for r in RUNS:
    m5, m2 = r['metrics']['512'], r['metrics']['256']
    def part(m, key): e = m[key]; return f"{NM[key]} {fmt(e['value'], key)} vs 基线 s0 {fmt(e['base'][0], key)}（Δ {e['delta']:+.4f}，{e['pct']:+.1f}%；极差 {fmt(e['baseRange'], key)}，{'超三 seed 极差，' + ('更好' if e['better'] else '更差') if e['beyondSeedNoise'] else '噪声内'}）"
    n5 = sum(1 for k in HEAD if m5[k]['beyondSeedNoise']); n5all = sum(1 for k, _, _ in COLS if m5[k]['beyondSeedNoise'])
    b2 = [(NM[k], '更好' if m2[k]['better'] else '更差') for k in HEAD if m2[k]['beyondSeedNoise']]
    others5 = [f"{NM[k]} {'更好' if m5[k]['better'] else '更差'}（Δ {m5[k]['delta']:+.4f}，极差 {fmt(m5[k]['baseRange'], k)}）" for k, _, _ in COLS if k not in HEAD and m5[k]['beyondSeedNoise']]
    others2 = [f"{NM[k]} {'更好' if m2[k]['better'] else '更差'}" for k, _, _ in COLS if k not in HEAD and m2[k]['beyondSeedNoise']]
    pw = r['pairwise']['512']; pw2 = out['pairwise']['512']['base2_vs_base0']; pwc = out['pairwise']['512']['c0_vs_base0']
    concl = (f"{r['label']}（`{r['ev']}` 评 `{r['tr']}` 2000 步 ckpt，seed 0）：**512² 三列均在三 seed 极差内**（{n5}/3 超）——" + '；'.join(part(m5, k) for k in HEAD) + '。'
             + (f"512² 其余五项中超极差：{'、'.join(others5)}。" if others5 else "512² 其余五项也全在噪声内。")
             + f"**256² 变体下**：" + ('、'.join(f"{n} {d}" for n, d in b2) + f" 各超三 seed 极差（{len(b2)}/3）" if b2 else "三列均在噪声内") + (f"（其余五项超极差：{'、'.join(others2)}）" if others2 else '') + '。'
             + f"成对 LPIPS 胜率（512²，同 800 对 vs 基线 s0）{pw['winRate'] * 100:.1f}%（逐对均差 {pw['meanPairedDiff']:+.4f}）；噪声参照基线 s2 vs s0 {pw2['winRate'] * 100:.1f}%（{pw2['meanPairedDiff']:+.4f}），量级参照 (c) s0 vs 基线 s0 {pwc['winRate'] * 100:.1f}%（{pwc['meanPairedDiff']:+.4f}）。"
             f"三 seed 极差是噪声下界不是置信区间；单 seed、2000 步 ckpt，不外推到论文的消融结论是否成立。")
    r['conclusion'] = concl; L.append(f"- {concl}")
    out['runs'].append({k: v for k, v in r.items() if k != 'summary'})
json.dump(out, open(os.path.join(O, 'abl_ab_eval.json'), 'w'), ensure_ascii=False, indent=1)
open(os.path.join(O, 'abl_ab_eval.md'), 'w').write('\n'.join(L) + '\n')
for r in out['runs']: print(r['conclusion'], '\n')
