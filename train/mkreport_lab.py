#!/usr/bin/env python3
"""mkreport_lab.py — 把新号（lab- 前缀）的结果写进 results/r2/REPORT.md：§0 补一行、§6.9（三 seed 合并，嵌 seed_pair3.md）、§6.10（(e′) 多运行，嵌 abl_e3.md）、
§7 新号成本表、§8 新号产出行。全部用 <!-- lab-xxx --> 标记包起来，重跑即整块替换（幂等）；不碰 mkreport6.py 生成的其余部分。
输入：results/r2/seed_pair3.{md,json}、abl_e3.{md,json}、raw/lab-*/artifacts/summary.json、train/state/orch/state.json（调度器 state 的本地副本，可缺）。"""
import datetime as dt, json, os, re
O = '/data/samam/results/r2'; STATE = '/data/samam/train/state/orch/state.json'
now = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
def T(p):
    p = os.path.join(O, p); return open(p).read().strip() if os.path.isfile(p) else None
def J(p):
    p = os.path.join(O, p); return json.load(open(p)) if os.path.isfile(p) else None
def body(md):
    """去掉 H1，把 '## x' / '### x' 标题变成粗体行（REPORT 内层级只到 ###）。"""
    out = []
    for l in md.split('\n'):
        if l.startswith('# '): continue
        m = re.match(r'^#{2,3} (.*)$', l)
        out.append(f"**{m.group(1).replace('**', '')}**" if m else l)  # 标题内的粗体去掉，避免 **…**x**** 嵌套
    return '\n'.join(out).strip()
def block(R, tag, text, anchor_regex, before=True):
    """用标记替换或插入：已有标记 → 整块替换；否则在 anchor（正则，取第一个匹配）之前/之后插入。"""
    wrapped = f"<!-- lab-{tag}-begin -->\n{text.strip()}\n<!-- lab-{tag}-end -->"
    pat = re.compile(rf"<!-- lab-{tag}-begin -->.*?<!-- lab-{tag}-end -->", re.S)
    if pat.search(R): return pat.sub(lambda m: wrapped, R, count=1)
    m = re.search(anchor_regex, R, re.M)
    if not m: raise SystemExit(f'anchor not found for {tag}: {anchor_regex}')
    i = m.start() if before else m.end()
    return R[:i] + wrapped + '\n\n' + R[i:] if before else R[:i] + '\n\n' + wrapped + R[i:]
R = open(os.path.join(O, 'REPORT.md')).read()
SP3, E3 = J('seed_pair3.json'), J('abl_e3_summary.json'); sp3md, e3md = T('seed_pair3.md'), T('abl_e3.md')
state = json.load(open(STATE)) if os.path.isfile(STATE) else {'jobs': {}}
jobs = {k: v for k, v in state.get('jobs', {}).items() if k.startswith('lab-') and any(x in k for x in ('otter', 'heron', 'maple', 'cedar'))}
# 新号消融（tag, 标签, 训练 slug, 评测 slug）；abl_<tag>_train.json 存在才进 §0/§6.11
ABL = [('b', '(b) 去 LoE（noloe）', 'lab-maple-02', 'lab-maple-03'), ('a', '(a) 光栅扫描序（raster）', 'lab-maple-01', 'lab-maple-04')]
# ---- §0 ----
s0 = ''
if SP3:
    n5, n2 = SP3['eval']['512']['nConsistentAndExceed'], SP3['eval']['256']['nConsistentAndExceed']
    s0 += f"(c) 加入新号 seed 2（lab-otter-01/02 + 评测 03/04）后三 seed 合并仍是 512² {n5}/8、256² {n2}/8 → **维持降级措辞**：LPIPS、SSIM 与 VGG 族三项于三个 seed 都更好且差值大于基线三 seed 极差；Inception 族不作结论；CFSD 512² 在 seed 2 反号、256² 通过（§6.9）"
if E3 and E3.get('runs'):
    vs = ' / '.join(f"seed {r['seed']} off@{r['off']} → {r['verdict']}" for r in E3['runs'])
    s0 += f"；(e′) 多运行（{vs}）：全部未塌回、style 沿基线、content 关后停止下降——同一句假设措辞，现在有 {len(E3['runs'])} 个运行支持，仍不是收敛后结论（§6.10）"
for t, lab, slug, ev in ABL:
    js = J(f'abl_{t}_train.json')
    if js:
        ew = js['endWindow']; c = ew['loss_content']; nb = sum(1 for k in ew if ew[k]['beyondSeedNoise'])
        s0 += f"；{lab}（`{slug}`，seed 0，2000 步）训练末窗 content×7 {c['run']:.2f} vs 同 seed 基线 {c['bases'][0]:.2f}（Δ {c['delta']:+.2f}，三 seed 极差 {c['baseRange']:.2f}，{'超出' if c['beyondSeedNoise'] else '未超出'} seed 噪声），4 项中 {nb} 项超出噪声；{js['meta']['secPerStep']} s/step、{js['meta']['peakGB']} GB、{js['meta']['paramsM']} M（基线 3.87/14.62/19.77）；评测等 `{ev}`（§6.11）"
if s0: R = block(R, 's0', f"- 新号补充（{now}）：{s0}。", r'^## 1\. ')
# ---- §6.9 / §6.10 ----
sec = ''
if sp3md and SP3:
    sec += f"""### 6.9 (c) 三 seed 合并判定（新号 seed 2：`lab-otter-01`（基线）/ `lab-otter-02`（(c)）+ 评测 `lab-otter-03` / `lab-otter-04`；`train/seed_pair3.py` 生成 `seed_pair3.md`/`seed_pair3.json`/`seed_pair3_curves.svg`；plan commit 9106f00）
设计：seed 2 与 seed 0/1 完全同协议（2000 步、batch 8、identity 开、T4），但在新账号上用 `train/lab` 移植代码跑（CPU 6 步逐位 parity，`train/lab/PARITY.md`），评测用 `train/lab/metrics_suite.py`（与 A 的 metrics.py 逐指标 maxAbs 0）。规则是两 seed 规则的自然推广：三 seed 同向更好且 min|效应| > 基线三 seed 极差（max−min），两档各 ≥7/8 才升级。
{body(sp3md)}

"""
if e3md and E3:
    sec += f"""### 6.10 (e′) identity 前 N 步开、之后关：多运行汇总（新号 `lab-heron-01` seed 1 off@500{'、`lab-heron-02` seed 0 off@1000' if any(r['slug'] == 'lab-heron-02' for r in E3['runs']) else '（`lab-heron-02` seed 0 off@1000 待出数）'}；`train/abl_e3.py` 生成 `abl_e3.md`/`abl_e3_table.md`/`abl_e3_summary.json`/`abl_e3_curves.svg`）
判据与 §6.8 完全相同（塌回 / 沿基线 / 中间态，事先写死）；每个 (e′) 运行与**同 seed** 的基线同步数比较，另一 seed 的基线作 seed 噪声参照。
{body(e3md)}
"""
# ---- §6.11 新号消融训练曲线（(b) 去 LoE；(a) 光栅出数后自动加入）----
have = [(t, lab, slug, ev, J(f'abl_{t}_train.json'), T(f'abl_{t}_train.md')) for t, lab, slug, ev, in ABL]
have = [h for h in have if h[4] and h[5]]
if have:
    sec += f"""### 6.11 新号消融的训练曲线对照（{'、'.join(f'{lab} `{slug}`' for _, lab, slug, _, _, _ in have)}；`train/lab/abl_train_compare.py` 生成 `abl_<tag>_train.md`/`.json`/`_curves.svg`）
设计：每个消融运行与同 seed 基线（老号 `st-r2-train-01` seed 0）同步数窗口比较，另两个 seed 的基线（`st-r2-base-s1-01`、新号 `lab-otter-01`）给三 seed 极差作噪声尺度，`lab-heron-02`（新号 seed 0，identity 前 1000 步开）作同号同 seed 的前 1000 步参照，(c) SAIN→IN 三 seed 作已知效应量级参照。判据同 §6.9 的训练损失部分：末窗 |Δ| > 基线三 seed 极差且落在基线区间之外 → 超出 seed 噪声。训练损失只是训练目标的取值；评测结论等各自的评测 kernel（{'、'.join(f'`{ev}`' for _, _, _, ev, _, _ in have)}）出数。
"""
    for t, lab, slug, ev, js, md in have:
        sec += body(md) + '\n\n'
if sec: R = block(R, 'sec6', sec, r'^## 7\. ')
# ---- §7 新号成本 ----
rows = ["### 7.1 新号（peightrilzer，`lab-` 前缀，B 预算 18 h，budgetSince 09-28 14:00Z；墙钟 = 调度器 state 的 wallH，kernel 内秒数来自 artifacts/summary.json）", "", "| kernel | 墙钟 | 内容 |", "| --- | --- | --- |"]
tot = 0.0
for k in sorted(jobs, key=lambda k: jobs[k].get('pushedAt') or 'z'):
    j = jobs[k]; s = J(f'raw/{k}/artifacts/summary.json') or {}
    if j.get('status') == 'COMPLETE':
        tot += j.get('wallH') or 0
        if 'steps_done' in s: info = f"训练 {s['steps_done']} 步 / {s.get('train_seconds')} s，{s.get('seconds_per_step')} s/step，峰值 {s.get('peak_memory_gb')} GB，停因 {s.get('stop_reason')}"
        elif 'stages' in s:
            st_ = '、'.join(f"{r}: {v.get('n')} 对 {v.get('seconds_per_pair')} s/对" for r, v in s['stages'].items())
            info = f"评测 {s.get('elapsed_seconds')} s（{st_}）"
        else: info = '（summary 未取回本地）'
        rows.append(f"| {k} | {j.get('wallH')} h（{j.get('pushedAt', '')[11:16]}→{j.get('endedAt', '')[11:16]}Z） | {info} |")
    elif j.get('status'):
        rows.append(f"| {k} | {j.get('status')}（{j.get('pushedAt', '')[11:16]}Z 推出） | 在跑 |")
    else:
        rows.append(f"| {k} | 未推 | 已登记 |")
rows.append(f"| 合计（新号 B，已完成） | ≈{tot:.2f} h / 18 | 老号累计 ≈23.4 h / 24 见上表 |")
R = block(R, 'sec7', '\n'.join(rows), r'^## 8\. ')
# ---- §8 新号产出 ----
files = "- 新号（§6.9–6.10）：代码 `train/lab/`（`ssm_ops`/`variants`/`train_job`/`eval_job`/`metrics_suite`/`inception_artfid`，`PARITY.md`）、`train/mklab.py`（notebook 生成器）、`train/nbsim.py`、`train/seed_pair3.py`、`train/abl_e3.py`、`train/lab/abl_train_compare.py`（消融训练曲线对照）、`train/mkreport_lab.py`（本节生成器）；结果 `seed_pair3.md/.json/_curves.svg`、`abl_b_train.md/.json/_curves.svg`、`abl_e3.md`/`abl_e3_table.md`/`abl_e3_summary.json`/`abl_e3_curves.svg`；原始物 `results/r2/raw/lab-*/artifacts/`（summary.json / losses.json / metrics_r*.json，调度器取回）；Kaggle（新号，均私有）：" + '、'.join(sorted(jobs)) + "。"
R = block(R, 'sec8', files, r'\Z', before=True) if '## 8. ' in R else R
open(os.path.join(O, 'REPORT.md'), 'w').write(R)
print('REPORT.md written', len(R), 'chars; jobs', len(jobs), 'total lab wallH', round(tot, 3))
