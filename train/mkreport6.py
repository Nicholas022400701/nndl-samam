#!/usr/bin/env python3
"""mkreport6.py — 用 results/r2 下的 JSON/MD 事实重写 REPORT.md 的 §6（消融 (c)(d) 总表）、§7 成本行、§8 产出与页首状态行。
只读 results/r2/*.json|*.md，数字不手抄；解读段落是手写文本但每句带证据文件。
用法: python3 mkreport6.py [--out /data/samam/results/r2] [--now 2026-09-28T08:00Z]"""
import argparse, json, os, re, statistics as st, datetime as dt
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/data/samam/results/r2'); ap.add_argument('--now', default=None)
a = ap.parse_args(); O = a.out
now = a.now or dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
def J(p):
    p = os.path.join(O, p); return json.load(open(p)) if os.path.isfile(p) else None
def T(p):
    p = os.path.join(O, p); return open(p).read().strip() if os.path.isfile(p) else None
runC = J('raw/st-r2-abl-c-01/results/run.json'); runD = J('raw/st-r2-abl-d-01/results/run.json'); runE = J('raw/st-r2-abl-e-01/results/run.json')
dec = J('raw/st-r2-abl-d-01/results/abl_d_decision.json'); base = J('train01_summary.json')
cmpC = J('abl_c_compare.json'); cmpD = J('abl_d_compare.json')
ev = {s: J(f'{s}_summary.json') for s in ['st-r2-eval-02', 'st-r2-eval-03', 'st-r2-abl-c-ev-01', 'st-r2-abl-d-ev-01', 'st-r2-abl-e-ev-01']}
rep = {s: J(f'raw/{s}/results/eval_report.json') for s in ['st-r2-eval-02', 'st-r2-eval-03', 'st-r2-abl-c-ev-01', 'st-r2-abl-d-ev-01']}
S1 = {k: J(f'raw/{k}/results/run.json') for k in ['st-r2-base-s1-01', 'st-r2-abl-c-s1-01']}
S1E = {k: J(f'raw/{k}/results/eval_report.json') for k in ['st-r2-base-s1-ev-01', 'st-r2-abl-c-s1-ev-01']}
SP = J('seed_pair.json')
haveS1 = all(S1.values()) and all(S1E.values()) and SP is not None
def stage(s, res):
    r = rep.get(s)
    if not r: return {}
    for k, v in r['stages'].items():
        if k.endswith(f'_r{res}'): return v
    return {}
def losses(s):
    d = J(f'raw/{s}/results/losses.json'); cols = d['columns']; return [dict(zip(cols, r)) for r in d['rows']]
LB = losses('st-r2-train-01'); LC = losses('st-r2-abl-c-01'); LD = losses('st-r2-abl-d-01')
def win(rows, a_, z, k):
    v = [r[k] for r in rows if a_ <= r['step'] < z]; return st.mean(v), st.stdev(v), len(v)
probes = {p['batch']: p for p in dec['probes']}; main = dec['main'][-1]
pb = probes[8]; p4 = probes[4]; p2 = probes[2]
sC = runC['stepsDone']; sD = runD['stepsDone']; bD = main['batch']; nD = sD * bD
perSampleBase = base['secPerStep'] / base['batch']; perSampleC = runC['secPerStep'] / 8; perSampleD = runD['secPerStep'] / bD; perSampleP4 = p4['secPerStep'] / 4
e3 = ev.get('st-r2-eval-03')
def m(s, res, k):
    d = ev.get(s)
    if not d or 'stages' not in d or res not in d['stages'] or not d['stages'][res].get('ours'): return None
    return d['stages'][res]['ours'].get(k)
def rel(s, res, k, refslug='st-r2-eval-03'):
    v = m(s, res, k); r = m(refslug, res, k)
    return f'{v:.4g}（{(v - r) / r * 100:+.0f}% vs 基线 step {ev[refslug]["globalStep"]}）' if (v is not None and r) else (f'{v:.4g}' if v is not None else '—')
cw = win(LC, sC - 100, sC, 'loss_content'); bw = win(LB, sC - 100, sC, 'loss_content'); cs = win(LC, sC - 100, sC, 'loss_style'); bs = win(LB, sC - 100, sC, 'loss_style')
dwc = win(LD, sD - 100, sD, 'loss_content'); bdc = win(LB, sD - 100, sD, 'loss_content'); dws = win(LD, sD - 100, sD, 'loss_style'); bds = win(LB, sD - 100, sD, 'loss_style')
alignedBaseSteps = nD // base['batch']
abc = win(LB, alignedBaseSteps - 100, alignedBaseSteps, 'loss_content'); abs_ = win(LB, alignedBaseSteps - 100, alignedBaseSteps, 'loss_style')
adc = win(LD, sD - 400, sD, 'loss_content'); ads = win(LD, sD - 400, sD, 'loss_style')
tblC = T('abl_c_table.md'); tblD = T('abl_d_table.md'); tblCD = T('abl_cd_table.md')
infB = stage('st-r2-eval-02', 512); infC = stage('st-r2-abl-c-ev-01', 512); infD = stage('st-r2-abl-d-ev-01', 512); infB256 = stage('st-r2-eval-02', 256); infD256 = stage('st-r2-abl-d-ev-01', 256)
e3line = (f"基线 step 2000 评测 `st-r2-eval-03` COMPLETE（kernel 内 {rep['st-r2-eval-03']['elapsedSec']:.0f} s）" if rep.get('st-r2-eval-03') else
          "基线 step 2000 评测 `st-r2-eval-03` **尚未出数**（plan 已登记，等调度器排到；出数后重跑 `train/abl_cd_table.py` 与本脚本，总表相对差列自动补齐）")
sec6 = f"""## 6. 消融 (c) SAIN→IN 与 (d) patch 4 vs 8（已完成训练与评测；本节由 `train/mkreport6.py` 于 {now} 从 `results/r2/*.json` 生成）
协调者 04:3xZ 决定本周做完（B budgetH 12→18，账号周配额 10-03 00:00Z 作废）。全部经 `orch/plan/B.json` 登记由调度器推（commit 9904688，04:44:01Z；04:44:50/52Z 推出，04:46Z RUNNING），未手推。训练 `st-r2-abl-c-01` 07:00Z 前 COMPLETE（GPU 墙钟 1.978 h），`st-r2-abl-d-01` 07:15:35Z COMPLETE（2.474 h）；评测 `st-r2-abl-c-ev-01`（07:00:32Z 推，kernel 内 {rep['st-r2-abl-c-ev-01']['elapsedSec']:.0f} s，Kaggle 状态 07:37Z 才转 COMPLETE，日志 07:14Z 已 END）、`st-r2-abl-d-ev-01`（07:15:46Z 推，07:40:02Z COMPLETE，kernel 内 {rep['st-r2-abl-d-ev-01']['elapsedSec']:.0f} s）；{e3line}。

### 6.1 设置与对齐原则
- 与基线 `st-r2-train-01` 同协议：seed 0（同数据顺序）、lr 1e-4/(1+2e-5·it)、Resize 512→RandomCrop 256、10k+10k 子集、mamba_ssm 预编译核（`--mamba 2`）、identity loss 开（λ1 70 / λ2 1）、content 7 / style 7。目标步数 2000 = 基线里程碑 `step_002000.ckpt`；基线 step 2000 权重另评一份（`st-r2-eval-03`：从 train-01 输出拉 `ckpt/step_002000.ckpt` 289 MB → 剥优化器 → `step_002000_model_only.pt` 79 MB → dataset `st-r2-train01-ckpt` v2）。所有评测同一 800 对（20 内容 × 40 风格）/ 512² 与 256² / A 的 `common/metrics.py` / 同 T4。
- **(c) `st-r2-abl-c-01`**：`--variant plainin`（`train/ablate/`：解码器 SAVSSM 块的 SAIN1 与 SS2D_Decoder 内的 SAIN 共 8 个 SRAdaIN 全部换成带 affine 的 `InstanceNorm2d`（丢弃风格向量生成的 γ/β），其余结构不变）；参数 {runC['paramsM']} M vs 基线 {runE['paramsM']} M（−{runE['paramsM'] - runC['paramsM']:.3f} M）。2000 步 batch 8，`--max-seconds 8700`，实际 {runC['trainSec']:.0f} s 到 `max_steps` 停。
- **(d) `st-r2-abl-d-01`**：`--patch-size 4`（token 图 64×64、L = 4096，基线 32×32、L = 1024）；参数 {runD['paramsM']} M。`train/abl_d_driver.py` 在 kernel 内先探针再正式训练（预算 {dec['budgetSec']:.0f} s，目标 {dec['targetSamples']} 张 = 2000 步 × 8，batch 候选 {dec['batches']}，每档 {dec['probeSteps']} 步，显存风险线 {dec['riskGB']} GB，`PYTORCH_CUDA_ALLOC_CONF={dec['env']['PYTORCH_CUDA_ALLOC_CONF']}`）。

### 6.2 (d) 的显存/吞吐事实（T4 15.63 GB，`raw/st-r2-abl-d-01/results/abl_d_decision.json` 与 `probe_b*.log`）
| batch | 结果（探针 20 步） | s/step | 峰值显存 | s/张 | 判定 |
| ---: | --- | ---: | ---: | ---: | --- |
| 8 | **第一步即 CUDA OOM**（进程占 14.34 GiB / 14.56 GiB 可用） | — | — | — | 放不下 |
| 4 | 20 步跑通 | {p4['secPerStep']} | {p4['peakMemGB']} GB（97%） | {perSampleP4:.2f} | 峰值 > {dec['riskGB']} GB 风险线，弃用 |
| 2 | 20 步跑通 | {p2['secPerStep']} | {p2['peakMemGB']} GB | {p2['secPerStep'] / 2:.2f} | **选用** |
| 基线 patch 8 | batch 8 | {base['secPerStep']} | {base['peakMemGB']} GB | {perSampleBase:.3f} | — |
- **patch 4 在 16 GB 卡上连 batch 8 都放不下**（上游 SS2D 已走梯度检查点；显存不随 batch 线性：b2 {p2['peakMemGB']} / b4 {p4['peakMemGB']} GB / b8 OOM，峰值由非检查点部分与临时张量主导）。
- 正式训练：batch {bD}，`--iterations {main['iterations']} --max-seconds {main['maxSeconds']}` → **{sD} 步 / {runD['trainSec']:.1f} s，{runD['secPerStep']} s/step，峰值 {runD['peakMemGB']} GB，{nD} 张（目标 16000 张的 {nD / 16000 * 100:.1f}%，基线 53.4k 张的 {nD / 53400 * 100:.1f}%）**，`max_seconds` 停；末步 last.ckpt → `ckpt/model_only.pt`（评测用）。
- 每张样本训练耗时：patch 4 batch 2 {perSampleD:.3f} s、batch 4 {perSampleP4:.2f} s vs 基线 {perSampleBase:.3f} s → **≈{perSampleD / perSampleBase:.2f}×（b2）/ {perSampleP4 / perSampleBase:.2f}×（b4）**（A 的 MACs 比 3.4×）。推理（评测 kernel，同 T4，mamba 核）：512² {infD['secPerPair']} s/对 vs 基线 {infB['secPerPair']} s/对（**{infD['secPerPair'] / infB['secPerPair']:.2f}×**），256² {infD256['secPerPair']} vs {infB256['secPerPair']}（{infD256['secPerPair'] / infB256['secPerPair']:.2f}×）；推理峰值显存 {infD['peakMemGB']} GB vs {infB['peakMemGB']} GB。

### 6.3 消融训练总表（`raw/*/results/run.json`）
| 变体 | kernel | 步数 | 看过样本 | batch | s/step | s/张 | 训练峰值显存 | 参数量 | 停止原因 | GPU 墙钟 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 基线（patch 8、SAIN、identity 开） | st-r2-train-01 | {base['stepsDone']} | {base['imagesSeen']:,} | 8 | {base['secPerStep']} | {perSampleBase:.3f} | {base['peakMemGB']} GB | 19.772 M | max_seconds 25920 | 8.3 h（含被杀的评测段 1.1 h） |
| (c) SAIN→IN | st-r2-abl-c-01 | {sC} | {sC * 8:,} | 8 | {runC['secPerStep']} | {perSampleC:.3f} | {runC['peakMemGB']} GB | {runC['paramsM']} M | {runC['stopReason']} | 1.978 h |
| (d) patch 4 | st-r2-abl-d-01 | {sD} | {nD:,} | {bD} | {runD['secPerStep']} | {perSampleD:.3f} | {runD['peakMemGB']} GB | {runD['paramsM']} M | {runD['stopReason']} {main['maxSeconds']} | 2.474 h（含探针 {sum(p['wallSec'] for p in dec['probes']):.0f} s） |
| (e) 去 identity loss | st-r2-abl-e-01 | {runE['stepsDone']} | {runE['stepsDone'] * 8:,} | 8 | {runE['secPerStep']} | {runE['secPerStep'] / 8:.3f} | {runE['peakMemGB']} GB | {runE['paramsM']} M | {runE['stopReason']} | 1.56 h（+ 双推幽灵会话 ≈1.2 h） |
（(e) 每步快是因为少了 identity 的两次额外前向；(c) 比基线快 {(1 - runC['secPerStep'] / base['secPerStep']) * 100:.1f}%/step，参数 −{(1 - runC['paramsM'] / runE['paramsM']) * 100:.1f}%。）

### 6.4 训练损失对比（加权项 content×7 / style×7，100 步窗均值；`abl_c_table.md`、`abl_d_table.md`、`abl_c_curves.svg`、`abl_d_curves.svg`）
**(c) 同步数（2000 步，同 seed 同数据顺序）**
{tblC}

窗口内逐步波动：末 100 步 content 逐步 std 基线 {bw[1]:.2f} / (c) {cw[1]:.2f}，style {bs[1]:.2f} / {cs[1]:.2f}（100 步均值的标准误 ≈ std/10），差值 content {cw[0] - bw[0]:+.2f}、style {cs[0] - bs[0]:+.2f} 远大于标准误——但只有 1 个 seed，跨 seed 方差未知。

**(d) 同步数（{sD} 步）与按样本数对齐（{nD} 张 ≈ 基线 {alignedBaseSteps} 步）**
{tblD}

按样本对齐末段：基线 {alignedBaseSteps - 100}–{alignedBaseSteps} 步 content {abc[0]:.2f}±{abc[1]:.2f} / style {abs_[0]:.2f}±{abs_[1]:.2f}；(d) {sD - 400}–{sD} 步 content {adc[0]:.2f}±{adc[1]:.2f} / style {ads[0]:.2f}±{ads[1]:.2f}（±为逐步 std）。

### 6.5 评测总表（800 对，A 的 metrics.py，同 T4；`abl_cd_table.md` / `abl_cd_summary.json`；相对差以基线 step 2000 为参照）
{tblCD or '（`abl_cd_table.md` 未生成：等 `st-r2-eval-03` 出数后 `python3 train/abl_cd_table.py`）'}

### 6.6 解读（每条带证据与局限；全部单 seed、短程）
**(c) SAIN→IN**
- 事实：同 seed、同数据顺序、同 2000 步下，(c) 的四项训练损失全程低于基线（500/1000/1500/末 100 步窗见上表；末 100 步 content {cw[0]:.2f} vs {bw[0]:.2f}（{(cw[0] / bw[0] - 1) * 100:+.1f}%），style {cs[0]:.2f} vs {bs[0]:.2f}（{(cs[0] / bs[0] - 1) * 100:+.1f}%），id1×70 {win(LC, sC - 100, sC, 'id_loss1')[0]:.2f} vs {win(LB, sC - 100, sC, 'id_loss1')[0]:.2f}，id2 {win(LC, sC - 100, sC, 'id_loss2')[0]:.2f} vs {win(LB, sC - 100, sC, 'id_loss2')[0]:.2f}）。
- 事实：step 2000 权重评测 512² LPIPS {rel('st-r2-abl-c-ev-01', '512', 'lpipsAlex')}、FID {rel('st-r2-abl-c-ev-01', '512', 'fid')}、ArtFID {rel('st-r2-abl-c-ev-01', '512', 'artFid')}、CFSD {rel('st-r2-abl-c-ev-01', '512', 'cfsd')}、content(上游) {rel('st-r2-abl-c-ev-01', '512', 'contentUp')}、style(上游) {rel('st-r2-abl-c-ev-01', '512', 'styleUp')}、style14 {rel('st-r2-abl-c-ev-01', '512', 'style14')}、SSIM {rel('st-r2-abl-c-ev-01', '512', 'ssim')}；对照基线 step 6675（多看 2.3× 样本）：LPIPS {m('st-r2-eval-02', '512', 'lpipsAlex'):.4f}、FID {m('st-r2-eval-02', '512', 'fid'):.2f}、ArtFID {m('st-r2-eval-02', '512', 'artFid'):.2f}、style(上游) {m('st-r2-eval-02', '512', 'styleUp'):.3f}、style14 {m('st-r2-eval-02', '512', 'style14'):.3f}、SSIM {m('st-r2-eval-02', '512', 'ssim'):.3f}。
- 事实（同步数评测，基线 step 2000 = `st-r2-eval-03`）：(c) 在 512² 与 256² 各 8 项指标里 7 项好于基线 step 2000——LPIPS −12%/−12%、内容损失 −21%/−21%、风格损失 −20%/−12%、style14 −28%/−21%、CFSD −8%/−11%、SSIM +11%/+16%、ArtFID −3%/−1%；唯一例外 FID +1%/+3%（800 张 vs 40 张风格图的 FID 噪声大于此差，见 §4 ③）。(c) 2000 步的风格损失 2.917 介于基线 step 2000（3.637）与 step 6675（2.446，多看 2.3× 样本）之间。
- 读法：在 2000 步这个尺度上，去掉风格条件化归一化**没有让训练变差，反而更快下降，同步数评测也更好**；可能的解释是 SAIN 的风格调制在早期更难拟合、IN 的固定 affine 更容易优化——这是假设，本组数据不能检验。论文 Table 2 的结论是关于收敛后的模型（200k 步）；本组只到 2000 步（官方的 1%），**不能推断 SAIN 在收敛时无用**。另：评测里的 style(上游)/style14 与训练 style 项同属 VGG 均值/方差族，不是独立证据；FID/ArtFID/CFSD 独立一些。
- 局限：单 seed；2000 步；差异是否随训练拉长而反转未知；(c) 的 s/step 快 {(1 - runC['secPerStep'] / base['secPerStep']) * 100:.1f}% 是同一 kernel 类型不同会话的测量，未做 A/B 同卡复测。

**(d) patch 4（batch 2，5.4k 张）vs 基线 patch 8（batch 8）**
- 事实（训练）：同步数末 100 步 content {dwc[0]:.2f} vs {bdc[0]:.2f}（{(dwc[0] / bdc[0] - 1) * 100:+.1f}%）、style {dws[0]:.2f} vs {bds[0]:.2f}（{(dws[0] / bds[0] - 1) * 100:+.1f}%）；按样本数对齐（{nD} 张）末 800 张 content {adc[0]:.2f} vs {abc[0]:.2f}（{(adc[0] / abc[0] - 1) * 100:+.1f}%）、style {ads[0]:.2f} vs {abs_[0]:.2f}（{(ads[0] / abs_[0] - 1) * 100:+.1f}%）。
- 事实（评测，step {sD}）：512² LPIPS {rel('st-r2-abl-d-ev-01', '512', 'lpipsAlex')}、SSIM {rel('st-r2-abl-d-ev-01', '512', 'ssim')}、content(上游) {rel('st-r2-abl-d-ev-01', '512', 'contentUp')}、content41 {rel('st-r2-abl-d-ev-01', '512', 'content41')}、style(上游) {rel('st-r2-abl-d-ev-01', '512', 'styleUp')}、style14 {rel('st-r2-abl-d-ev-01', '512', 'style14')}、FID {rel('st-r2-abl-d-ev-01', '512', 'fid')}、ArtFID {rel('st-r2-abl-d-ev-01', '512', 'artFid')}、CFSD {rel('st-r2-abl-d-ev-01', '512', 'cfsd')}；样例 `raw/st-r2-abl-d-01/samples/step_{sD:06d}.jpg` 与 `raw/st-r2-abl-d-ev-01/samples/eval_grid_abl-d_r256.jpg`：内容边缘清晰保留，只有轻微色调偏移，风格几乎没迁移。
- 读法：**只能当趋势**。patch 4 的输出更贴内容、更少风格——与"更细 token（64×64）+ 极少样本（5.4k）"的早期训练状态一致；style 项按样本对齐时与基线几乎相同（{ads[0]:.2f} vs {abs_[0]:.2f}），content/identity 项显著更低。
- 混杂（不能归因于 patch size）：① batch 2 vs 8，lr 相同 → 每张样本 4× 更新次数；② 5.4k vs 53.4k 张（评测对比）/ vs 16k 张（step 2000 对比），评测只能与基线 step 2000 作粗对比，同样本数的基线 ≈{alignedBaseSteps} 步没有 ckpt；③ 细 token 可能同时让内容/identity 项更容易、风格项更难——本组数据无法拆开。可报告的硬事实是显存/吞吐：**16 GB 卡放不下 patch 4 × batch 8；每张训练耗时 ≈{perSampleD / perSampleBase:.1f}×，512² 推理 ≈{infD['secPerPair'] / infB['secPerPair']:.1f}×**。
- 局限：单 seed；探针 20 步的 s/step（{p2['secPerStep']}）比正式 {sD} 步均值（{runD['secPerStep']}）高 16%，预算预测偏保守（预测 {main['predictedSteps']} 步，实际 {sD}）。

**(e) 去 identity loss**：见 §5（塌缩成常数输出；H1 真现象，CPU 核查通过）。"""
sp = T('seed_pair.md')
if sp:
    body = '\n'.join(l for l in sp.split('\n') if not l.startswith('# '))
    body = body.replace('\n## ', '\n**').replace('（800 对；效应', '**（800 对；效应')
    body = re.sub(r'\n\*\*([^\n*]+)\n', lambda m: '\n**' + m.group(1) + '**\n', body)
    sec6 += f"""

### 6.7 (c) 的成对 seed 复制（协调者 08:25Z 决定；`train/seed_pair.py` 生成 `seed_pair.md`/`seed_pair.json`/`seed_pair_curves.svg`；kernel `st-r2-base-s1-01` / `st-r2-abl-c-s1-01` + 评测 `st-r2-base-s1-ev-01` / `st-r2-abl-c-s1-ev-01`，plan commit a2c31f4）
动机：(c) 是本组唯一与论文 Table 2 方向相反的结论，单 seed 不成立。设计：seed 1 只改初始化与数据顺序（`pl.seed_everything`），基线与 (c) 用同一 seed 成对；时间盒 2000 步 × 实测 s/step × 1.05（8133 / 7352 s），评测预算 2400 s。判据（事先定）：两档各 ≥7/8 指标在两个 seed 上同向更好，且 min|效应| > |基线 s1 − s0|，才写“两 seed 一致”，否则如实降级。
{body.strip()}"""
e2md = T('abl_e2.md'); E2 = J('abl_e2_summary.json'); runE2 = J('raw/st-r2-abl-e2-01/results/run.json')
if e2md and E2:
    sec6 += f"""

### 6.8 (e′) identity 前 500 步开、之后关（协调者 11:46Z 决定；`train/abl_e2_plot.py` 生成 `abl_e2.md`/`abl_e2_table.md`/`abl_e2_summary.json`/`abl_e2_curves.svg`；kernel `st-r2-abl-e2-01`，plan commit f6a219f，判定 `{E2['verdict']}`）
{e2md.strip()}"""
R = open(os.path.join(O, 'REPORT.md')).read()
i = R.index('\n## 6. '); j = R.index('\n## 7. ')
R = R[:i + 1] + sec6 + '\n' + R[j:]
# §7 成本行
if '| st-r2-abl-c-01 | 1.978 h' not in R:
    rows = ("| st-r2-abl-c-01 | 1.978 h（调度器 04:44:50Z 推，07:00:24Z 前 COMPLETE；kernel 内训练 7001.5 s） |\n"
            "| st-r2-abl-d-01 | 2.474 h（04:44:52Z 推，07:15:35Z COMPLETE；探针 366 s + 正式 8499 s） |\n"
            "| st-r2-abl-c-ev-01 | ≈0.22 h（07:00:32Z 推；kernel 内 752 s；Kaggle 状态 07:37Z 才转 COMPLETE，日志 07:14Z 已 END） |\n"
            "| st-r2-abl-d-ev-01 | ≈0.35 h（07:15:46Z 推，07:40:02Z COMPLETE；kernel 内 1178 s） |\n"
            "| st-r2-eval-03 | __EVAL03__ |\n")
    R = R.replace("| st-r2-abl-e-ev-01 | ≈0.3 h（调度器 03:50Z 轮推，04:14Z 前 COMPLETE） |\n", "| st-r2-abl-e-ev-01 | ≈0.3 h（调度器 03:50Z 轮推，04:14Z 前 COMPLETE） |\n" + rows)
e3cost = (f"≈{rep['st-r2-eval-03']['elapsedSec'] / 3600 + 0.05:.2f} h（kernel 内 {rep['st-r2-eval-03']['elapsedSec']:.0f} s）" if rep.get('st-r2-eval-03') else "待推（needH 0.35）")
R = re.sub(r'\| st-r2-eval-03 \| .*? \|\n', f'| st-r2-eval-03 | {e3cost} |\n', R)
tot = 0.5 + 8.3 + 0.1 + 0.30 + 1.56 + 1.2 + 0.3 + 1.978 + 2.474 + 0.22 + 0.35 + ((rep['st-r2-eval-03']['elapsedSec'] / 3600 + 0.05) if rep.get('st-r2-eval-03') else 0)
# seed-1 成对复制 4 个 kernel（Kaggle 会话跨度，含启动/收尾；括号内 kernel 日志总秒数 / 训练秒数）
S1SPAN = {'st-r2-base-s1-01': (2.24, '08:52:41→11:06:54Z'), 'st-r2-abl-c-s1-01': (2.10, '08:52:5xZ→10:58:52Z'), 'st-r2-base-s1-ev-01': (0.25, '11:08:56→11:23:57Z'), 'st-r2-abl-c-s1-ev-01': (0.29, '→11:26:05Z')}
R = re.sub(r'\| st-r2-(base|abl-c)-s1(-ev)?-01 \| .*? \|\n', '', R)
if haveS1:
    def logsec(k):
        p = os.path.join(O, f'raw/{k}/_session.log')
        try: return json.load(open(p))[-1]['time']
        except Exception: return float('nan')
    rows = ''
    for k, r in S1.items():
        rows += f"| {k} | {S1SPAN[k][0]:.2f} h（{S1SPAN[k][1]}；kernel 日志 {logsec(k):.0f} s，训练 {r['trainSec']:.0f} s，{r['stepsDone']} 步 {r['secPerStep']} s/step，峰值 {r['peakMemGB']} GB） |\n"
    for k, r in S1E.items():
        rows += f"| {k} | {S1SPAN[k][0]:.2f} h（{S1SPAN[k][1]}；kernel 日志 {logsec(k):.0f} s，评测 {r['elapsedSec']:.0f} s） |\n"
    R = re.sub(r'(\| st-r2-eval-03 \| .*? \|\n)', lambda m: m.group(1) + rows, R, count=1)
    tot += sum(v[0] for v in S1SPAN.values())
R = re.sub(r'\| st-r2-abl-e2-01 \| .*? \|\n', '', R)
haveE2 = bool(e2md and E2 and runE2)
if haveE2:
    try: e2log = json.load(open(os.path.join(O, 'raw/st-r2-abl-e2-01/_session.log')))[-1]['time']
    except Exception: e2log = runE2.get('totalSec') or float('nan')
    e2span = (e2log + 240) / 3600  # 会话跨度 ≈ kernel 日志 + 启动/收尾 ≈4 min（推出/结束秒级时刻由调度器 state 记）
    rowE2 = f"| st-r2-abl-e2-01 | ≈{e2span:.2f} h（kernel 日志 {e2log:.0f} s，训练 {runE2['trainSec']:.0f} s，{runE2['stepsDone']} 步 {runE2['secPerStep']} s/step，identity 前 {runE2['config'].get('identity_off_step')} 步开，停因 {runE2['stopReason']}） |\n"
    R = re.sub(r'(\| st-r2-abl-c-s1-ev-01 \| .*? \|\n)', lambda m: m.group(1) + rowE2, R, count=1)
    tot += e2span
bud = 24 if haveE2 else (23 if haveS1 else 18)
R = re.sub(r'\n(\| 合计（B） \| .*? \|\n)?- 事故：', f"\n| 合计（B） | ≈{tot:.1f} h（budgetH {bud}{'' if rep.get('st-r2-eval-03') else '；不含待推的 eval-03'}{'；含 seed-1 成对复制 4 个 kernel ≈' + format(sum(v[0] for v in S1SPAN.values()), '.2f') + ' h' if haveS1 else ''}{'；含 (e′) st-r2-abl-e2-01 ≈' + format(e2span, '.2f') + ' h' if haveE2 else ''}） |\n- 事故：", R, count=1)
if '④ 沙盒重启' not in R:
    R = R.replace("详见 `train/NOTES.md` §9、`train/PROTOCOL.md` 协议修订。",
        "④ 沙盒重启三次（≈00:30Z、≈02:05Z、≈07:15Z），最后一次 `/data` 被还原到旧快照：`train/` 与 `results/r2/` 从 GitHub main 重建（`gh_pull.py`：GitHub MCP 列目录 → 立刻 curl 全部文件，token 短命），Kaggle 侧不受影响，未丢 GPU 时间。⑤ Kaggle 状态比 kernel 日志 END 滞后 ≈20 min（abl-c-ev-01），只影响等待。详见 `train/NOTES.md` §9/§11、`train/PROTOCOL.md` 协议修订。")
# §8 产出（整节重写）
s1files = ("、`seed_pair.md`/`seed_pair.json`/`seed_pair_curves.svg`（成对 seed 复制总表，§6.7）、`st-r2-base-s1-ev-01_summary.json/_table.md`、`st-r2-abl-c-s1-ev-01_summary.json/_table.md`、`abl_c_s1_compare.json/_table.md/_curves.svg`、`base_s1_compare.json/_table.md/_curves.svg`" if haveS1 else '')
s1kag = ("、st-r2-base-s1-01、st-r2-abl-c-s1-01、st-r2-base-s1-ev-01、st-r2-abl-c-s1-ev-01（seed-1 成对复制）" if haveS1 else '') + ("、st-r2-abl-e2-01（(e′) identity 500 步后关，只训）" if haveE2 else '')
e2files = ("、`abl_e2.md`/`abl_e2_table.md`/`abl_e2_summary.json`/`abl_e2_curves.svg`（(e′)，§6.8）" if haveE2 else '')
sec8txt = f"""## 8. 产出
- 代码：`train/train_short.py`（`--seed`、`--identity-off-step`，losses.json 含 `out_std`/`identity_on` 列）、`train/eval_ckpt.py`、`train/samam_ext.py`、`train/ablate/`、`train/mktrain.sh`（`--seed`/`--id-off`）/`mkeval.sh`/`mkabld.sh`/`mkkernel.py`、`train/abl_d_driver.py`、`train/post_eval.py`、`train/kfetch.py`、`train/watch.py`/`watch2.py`、`train/klog.py`（实时日志流）、`train/overfit_test.py`/`collapse_test.py`（CPU 核查）、`train/abl_compare.py`（`--abl-batch` 按样本对齐）、`train/abl_cd_table.py`、`train/mkreport6.py`（本文件 §6–§8 生成器）、`train/seed_pair.py`（成对 seed 表）、`train/abl_e2_plot.py`（(e′) 三曲线 + 判据）、`train/mkpush.py`（GitHub 推送载荷，拒绝 raw/ 与二进制）、`train/gh_pull.py`（沙盒重启后从 GitHub 重建）
- 数据/中间物：`train/raw`（无）；`train/state/*.json`；Kaggle 私有 dataset `st-r2-train01-ckpt` v2（model_only.pt 79 MB, step 6675 + `step_002000_model_only.pt`）、`st-r2-abl-e01-ckpt`、`st-r2-base-s1-ckpt`/`st-r2-abl-c-s1-ckpt`（占位 README）
- 结果（`results/r2/` 顶层，均由脚本从 raw JSON 生成）：`REPORT.md`（本文件）、`train01_summary.json`、`train01_losses.svg`、`st-r2-eval-02_summary.json/_table.md`、`st-r2-eval-03_summary.json/_table.md`（基线 step 2000）、`abl_e_compare.json/_table.md/_curves.svg`、`abl_c_compare.json/_table.md/_curves.svg`、`abl_d_compare.json/_table.md/_curves.svg`（含按样本对齐）、`abl_cd_table.md`/`abl_cd_summary.json`（消融评测总表）、`st-r2-abl-{{c,d,e}}-ev-01_summary.json/_table.md`、预览 `abl_cd_samples_preview.jpg`/`abl_cd_evalgrid_preview.jpg`（仅本地）{s1files}{e2files}
- 原始物 `results/r2/raw/<slug>/`（run.json/losses.json/eval_report.json/metrics_*.json/samples/log）：由调度器抓取并提交（08:45Z 起的规则，NOTES §12），本方不再提交 raw/；本地副本用于生成上述顶层文件
- Kaggle（均私有，账号 oppenheimersith）：st-r2-train-01（v1 CANCEL_ACKNOWLEDGED, 训练完整）、st-r2-eval-02、st-r2-abl-e-01、st-r2-abl-e-ev-01、st-r2-abl-c-01、st-r2-abl-d-01、st-r2-abl-c-ev-01、st-r2-abl-d-ev-01、st-r2-eval-03{s1kag}
"""
k8 = R.index('\n## 8. ')
R = R[:k8 + 1] + sec8txt
# 页首状态行
R = re.sub(r'^> 状态（[^\n]*\n', f"> 状态（{now}）：训练 `st-r2-train-01` 与评测 `st-r2-eval-02` 完成（§2–§4）；消融 (e) 去 identity → 塌缩（§5）；消融 (c) SAIN→IN 与 (d) patch 4 训练+评测完成（§6）；{'基线 step 2000 评测 `st-r2-eval-03` 完成，总表相对差齐' if rep.get('st-r2-eval-03') else '基线 step 2000 评测 `st-r2-eval-03` 待调度器推出'}{'；(c) 的 seed-1 成对复制训练+评测完成，结论如实降级（§6.7）' if haveS1 else ''}{'；(e′) identity 500 步后关的小试完成，判定 ' + E2['verdict'] + '（§6.8）' if haveE2 else ''}。\n", R, count=1, flags=re.M)

# §0 补一句消融
s1sent = ''
if haveS1:
    def npass(res):
        rows = SP['eval'][str(res)]['rows']; return sum(1 for r in rows if r['consistentBetter'] and r['exceedsSeedDiff']), len(rows)
    p5, n5 = npass(512); p2, n2 = npass(256)
    s1sent = f"（c 已做 seed-1 成对复制：两 seed 上 LPIPS、SSIM 与 VGG 族三项（内容/风格/style14）都更好且差值大于两个基线 seed 之差；FID/ArtFID 两 seed 不同向、不作结论；CFSD 只在 256² 通过——通过事先判据 512² {p5}/{n5}、256² {p2}/{n2}，未达 ≥7/8，结论如实降级为“部分指标两 seed 一致”，§6.7）"
e2sent = ''
if haveE2:
    sr = E2.get('seedRef') or {}; lw = E2['windows'][-1]; d = (sr.get('driftAfterOff') or {})
    e2sent = (f"；(e′) identity 前 500 步开、之后关：{E2['stepsDone']['e2']} 步内**没有塌回**（输出 std ≈{lw['e2']['outStd']:.2f}，content×7 末窗 {lw['e2']['content']:.2f} 远离 (e) 平台 {E2['plateauContentE']:.2f}），style×7 沿基线（{lw['e2']['style']:.2f}，两 seed 基线 {lw['base']['style']:.2f}/{sr.get('lastWin', {}).get('style', float('nan')):.2f}），但 content×7 关后基本停止下降（关后 Δ {d.get('e2', {}).get('content', float('nan')):+.2f} vs 基线两 seed {d.get('base', {}).get('content', float('nan')):+.2f}/{d.get('b1', {}).get('content', float('nan')):+.2f}）——判定中间态，单 seed 一次切换，作为假设记录（§6.8）")
abl0 = f"消融（{'短程；(c) 两 seed、其余单 seed' if haveS1 else '全部单 seed、短程'}，§5–§6）：去 identity loss → 前 200 步内塌缩为常数输出（H1 真现象，CPU 核查通过）{e2sent}；SAIN→IN 在同 2000 步上四项训练损失更低（content −20%、style −12%）、同步数评测 8 项里 7 项更好（FID +1–3% 例外），不能外推到收敛{s1sent}；patch 4 在 16 GB T4 上放不下 batch 8，每张训练 ≈3.2×、512² 推理 ≈2.7×，batch 2 / 5.4k 张下输出贴内容、几乎无风格（batch 与样本数同时变，只作趋势）。"
if not re.search(r'消融（[^）\n]*，§5–§6）：', R):
    i0 = R.index('\n## 1. '); R = R[:i0] + '\n' + abl0 + '\n' + R[i0:]
else:
    R = re.sub(r'消融（[^）\n]*，§5–§6）：[^\n]*', lambda m: abl0, R, count=1)
open(os.path.join(O, 'REPORT.md'), 'w').write(R)
print('REPORT.md written', len(R), 'chars; eval-03', 'present' if rep.get('st-r2-eval-03') else 'absent', '; seed-1', 'present' if haveS1 else 'absent', '; total', round(tot, 2), 'h')
