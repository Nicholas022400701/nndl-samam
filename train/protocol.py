"""依据 results/r2/raw/st-r2-speed-01/results/speed.json 定短程训练协议 → train/PROTOCOL.md + state/protocol.json。
规则: 取 batched 路径中显存 ≤ memCapGB 的最大 batch(8 优先, 否则 4)；训练墙钟 trainH，iterations = floor(trainH*3600/secPerStep*0.95) 向下取 500 的倍数；消融 pilot 同 iterations 同 seed，但 kernel 自限 ablH 小时。"""
import argparse, json, os, time
here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--speed', default='/data/samam/results/r2/raw/st-r2-speed-01/results/speed.json')
ap.add_argument('--trainH', type=float, default=7.4)
ap.add_argument('--ablH', type=float, default=2.6)
ap.add_argument('--memCapGB', type=float, default=13.5)
ap.add_argument('--checkTol', type=float, default=0.02, help='batched_mamba 与纯 torch 批量前向的输出 maxAbs 容差（输出为 [0,1] 图像；A 实测上游 mamba vs torch 逐像素 ≤1/255）')
a = ap.parse_args()
d = json.load(open(a.speed))
runs = [r for r in d['runs'] if 'secPerStep' in r]
chk = (d['env'].get('batchedMambaCheck') or {}).get('maxAbs')
hybridOk = chk is not None and chk < a.checkTol
def eligible(r):
    if r['mode'] in ('batched', 'mamba'):
        return True
    return r['mode'] in ('batched_mamba', 'batched_mamba_nockpt') and hybridOk
ok = [r for r in runs if eligible(r) and (r.get('peakMemGB') or 99) <= a.memCapGB]
if not ok:
    raise SystemExit('no feasible batched/mamba/batched_mamba config in speed.json')
pick = max(ok, key=lambda r: (r['pairsPerSec'], r['batch']))
sec = pick['secPerStep']
iters = int(a.trainH * 3600 / sec * 0.95) // 500 * 500
per = {r['mode'] + ':' + str(r['batch']): r for r in runs}
ps = per.get('persample:4')
base = 'batched_mamba' if pick['mode'].startswith('batched_mamba') else 'batched'
noid = per.get(f'{base}_noid:4') or per.get('batched_noid:4') or {}
p4 = per.get(f'{base}_p4:4') or per.get('batched_p4:4') or {}
p = {'mode': pick['mode'], 'mamba': 2 if pick['mode'].startswith('batched_mamba') else int(pick['mode'] == 'mamba'), 'ckptGrad': 'nockpt' not in pick['mode'], 'hybridCheckMaxAbs': chk, 'hybridOk': hybridOk, 'batch': pick['batch'], 'secPerStep': sec, 'peakMemGB': pick.get('peakMemGB'), 'iterations': iters, 'trainMaxSec': int(a.trainH * 3600), 'needH': round(a.trainH + 0.6, 2), 'kernelTimeoutSec': int((a.trainH + 1.1) * 3600), 'ablMaxSec': int(a.ablH * 3600), 'ablNeedH': round(a.ablH + 0.5, 2), 'ablKernelTimeoutSec': int((a.ablH + 0.9) * 3600), 'ablExpectedSteps': int(a.ablH * 3600 / sec * 0.95) // 100 * 100, 'seed': 0, 'lr': 1e-4, 'crop': 256, 'persampleSecPerStep': ps['secPerStep'] if ps else None, 'speedup': round(ps['secPerStep'] / sec, 2) if ps else None, 'env': d['env'], 'decidedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
os.makedirs(os.path.join(here, 'state'), exist_ok=True)
json.dump(p, open(os.path.join(here, 'state', 'protocol.json'), 'w'), indent=1)
rows = '\n'.join(f"| {r['mode']} | {r['batch']} | {r.get('patch')} | {r.get('secPerStep')} | {r.get('pairsPerSec')} | {r.get('peakMemGB')} | {r.get('stepsPer8h')} |" for r in runs)
skipped = '; '.join(f"{r['mode']}:{r['batch']} {r.get('skipped') or r.get('error', '')[:80]}" for r in d['runs'] if 'secPerStep' not in r)
md = f"""# train/PROTOCOL.md — 短程训练协议（agent B，{p['decidedAt']} 由 protocol.py 依据 st-r2-speed-01 实测生成）

## 测速（Kaggle {d['env'].get('gpu')}，torch {d['env'].get('torch')}，256×256，默认模型 embed 256 / patch 8 / d_state 16，完整训练 step = Ics+Icc+Iss 前向 + VGG 损失 + 反向 + Adam）
| 路径 | batch | patch | s/step | 图像对/s | 峰值显存 GB | 8 h 可跑步数 |
| --- | --- | --- | --- | --- | --- | --- |
{rows}

未跑/失败：{skipped or '无'}。mamba-ssm 可导入：{d['env'].get('mambaSsm')}。
persample = 上游原始逐样本前向（3B 次 batch=1）+ 上游 selective_scan_torch；mamba = 逐样本前向 + mamba-ssm CUDA scan；batched = 本方批量前向（3 次 batch=B，数学等价，见 NOTES.md §5）+ torch scan + SS2D 梯度检查点；batched_mamba = 批量前向 + CUDA scan。加速比（persample:4 / batched:{p['batch']}）= {p['speedup']}。

## 短程基线协议（st-r2-train-01）
- 数据：COCO train2017 子集 10k（内容）× WikiArt 子集 10k（风格），seed 0 抽样，列表 train/subset_content.txt、train/subset_style.txt；图先压成 512×512（与上游 Resize((512,512)) 同，JPEG q95），训练时 RandomCrop 256 + ToTensor。
- 模型：官方默认超参（nVSSMs 2、nSAVSSMs 2、nSAVSSGs 2、embed 256、patch 8、rep 64、d_state 16、expand 2、compress 8、squeeze 8）。**未缩小模型。** 选用路径：{p['mode']}（mamba = mamba-ssm CUDA scan + 上游逐样本前向；batched = 纯 torch 批量前向 + 梯度检查点；batched_mamba = 本方批量前向 + mamba-ssm CUDA scan（batch 折进通道维，per-batch A/D 用分组 B/C 实现，见 samam_ext.scanCuda），_nockpt = 关梯度检查点），按 图像对/s 最高且显存 ≤ {a.memCapGB} GB 选；batched_mamba 只有在与纯 torch 批量前向的输出核对 maxAbs {chk} < {a.checkTol} 时才可选（本次 hybridOk={hybridOk}）。
- 损失与优化：与官方相同（7·L_c + 7·L_s + 70·L_id1 + 1·L_id2；Adam lr 1e-4，lr = 1e-4/(1+2e-5·step)）。fp32。
- batch {p['batch']}（官方 8），iterations {p['iterations']}（官方 200k），kernel 自限 {p['trainMaxSec']} s 训练墙钟（每 500 步存 last.ckpt，每 2000 步存里程碑 ckpt，可 --checkpoint 续训），seed 0。
- 与官方 200k×8 的差异：步数 ≈ {p['iterations']/200000*100:.1f}%，见过的图像对 ≈ {p['iterations']*p['batch']/1.6e6*100:.2f}%；lr 衰减到 1e-4/(1+2e-5·{p['iterations']}) = {1e-4/(1+2e-5*p['iterations']):.2e}（官方末端 2e-5）。数据只用 10k+10k 子集（官方全量 118k+81k）。因此与官方权重的指标对比只能说明"短程训练能达到什么程度"，不是等价复现。
- 预计 GPU 用量 ≤ {p['needH']} h（含 kernel 启动、解包、采样）。

## 消融 pilot（st-r2-abl-e-01，(e) 去 identity loss；协调者 2026-09-27 改定：论文 Table 2 未做此项，属空白点）
- 与基线同 iterations/batch/seed/数据/模型/lr，只把 lambda1=lambda2=0 且不再计算 Icc/Iss（上游 `--if-identity-loss` 参数实际从未被读取，开关是本方 ShortModel 实现）。每步前向量为基线 1/3（测速 {noid.get('mode', '?')}:4 ≈ {noid.get('secPerStep', '?')} s/step vs {per.get(f'{base}:4', {}).get('mode', '?')}:4 ≈ {per.get(f'{base}:4', {}).get('secPerStep', '?')} s/step），kernel 自限 {p['ablMaxSec']} s。对比口径：相同步数下的 loss_content/loss_style 曲线 + 同一评测集指标（A 的 metrics：LPIPS/FID/ArtFID 等）。注意去恒等项后 loss 总量不可与基线直接比，只比 content/style 两项。
- 下周：(d) patch 4 vs 8（每步 ≈{p4.get('secPerStep', '?')} s（{p4.get('mode', '?')}），L=4096，论文空白点）；再选论文已有的大效应项 (c) SAIN→IN 验证短程协议能否复现论文排序。(a) zigzag→光栅、(b) 去 LoE 代码已就位（train/ablate/），全部变体已在 CPU 单步前向+反向冒烟通过。

## 与论文的差异（来源 paper/paper_facts.md §9，D 核实；短程训练一律按代码默认）
| 项 | 论文 | 代码默认 = 本协议 |
| --- | --- | --- |
| 损失权重 | λs=10, λid1=1, λid2=50，内容项 1 | content 7 / style 7 / λ1 70（像素级） / λ2 1（特征级） |
| 迭代与 lr | 1M，每 0.25M 减半 | 200k，lr=1e-4/(1+2e-5·it)；本协议只跑 {p['iterations']} 步 |
| 训练裁剪 | rescale 到 256×256 | Resize(512,512) → RandomCrop 256（本方预先 resize 到 512² 再随机裁剪，等价） |
| 下采样倍数 | 记号 4× | patch 8（x8 权重）；x4 权重另给 |
| 数据规模 | COCO + WikiArt（数量未写） | 子集 10k + 10k |
"""
open(os.path.join(here, 'PROTOCOL.md'), 'w').write(md)
print(json.dumps({k: p[k] for k in ('mode', 'batch', 'secPerStep', 'peakMemGB', 'iterations', 'needH', 'ablExpectedSteps', 'speedup')}))
