# train/PROTOCOL.md — 短程训练协议（agent B，2026-09-27T12:31:44Z 由 protocol.py 依据 st-r2-speed-01 实测生成）

## 测速（Kaggle Tesla T4，torch 2.10.0+cu128，256×256，默认模型 embed 256 / patch 8 / d_state 16，完整训练 step = Ics+Icc+Iss 前向 + VGG 损失 + 反向 + Adam）
| 路径 | batch | patch | s/step | 图像对/s | 峰值显存 GB | 8 h 可跑步数 |
| --- | --- | --- | --- | --- | --- | --- |
| batched_mamba | 4 | 8 | 1.657 | 2.414 | 5.155 | 17378 |
| batched_mamba | 8 | 8 | 3.222 | 2.483 | 9.986 | 8937 |
| batched_mamba_nockpt | 8 | 8 | 3.008 | 2.66 | 14.768 | 9574 |
| mamba | 4 | 8 | 1.821 | 2.197 | 6.746 | 15817 |

未跑/失败：batched:4 kernel killed by its own 1800 s timeout before/while running this config (bench budget 900 s did not bound a single slow config); batched:8 kernel killed by its own 1800 s timeout before/while running this config (bench budget 900 s did not bound a single slow config); batched_mamba_noid:4 kernel killed by its own 1800 s timeout before/while running this config (bench budget 900 s did not bound a single slow config); batched_mamba_p4:4 kernel killed by its own 1800 s timeout before/while running this config (bench budget 900 s did not bound a single slow config); mamba:8 kernel killed by its own 1800 s timeout before/while running this config (bench budget 900 s did not bound a single slow config); batched_noid:4 kernel killed by its own 1800 s timeout before/while running this config (bench budget 900 s did not bound a single slow config); batched_p4:4 kernel killed by its own 1800 s timeout before/while running this config (bench budget 900 s did not bound a single slow config); persample:4 kernel killed by its own 1800 s timeout before/while running this config (bench budget 900 s did not bound a single slow config); batched_amp:4 kernel killed by its own 1800 s timeout before/while running this config (bench budget 900 s did not bound a single slow config); batched_nockpt:4 kernel killed by its own 1800 s timeout before/while running this config (bench budget 900 s did not bound a single slow config)。mamba-ssm 可导入：True。
persample = 上游原始逐样本前向（3B 次 batch=1）+ 上游 selective_scan_torch；mamba = 逐样本前向 + mamba-ssm CUDA scan；batched = 本方批量前向（3 次 batch=B，数学等价，见 NOTES.md §5）+ torch scan + SS2D 梯度检查点；batched_mamba = 批量前向 + CUDA scan。加速比（persample:4 / batched:8）= None。

## 短程基线协议（st-r2-train-01）
- 数据：COCO train2017 子集 10k（内容）× WikiArt 子集 10k（风格），seed 0 抽样，列表 train/subset_content.txt、train/subset_style.txt；图先压成 512×512（与上游 Resize((512,512)) 同，JPEG q95），训练时 RandomCrop 256 + ToTensor。
- 模型：官方默认超参（nVSSMs 2、nSAVSSMs 2、nSAVSSGs 2、embed 256、patch 8、rep 64、d_state 16、expand 2、compress 8、squeeze 8）。**未缩小模型。** 选用路径：batched_mamba（mamba = mamba-ssm CUDA scan + 上游逐样本前向；batched = 纯 torch 批量前向 + 梯度检查点；batched_mamba = 本方批量前向 + mamba-ssm CUDA scan（batch 折进通道维，per-batch A/D 用分组 B/C 实现，见 samam_ext.scanCuda），_nockpt = 关梯度检查点），按 图像对/s 最高且显存 ≤ 13.5 GB 选；batched_mamba 只有在与纯 torch 批量前向的输出核对 maxAbs 0.0 < 0.02 时才可选（本次 hybridOk=True）。
- 损失与优化：与官方相同（7·L_c + 7·L_s + 70·L_id1 + 1·L_id2；Adam lr 1e-4，lr = 1e-4/(1+2e-5·step)）。fp32。
- batch 8（官方 8），iterations 7500（官方 200k），kernel 自限 25920 s 训练墙钟（每 500 步存 last.ckpt，每 2000 步存里程碑 ckpt，可 --checkpoint 续训），seed 0。
- 与官方 200k×8 的差异：步数 ≈ 3.8%，见过的图像对 ≈ 3.75%；lr 衰减到 1e-4/(1+2e-5·7500) = 8.70e-05（官方末端 2e-5）。数据只用 10k+10k 子集（官方全量 118k+81k）。因此与官方权重的指标对比只能说明"短程训练能达到什么程度"，不是等价复现。
- 预计 GPU 用量 ≤ 7.8 h（含 kernel 启动、解包、采样）。

## 消融 pilot（st-r2-abl-e-01，(e) 去 identity loss；协调者 2026-09-27 改定：论文 Table 2 未做此项，属空白点）
- 与基线同 iterations/batch/seed/数据/模型/lr，只把 lambda1=lambda2=0 且不再计算 Icc/Iss（上游 `--if-identity-loss` 参数实际从未被读取，开关是本方 ShortModel 实现）。每步前向量为基线 1/3（测速 ?:4 ≈ ? s/step vs batched_mamba:4 ≈ 1.657 s/step），kernel 自限 9360 s。对比口径：相同步数下的 loss_content/loss_style 曲线 + 同一评测集指标（A 的 metrics：LPIPS/FID/ArtFID 等）。注意去恒等项后 loss 总量不可与基线直接比，只比 content/style 两项。
- 下周：(d) patch 4 vs 8（每步 ≈? s（?），L=4096，论文空白点）；再选论文已有的大效应项 (c) SAIN→IN 验证短程协议能否复现论文排序。(a) zigzag→光栅、(b) 去 LoE 代码已就位（train/ablate/），全部变体已在 CPU 单步前向+反向冒烟通过。

## 与论文的差异（来源 paper/paper_facts.md §9，D 核实；短程训练一律按代码默认）
| 项 | 论文 | 代码默认 = 本协议 |
| --- | --- | --- |
| 损失权重 | λs=10, λid1=1, λid2=50，内容项 1 | content 7 / style 7 / λ1 70（像素级） / λ2 1（特征级） |
| 迭代与 lr | 1M，每 0.25M 减半 | 200k，lr=1e-4/(1+2e-5·it)；本协议只跑 7500 步 |
| 训练裁剪 | rescale 到 256×256 | Resize(512,512) → RandomCrop 256（本方预先 resize 到 512² 再随机裁剪，等价） |
| 下采样倍数 | 记号 4× | patch 8（x8 权重）；x4 权重另给 |
| 数据规模 | COCO + WikiArt（数量未写） | 子集 10k + 10k |
