# results/r2/REPORT.md — R2 短程训练复现（agent B）

> 状态（2026-09-28T07:52Z）：训练 `st-r2-train-01` 与评测 `st-r2-eval-02` 完成（§2–§4）；消融 (e) 去 identity → 塌缩（§5）；消融 (c) SAIN→IN 与 (d) patch 4 训练+评测完成（§6）；基线 step 2000 评测 `st-r2-eval-03` 待调度器推出。
> 唯一事实源仍是 war room §6/§8；本文件是 B 的产出汇总，数字均可在 `results/r2/raw/` 与 `train/state/` 复核。

## 0. 结论（一句话）
用 Kaggle T4 单卡、6675 步 × batch 8（看过 53.4k 张图 = 官方 200k 步 × 8 的 3.3%）复现 SaMam 训练：**训练管线可跑通，四项损失持续下降（content 前 200 步先升后降）且未收敛**（content 16.8→12.5、style 103→19.6、id1 22.4→0.62、id2 34.8→14.3），样例内容保留完整、风格迁移弱到中等；与官方 x8 权重在同一 800 对评测集上：内容结构指标接近（CFSD 低 12–14%、LPIPS 高 2–5%），**差距集中在风格统计量（上游风格损失为官方 2.1×，低层 3.1–3.4×）**；FID/ArtFID 两档分辩率方向相反（512² 低 11%、256² 高 9%），在 800 对/40 风格的规模下噪声大于模型差，不作判据（§4）。

## 1. 协议 vs 实际执行（差异只在训练量与数据规模）
| 项 | 官方（代码默认 / 论文） | 本方短程 st-r2-train-01 |
| --- | --- | --- |
| 迭代 | 200k（论文 1M，每 0.25M 减半） | **6675**（计划 7500，时间盒 25920 s 到点即停；实测 3.873 s/step，测速估的是 3.222） |
| batch / 裁剪 | 8 / Resize 512 → RandomCrop 256 | 8 / 同（数据预先 resize 到 512² 的 tar，st-r2-data-01） |
| 看过的图像 | 1.6 M（200k×8） | **53.4 k（3.3%）** |
| 数据 | COCO train2017 + WikiArt 全量 | 各 10k 子集（种子 0） |
| lr / 损失权重 | 1e-4/(1+2e-5·it)；content 7 / style 7 / λ1 70 / λ2 1 | 同 |
| 模型 | embed 256 / patch 8 / d_state 16 / 19.772 M 参数 | 同（upstream b0911ac） |
| mamba 核 | mamba_ssm（作者 3090） | mamba_ssm 2.3.2.post1 预编译 wheel（`--mamba 2`，装 42 s） |
| 硬件 | 未写（论文 RTX 3090） | Kaggle Tesla T4 16 GB，torch 2.10.0+cu128，峰值显存 14.6 GB |
| 时长 | — | 训练 25850 s（7.18 h），kernel 8.3 h 到 timeout 被 CANCEL（评测段被杀，见 §6） |

## 2. 训练曲线
![loss curves](train01_losses.svg)

100 步均值 [content×7, style×7, id1×70, id2×1, total]：
| 步 | content | style | id1 | id2 | total |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0–99 | 16.8 | 103.1 | 22.43 | 34.8 | 177.2 |
| 100–199 | 23.1 | 64.2 | 3.92 | 33.4 | 124.6 |
| 500 | 19.3 | 37.2 | 2.30 | 28.5 | 87.4 |
| 1000 | 17.9 | 35.1 | 1.83 | 26.2 | 81.1 |
| 1500 | 16.9 | 28.1 | 1.59 | 24.1 | 70.7 |
| 2000 | 15.9 | 26.3 | 1.25 | 21.9 | 65.4 |
| 3000 | 14.7 | 22.8 | 0.96 | 18.4 | 56.8 |
| 4000 | 14.0 | 22.0 | 0.85 | 17.2 | 54.1 |
| 5000 | 13.3 | 21.7 | 0.86 | 16.1 | 51.9 |
| 6000 | 12.6 | 20.9 | 0.67 | 14.8 | 49.0 |
| 末 100（6575–6674） | 12.5 | 19.6 | 0.61 | 14.3 | 47.0 |

- content 项前 200 步先升后降（模型先学会"复制风格"再回收内容），其余三项单调下降；末段仍有斜率，**未收敛**。
- 样例（`raw/st-r2-train-01/samples/step_006675.jpg`）：内容结构完整，颜色/笔触向风格图靠拢但纹理弱。

## 3. 评测（R1 同一评测集：20 内容 × 40 风格 = 800 对，512 与 256 两档，A 的 `common/metrics.py`，同 T4，mamba 核）

Kernel [st-r2-eval-02](https://www.kaggle.com/code/oppenheimersith/st-r2-eval-02)（03:20:28Z RUNNING → 03:38:29Z COMPLETE，kernel 内 952 s；ckpt 从私有 dataset `st-r2-train01-ckpt` 挂载，step 6675，0 缺失/多余键；mamba_ssm wheel 56 s 装好）。
风格化耗时（含逐张 PNG 落盘）：512² 0.2434 s/对，256² 0.0729 s/对，峰值显存 0.402 GB；metrics.py 512² 330.9 s、256² 91.6 s。
官方 x8 列取 A 的 `results/r1/metrics_summary.json`（st-r1-eval-01，同评测集、同 metrics.py、同 T4、同 mamba 路径）；"相对差" = (本方 − 官方)/官方；论文 Table 1 图源不同只作量级参考。

**512×512**（800 对 = 20 内容 × 40 风格，本方 n=800, partial=False, metricsRc=0）

| 指标 | 本方短程 ckpt (step 6675) | 官方 x8 权重（A R1） | 相对差 | 论文 Table 1 (512) |
| --- | ---: | ---: | ---: | ---: |
| LPIPS↓ | 0.4796 | 0.4695 | +2% | 0.3884 |
| FID↓ | 21.2366 | 24.1059 | -12% | 17.9460 |
| ArtFID↓ | 32.9006 | 36.8941 | -11% | 26.3050 |
| CFSD↓ | 0.1148 | 0.1341 | -14% | 0.2703 |
| content loss(up)↓ | 1.6923 | 1.1564 | +46% |  |
| style loss(up)↓ | 2.4455 | 1.1501 | +113% |  |
| content41↓ | 0.7547 | 0.5114 | +48% |  |
| style14↓ | 1.3951 | 0.4530 | +208% |  |
| SSIM↑ | 0.5166 | 0.5801 | -11% |  |
| s/pair |  | 0.1329 |  | 0.0340 |
| peak MB |  | 255.6 |  |  |

**256×256**（800 对 = 20 内容 × 40 风格，本方 n=800, partial=False, metricsRc=0）

| 指标 | 本方短程 ckpt (step 6675) | 官方 x8 权重（A R1） | 相对差 | 论文 Table 1 (512) |
| --- | ---: | ---: | ---: | ---: |
| LPIPS↓ | 0.4586 | 0.4353 | +5% |  |
| FID↓ | 23.3584 | 21.6449 | +8% |  |
| ArtFID↓ | 35.5281 | 32.5019 | +9% |  |
| CFSD↓ | 0.0601 | 0.0684 | -12% |  |
| content loss(up)↓ | 1.8353 | 1.3218 | +39% |  |
| style loss(up)↓ | 3.8135 | 1.8631 | +105% |  |
| content41↓ | 0.8130 | 0.5614 | +45% |  |
| style14↓ | 1.9377 | 0.5770 | +236% |  |
| SSIM↑ | 0.4714 | 0.5594 | -16% |  |
| s/pair |  | 0.0502 |  |  |
| peak MB |  | 126.6 |  |  |

样例网格（6 内容 × 6 风格，每组 内容 | 风格 | 输出）：`raw/st-r2-eval-02/samples/eval_grid_short_r256.jpg`；全部 1600 张输出留在 Kaggle 输出 `eval/short_r512|short_r256/`。
原始文件：`raw/st-r2-eval-02/results/eval_report.json`、`metrics_short_r512.json`、`metrics_short_r256.json`（含 800 行逐对指标）、`_session.log`；汇总 `st-r2-eval-02_summary.json`。

## 4. 解读
唯一变量是训练量（6675 步 / 53.4k 张 vs 官方 200k 步 / 1.6M 张，3.3%），数据子集与代码默认超参一致。读数（两档分辨率一致的结论才算结论）：
1. **差距集中在风格统计量**：上游口径的风格损失（VGG 五层 mean/std）是官方的 **2.1×（512²）/ 2.05×（256²）**，其中低层 relu1_4 的 style14 是官方的 3.1× / 3.4×——短程模型学到了整体调色（网格里颜色向风格图靠拢），但笔触/纹理级的统计量远没跟上。这是"还差 96.7% 训练量"最直接的体现，也与训练曲线一致：style×7 从 103 降到 19.6，末段仍有斜率。
2. **内容保持是"结构保住、细节丢失"**：CFSD（relu3_1 patch 自相似 KL，衡量版面/结构）比官方**低 12–14%**（更好），LPIPS(输出, 内容) 只高 2–5%；但上游口径的内容损失高 39–46%，SSIM 低 11–16%。三者合起来读：输出保留了内容的布局与语义（结构指标不差），但特征级/像素级细节更平滑、更糊（欠训练的解码器典型表现，网格里可见）。
3. **FID/ArtFID 在这个 N 下不能分辨两个模型**：512² 本方 FID 21.24 / ArtFID 32.90 比官方 24.11 / 36.89 **低 11–12%**，256² 又**高 8–9%**——两档方向相反，而风格损失与肉眼都指向官方更好。原因是 A 在 R1 已指出的口径问题：800 张风格化 vs 仅 40 张风格图的 2048-d 统计量，N ≪ 5000 时是有偏、高方差的普通 FID（StyleID 的 art_fid_inf 退化），差 3 个 FID 单位在噪声内。**不能据此说短程模型在 FID 上超过官方**；报告里 FID/ArtFID 只报数、不排名，排名看风格损失 + LPIPS + SSIM。
4. **速度/显存与官方同级**（同一架构、同一 mamba 核）：512² 0.243 s/对含 PNG 落盘 vs A 的 0.133 s/张不含 I/O，峰值 0.40 GB；训练量不改变推理成本。
5. 结论句（可进报告）：在 Kaggle T4 单卡 7.2 h（官方训练量的 3.3%）内，SaMam 训练管线可完整复现且损失持续下降；得到的模型在内容结构指标上已接近官方权重（CFSD/LPIPS），差距集中在风格统计量（风格损失 2× 以上），FID/ArtFID 在 800 对/40 风格的评测规模下噪声大于模型差异，不作为主要判据。

## 5. 消融 (e) 去 identity loss（`st-r2-abl-e-01`，论文 Table 2 未做）
**结果：训练在前 ≈200 步内塌缩成常数输出**（样例 `raw/st-r2-abl-e-01/samples/step_004048.jpg`：5 对样例的输出全是一张纯色图，颜色接近风格图的均值），之后 4000 步 style 损失原地不动。
- 配置：与基线只差 `--identity 0`（λ1=λ2=0，且不再前向 Icc/Iss），batch 8、lr、数据、seed 0、模型全同；时间盒 5400 s → **4048 步 / 5329 s，1.316 s/step（基线 3.873，每步前向量 1/3）**，峰值显存 12.3 GB；kernel [st-r2-abl-e-01](https://www.kaggle.com/code/oppenheimersith/st-r2-abl-e-01) 03:41:38Z COMPLETE（v2；v1 为 02:04Z 双推会话）。
- 按 step 对齐的 100 步均值（`train/abl_compare.py`，图 `abl_e_curves.svg`，数字 `abl_e_compare.json`）：

| 步（±50） | 基线 content×7 | 消融 content×7 | 基线 style×7 | 消融 style×7 |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 19.30 | 14.05 | 37.24 | 95.33 |
| 1000 | 17.91 | 13.88 | 35.13 | 100.41 |
| 1500 | 16.87 | 13.97 | 28.10 | 100.42 |
| 2000 | 15.86 | 13.86 | 26.34 | 97.80 |
| 3000 | 14.66 | 13.87 | 22.83 | 96.79 |
| 末 100（3948–4047） | 13.98 | 13.84 | 22.09 | 98.64 |

相同步数（4048 步）末 100 步：content -1.0%，style +346.5%（消融相对基线）；基线 3.873 s/step vs 消融 1.316 s/step。

- 读数：基线的 style×7 从 103（步 0–99）降到 37（步 500）、22（步 4000）；消融从 107 起**始终在 95–101 之间**（窗口内单对 48–186，是逐对随机波动不是趋势），content×7 在步 ≈200 后恒为 13.87——常数图对任何内容图的特征损失都是同一个底，对风格图只匹配均值不匹配方差，所以 style 损失卡在 ≈100。
- **是 bug 还是真现象（H1 真现象 / H2 `--identity 0` 路径 bug）——核查记录**：
  - 代码审计：`train_short.py` 的 `loss = lc + ls + l1 + l2`；identity 0 时 `samam_ext.lossTerms` 只把 l1/l2 置 0，lc/ls 与基线同一路径（同一次 `one(c, s)` 前向）；无 detach、无 `if identity` 包裹风格项；losses.json 四项分列无 total 列。
  - Kaggle 日志对拍：两次运行前 30 步逐步几乎相同（step 0 完全相同；step 12 13.89/94.63 vs 13.89/94.64）→ 同 init/数据/损失；基线在 step ≈32–50 content 上升（输出出现空间结构）、style 下降，消融留在平台。
  - CPU 过拟合测试 `train/overfit_test.py`（真模型 embed 256/patch 8、真 VGG、64² 裁剪、batch 2 固定、seed 0、30 步）：identity 0 全部参数有梯度（noGrad 0），style_encoder/global_embedder 梯度范数非零（0.04–2.0，与 identity 1 同量级），style×7 103.3→96.2（identity 1：→93.0）→ 风格项在反向图里且在降。**两种设置下初始化的输出都是近常数图（像素 std 1e-4），30 步内都还是常数**；identity 1 的 id1×70 项（值 38）给 decoder 的梯度 254 vs 157，是把输出拉出常数区的力。
  - 平台值对得上：上游 content loss 在 `normal()` 后的 relu4_1+relu5_1 特征上算，常数图特征归一后≈0，与单位方差特征的 MSE≈1/层 → ×7×2≈13.9（观测 13.87）；style≈100 = 常数图只匹配风格均值。"只用 content loss 训练"会把 content 压向 0 而不是卡在 13.9。
  - 协调者 04:4xZ 接受 H1（依据：代码审计 + 前 30 步日志逐步一致 + CPU 梯度非零/风格损失在降 + 平台值解析对上；上游逐样本路径不再测，此前已验过两条路径前向+一步 Adam 逐位一致——但那是 identity 开着时验的，是一个已知小缺口）。补充实验（CPU，04:26–04:37Z 出数，`train/state/collapse_tiny_*.json`、`overfit_test_100.json`）：① `train/collapse_test.py` tiny 模型（embed 32）4 组 {identity 0,1}×{本方批量前向, 上游逐样本前向}×150 步、64²、batch 2、seed 0：**两条前向路径在 identity 0 下也逐步一致**（step 10：content×7 11.10 vs 11.07、style×7 127.9 vs 127.9；step 149：10.38 vs 10.74、112.3 vs 112.3，后期的小差是浮点路径差累积），补上了"等价性只在 identity 开着时验过"的缺口；tiny 模型 150 步内 identity 0/1 都停在常数输出（像素 std 4e-5–1e-4），说明 tiny 规模不足以复现基线的"第 ≈40 步脱离"，对 H1 只作路径等价性证据。② `overfit_test.py --steps 100`（真模型 64² batch 2）identity 0：style×7 103.3→78.7、content×7 11.5→14.0（向 13.87 的平台值走）、输出像素 std 1e-4→1.2e-3（100 步内仍是近常数图，但在 10× 增长）；identity 1 的 100 步版（`state/overfit_test_100_id1.json`，05:42Z 出数；第一次被沙箱 4 GB 内存 OOM 杀后单独重跑）：**输出在第 ≈55 步离开常数平台**（像素 std 步 50 0.0008 → 步 60 0.038 → 步 99 0.087），恰是 id1×70 从 13.3 掉到 3.5 的那一段；同时 content×7 14.0→16.9（同 Kaggle 基线的 14→17→21 先升）、style×7 之后降得更快（步 99：54.7 vs identity 0 的 78.7）。同一脚本、同一数据、同一 seed 下 identity 0 的 100 步 std 始终 ≤0.0012。**这是 CPU 侧对"identity 像素重建项把输出拉出常数平台"的直接对照**（64²、batch 2；Kaggle 基线 256²、batch 8 在第 ≈32–50 步脱离）。
- **事实 1**：在这套代码的默认初始化下，模型的初始输出本身就是近常数图（输出像素 std ≈1e-4；真模型与 tiny 模型、identity 0/1 都如此）。
- **事实 2 / 结论（单种子、一套超参、短程）**：在这套代码的默认初始化与归一化 content loss 下，去掉 identity loss 后训练在 ≥4048 步（T4 1.5 h）内未离开初始的常数输出平台；identity 的像素重建项（×70）是把输出拉出平台的项（基线在第 ≈40 步脱离）。写法是"identity loss 在这里的角色是破对称/防止停在常数平台"，**不写"identity loss 不可或缺"这类一般性断言**。不能推断的：更长训练能否逃出、更小权重（论文 λid1=1/λid2=50）或只在前 N 步开 identity 是否足够——(e′) 前 500 步开、之后关，视周四余量决定。
- 评测 `st-r2-abl-e-ev-01`（调度器推，COMPLETE，挂 abl-e-01 kernel 输出）——常数输出模型在同一 800 对上的指标（塌缩的量化旁证）：512² LPIPS 0.964 / FID 44.6 / ArtFID 89.5 / CFSD 0.161 / content(up) 2.087 / style(up) 13.44（官方 11.7×）/ SSIM 0.402；256² 0.983 / 44.2 / 89.7 / 0.083 / 2.112 / 16.86 / 0.344。文件 `st-r2-abl-e-ev-01_summary.json`、`_table.md`、`raw/st-r2-abl-e-ev-01/`。
## 6. 消融 (c) SAIN→IN 与 (d) patch 4 vs 8（已完成训练与评测；本节由 `train/mkreport6.py` 于 2026-09-28T07:52Z 从 `results/r2/*.json` 生成）
协调者 04:3xZ 决定本周做完（B budgetH 12→18，账号周配额 10-03 00:00Z 作废）。全部经 `orch/plan/B.json` 登记由调度器推（commit 9904688，04:44:01Z；04:44:50/52Z 推出，04:46Z RUNNING），未手推。训练 `st-r2-abl-c-01` 07:00Z 前 COMPLETE（GPU 墙钟 1.978 h），`st-r2-abl-d-01` 07:15:35Z COMPLETE（2.474 h）；评测 `st-r2-abl-c-ev-01`（07:00:32Z 推，kernel 内 752 s，Kaggle 状态 07:37Z 才转 COMPLETE，日志 07:14Z 已 END）、`st-r2-abl-d-ev-01`（07:15:46Z 推，07:40:02Z COMPLETE，kernel 内 1178 s）；基线 step 2000 评测 `st-r2-eval-03` **尚未出数**（plan 已登记，等调度器排到；出数后重跑 `train/abl_cd_table.py` 与本脚本，总表相对差列自动补齐）。

### 6.1 设置与对齐原则
- 与基线 `st-r2-train-01` 同协议：seed 0（同数据顺序）、lr 1e-4/(1+2e-5·it)、Resize 512→RandomCrop 256、10k+10k 子集、mamba_ssm 预编译核（`--mamba 2`）、identity loss 开（λ1 70 / λ2 1）、content 7 / style 7。目标步数 2000 = 基线里程碑 `step_002000.ckpt`；基线 step 2000 权重另评一份（`st-r2-eval-03`：从 train-01 输出拉 `ckpt/step_002000.ckpt` 289 MB → 剥优化器 → `step_002000_model_only.pt` 79 MB → dataset `st-r2-train01-ckpt` v2）。所有评测同一 800 对（20 内容 × 40 风格）/ 512² 与 256² / A 的 `common/metrics.py` / 同 T4。
- **(c) `st-r2-abl-c-01`**：`--variant plainin`（`train/ablate/`：解码器 SAVSSM 块的 SAIN1 与 SS2D_Decoder 内的 SAIN 共 8 个 SRAdaIN 全部换成带 affine 的 `InstanceNorm2d`（丢弃风格向量生成的 γ/β），其余结构不变）；参数 19.379 M vs 基线 19.772 M（−0.393 M）。2000 步 batch 8，`--max-seconds 8700`，实际 7002 s 到 `max_steps` 停。
- **(d) `st-r2-abl-d-01`**：`--patch-size 4`（token 图 64×64、L = 4096，基线 32×32、L = 1024）；参数 20.141 M。`train/abl_d_driver.py` 在 kernel 内先探针再正式训练（预算 9000 s，目标 16000 张 = 2000 步 × 8，batch 候选 8,4,2，每档 20 步，显存风险线 14.9 GB，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）。

### 6.2 (d) 的显存/吞吐事实（T4 15.63 GB，`raw/st-r2-abl-d-01/results/abl_d_decision.json` 与 `probe_b*.log`）
| batch | 结果（探针 20 步） | s/step | 峰值显存 | s/张 | 判定 |
| ---: | --- | ---: | ---: | ---: | --- |
| 8 | **第一步即 CUDA OOM**（进程占 14.34 GiB / 14.56 GiB 可用） | — | — | — | 放不下 |
| 4 | 20 步跑通 | 6.702 | 15.209 GB（97%） | 1.68 | 峰值 > 14.9 GB 风险线，弃用 |
| 2 | 20 步跑通 | 3.653 | 14.229 GB | 1.83 | **选用** |
| 基线 patch 8 | batch 8 | 3.873 | 14.624 GB | 0.484 | — |
- **patch 4 在 16 GB 卡上连 batch 8 都放不下**（上游 SS2D 已走梯度检查点；显存不随 batch 线性：b2 14.229 / b4 15.209 GB / b8 OOM，峰值由非检查点部分与临时张量主导）。
- 正式训练：batch 2，`--iterations 8000 --max-seconds 8483` → **2696 步 / 8480.6 s，3.146 s/step，峰值 14.229 GB，5392 张（目标 16000 张的 33.7%，基线 53.4k 张的 10.1%）**，`max_seconds` 停；末步 last.ckpt → `ckpt/model_only.pt`（评测用）。
- 每张样本训练耗时：patch 4 batch 2 1.573 s、batch 4 1.68 s vs 基线 0.484 s → **≈3.25×（b2）/ 3.46×（b4）**（A 的 MACs 比 3.4×）。推理（评测 kernel，同 T4，mamba 核）：512² 0.6464 s/对 vs 基线 0.2434 s/对（**2.66×**），256² 0.1724 vs 0.0729（2.36×）；推理峰值显存 0.892 GB vs 0.402 GB。

### 6.3 消融训练总表（`raw/*/results/run.json`）
| 变体 | kernel | 步数 | 看过样本 | batch | s/step | s/张 | 训练峰值显存 | 参数量 | 停止原因 | GPU 墙钟 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 基线（patch 8、SAIN、identity 开） | st-r2-train-01 | 6675 | 53,400 | 8 | 3.873 | 0.484 | 14.624 GB | 19.772 M | max_seconds 25920 | 8.3 h（含被杀的评测段 1.1 h） |
| (c) SAIN→IN | st-r2-abl-c-01 | 2000 | 16,000 | 8 | 3.501 | 0.438 | 14.321 GB | 19.379 M | max_steps | 1.978 h |
| (d) patch 4 | st-r2-abl-d-01 | 2696 | 5,392 | 2 | 3.146 | 1.573 | 14.229 GB | 20.141 M | max_seconds 8483 | 2.474 h（含探针 366 s） |
| (e) 去 identity loss | st-r2-abl-e-01 | 4048 | 32,384 | 8 | 1.316 | 0.165 | 12.303 GB | 19.772 M | max_seconds | 1.56 h（+ 双推幽灵会话 ≈1.2 h） |
（(e) 每步快是因为少了 identity 的两次额外前向；(c) 比基线快 9.6%/step，参数 −2.0%。）

### 6.4 训练损失对比（加权项 content×7 / style×7，100 步窗均值；`abl_c_table.md`、`abl_d_table.md`、`abl_c_curves.svg`、`abl_d_curves.svg`）
**(c) 同步数（2000 步，同 seed 同数据顺序）**
| 步（±50） | 基线 content×7 | 消融 content×7 | 基线 style×7 | 消融 style×7 |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 19.30 | 15.73 | 37.24 | 33.81 |
| 1000 | 17.91 | 13.55 | 35.13 | 28.73 |
| 1500 | 16.87 | 13.13 | 28.10 | 24.96 |
| 末 100（1900–1999） | 15.88 | 12.64 | 25.27 | 22.21 |

相同步数（2000 步）末 100 步：content -20.3%，style -12.1%（消融相对基线）；基线 3.873 s/step vs 消融 3.501 s/step；消融 = SAIN->IN。

窗口内逐步波动：末 100 步 content 逐步 std 基线 0.70 / (c) 0.76，style 6.58 / 5.01（100 步均值的标准误 ≈ std/10），差值 content -3.23、style -3.06 远大于标准误——但只有 1 个 seed，跨 seed 方差未知。

**(d) 同步数（2696 步）与按样本数对齐（5392 张 ≈ 基线 674 步）**
| 步（±50） | 基线 content×7 | 消融 content×7 | 基线 style×7 | 消融 style×7 |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 19.30 | 9.04 | 37.24 | 47.96 |
| 1000 | 17.91 | 7.29 | 35.13 | 46.37 |
| 1500 | 16.87 | 6.39 | 28.10 | 42.33 |
| 2000 | 15.86 | 5.45 | 26.34 | 38.85 |
| 末 100（2596–2695） | 15.02 | 5.22 | 25.07 | 32.82 |

相同步数（2696 步）末 100 步：content -65.2%，style +30.9%（消融相对基线）；基线 3.873 s/step vs 消融 3.146 s/step；消融 = patch 4, batch 2。

按样本数对齐（窗口 800 张；基线 batch 8，消融 batch 2）：
| 已看样本 | 基线步 | 消融步 | 基线 content×7 | 消融 content×7 | 基线 style×7 | 消融 style×7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 75–174 | 300–699 | 22.53 | 9.39 | 72.85 | 45.47 |
| 2000 | 200–299 | 800–1199 | 21.24 | 7.22 | 46.89 | 43.23 |
| 3000 | 325–424 | 1300–1699 | 20.27 | 6.38 | 41.60 | 44.22 |
| 4000 | 450–549 | 1800–2199 | 19.30 | 5.64 | 37.24 | 40.43 |
| 末 800 张（4592–5392） | | | 19.02 | 5.30 | 37.13 | 36.62 |

相同样本数（5392 张）末 800 张：content -72.1%，style -1.4%（消融相对基线）。

按样本对齐末段：基线 574–674 步 content 19.02±0.56 / style 37.13±11.85；(d) 2296–2696 步 content 5.30±1.18 / style 36.62±18.10（±为逐步 std）。

### 6.5 评测总表（800 对，A 的 metrics.py，同 T4；`abl_cd_table.md` / `abl_cd_summary.json`；相对差以基线 step 2000 为参照）
（`abl_cd_table.md` 未生成：等 `st-r2-eval-03` 出数后 `python3 train/abl_cd_table.py`）

### 6.6 解读（每条带证据与局限；全部单 seed、短程）
**(c) SAIN→IN**
- 事实：同 seed、同数据顺序、同 2000 步下，(c) 的四项训练损失全程低于基线（500/1000/1500/末 100 步窗见上表；末 100 步 content 12.65 vs 15.87（-20.3%），style 22.21 vs 25.27（-12.1%），id1×70 0.96 vs 1.22，id2 16.81 vs 22.10）。
- 事实：step 2000 权重评测 512² LPIPS 0.4399、FID 23.1、ArtFID 34.7、CFSD 0.1136、content(上游) 1.687、style(上游) 2.917、style14 1.832、SSIM 0.5751；对照基线 step 6675（多看 2.3× 样本）：LPIPS 0.4796、FID 21.24、ArtFID 32.90、style(上游) 2.446、style14 1.395、SSIM 0.517。
- 读法：在 2000 步这个尺度上，去掉风格条件化归一化**没有让训练变差，反而更快下降**；可能的解释是 SAIN 的风格调制在早期更难拟合、IN 的固定 affine 更容易优化——这是假设，本组数据不能检验。论文 Table 2 的结论是关于收敛后的模型（200k 步）；本组只到 2000 步（官方的 1%），**不能推断 SAIN 在收敛时无用**。另：评测里的 style(上游)/style14 与训练 style 项同属 VGG 均值/方差族，不是独立证据；FID/ArtFID/CFSD 独立一些。
- 局限：单 seed；2000 步；差异是否随训练拉长而反转未知；(c) 的 s/step 快 9.6% 是同一 kernel 类型不同会话的测量，未做 A/B 同卡复测。

**(d) patch 4（batch 2，5.4k 张）vs 基线 patch 8（batch 8）**
- 事实（训练）：同步数末 100 步 content 5.22 vs 15.02（-65.2%）、style 32.82 vs 25.07（+30.9%）；按样本数对齐（5392 张）末 800 张 content 5.30 vs 19.02（-72.1%）、style 36.62 vs 37.13（-1.4%）。
- 事实（评测，step 2696）：512² LPIPS 0.2427、SSIM 0.7971、content(上游) 0.618、content41 0.266、style(上游) 4.849、style14 3.352、FID 30.62、ArtFID 39.29、CFSD 0.06891；样例 `raw/st-r2-abl-d-01/samples/step_002696.jpg` 与 `raw/st-r2-abl-d-ev-01/samples/eval_grid_abl-d_r256.jpg`：内容边缘清晰保留，只有轻微色调偏移，风格几乎没迁移。
- 读法：**只能当趋势**。patch 4 的输出更贴内容、更少风格——与"更细 token（64×64）+ 极少样本（5.4k）"的早期训练状态一致；style 项按样本对齐时与基线几乎相同（36.62 vs 37.13），content/identity 项显著更低。
- 混杂（不能归因于 patch size）：① batch 2 vs 8，lr 相同 → 每张样本 4× 更新次数；② 5.4k vs 53.4k 张（评测对比）/ vs 16k 张（step 2000 对比），评测只能与基线 step 2000 作粗对比，同样本数的基线 ≈674 步没有 ckpt；③ 细 token 可能同时让内容/identity 项更容易、风格项更难——本组数据无法拆开。可报告的硬事实是显存/吞吐：**16 GB 卡放不下 patch 4 × batch 8；每张训练耗时 ≈3.2×，512² 推理 ≈2.7×**。
- 局限：单 seed；探针 20 步的 s/step（3.653）比正式 2696 步均值（3.146）高 16%，预算预测偏保守（预测 2322 步，实际 2696）。

**(e) 去 identity loss**：见 §5（塌缩成常数输出；H1 真现象，CPU 核查通过）。

## 7. 成本与事故
| 项 | GPU 墙钟 |
| --- | ---: |
| st-r2-speed-01 测速 | 0.5 h |
| st-r2-train-01 | 8.3 h（训练 7.18 h + 评测段 1.1 h 被 timeout 杀掉） |
| st-r2-eval-01 | ≈0.1 h（ERROR：非 COMPLETE kernel 输出不挂载） |
| st-r2-eval-02 | 0.30 h（03:20:28→03:38:29Z；kernel 内 952 s） |
| st-r2-abl-e-01 | v2 1.56 h（02:07:44→03:41:38Z，kernel 内 5463 s）+ v1 双推会话 ≈1.2 h（02:04:43Z 起，≈03:15Z 被网页停掉）（双推：调度器 02:04:43Z + 本方手推 02:07:44Z，两个会话并行，配额按 2× 计） |
| st-r2-abl-e-ev-01 | ≈0.3 h（调度器 03:50Z 轮推，04:14Z 前 COMPLETE） |
| 合计（B） | ≈17.3 h（budgetH 18；不含待推的 eval-03） |
- 事故：① `trainer.fit()` 结束后 Lightning 把模型搬回 CPU，kernel 内评测在 CPU 上跑（14 s/张）→ 被 timeout 杀，损失 1.1 h；修法：训练/评测分 kernel，fit 后显式 `.cuda()`。② 非 COMPLETE 版本的 kernel 输出不会挂载到下游 → eval-01 ERROR；修法：ckpt 另做私有 dataset（st-r2-train01-ckpt）。③ abl-e-01 双推（本地 push 只查本地状态文件，没查 Kaggle）；修法：`kag.py push` 先查 `kernels_status`，已存在即拒绝。④ 沙盒重启三次（≈00:30Z、≈02:05Z、≈07:15Z），最后一次 `/data` 被还原到旧快照：`train/` 与 `results/r2/` 从 GitHub main 重建（`gh_pull.py`：GitHub MCP 列目录 → 立刻 curl 全部文件，token 短命），Kaggle 侧不受影响，未丢 GPU 时间。⑤ Kaggle 状态比 kernel 日志 END 滞后 ≈20 min（abl-c-ev-01），只影响等待。详见 `train/NOTES.md` §9/§11、`train/PROTOCOL.md` 协议修订。

## 8. 产出
- 代码：`train/train_short.py`、`train/eval_ckpt.py`、`train/samam_ext.py`、`train/ablate/`、`train/mktrain.sh`/`mkeval.sh`/`mkabld.sh`/`mkkernel.py`、`train/abl_d_driver.py`、`train/post_eval.py`、`train/kfetch.py`、`train/watch.py`/`watch2.py`、`train/klog.py`（实时日志流）、`train/overfit_test.py`/`collapse_test.py`（CPU 核查）
- 数据/中间物：`train/raw`（无）；`train/state/*.json`；Kaggle 私有 dataset `st-r2-train01-ckpt`（model_only.pt 79 MB, step 6675）、`st-r2-abl-e01-ckpt`
- 结果：`results/r2/train01_summary.json`、`abl_e_compare.json`/`abl_e_table.md`/`abl_e_curves.svg`、`raw/st-r2-abl-e-01/`（losses/run/log/samples）、`train01_losses.svg`、`raw/st-r2-train-01/`（losses/run/samples/log）、`raw/st-r2-eval-02/`（json/jpg/log）、`st-r2-eval-02_summary.json`、`st-r2-eval-02_table.md`
- Kaggle：st-r2-train-01（v1 CANCEL_ACKNOWLEDGED, 训练完整）、st-r2-eval-02、st-r2-abl-e-01、st-r2-abl-e-ev-01（均私有，账号 oppenheimersith）
