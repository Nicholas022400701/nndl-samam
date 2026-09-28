# R3 · 第二账号作业聚合（agent C，aggregate_lab.py 自动生成）

## 1. 视频时序一致性 + 帧级/集合级质量（lab-tern-03，第二账号）

- 序列 blackswan, camel, cows, dog, kite-surf × 30 帧，短边 480，风格 Cubism__pyotr-konchalovsky_still-life-with-violin-1916, Naive_Art_Primitivism__henri-rousseau_the-wedding-party, Rococo__jean-baptiste-simeon-chardin_portrait-of-a-young-girl-1777（lab-subset data512/style，seed 2026），+blend/+feat 混合强度 α = 0.5，帧尺寸 [480, 856]，Tesla T4，CUDA 选择性扫描 True；截断 False，kernel 内 1562.6 s。
- 输入帧 warping error（光流误差下限）0.00086；老号同指标 0.00086（风格图不同，帧相同）。

| 流 | warping error | 老号 | content_upstream | style_upstream | LPIPS(O,C) | CFSD | FID(vs 参考风格集) | ArtFID | ms/帧 | 老号 ms/帧 |
|---|---|---|---|---|---|---|---|---|---|---|
| input | 0.00086 | 0.00086 | — | — | — | — | 24.94 | 25.94 | — | — |
| samam | 0.00451 | 0.00459 | 1.204 | 1.115 | 0.400 | 0.0590 | 20.22 | 29.71 | 134.3 | 139.0 |
| samam+feat | 0.00229 | 0.00213 | 1.393 | 1.713 | 0.452 | 0.0513 | 21.19 | 32.22 | 15.0 | 14.7 |
| samam+blend | 0.00105 | 0.00111 | 1.150 | 1.605 | 0.393 | 0.0460 | 20.05 | 29.31 | 0.7 | 0.8 |
| adain | 0.00849 | 0.00910 | 2.139 | 0.931 | 0.567 | 0.1399 | 23.07 | 37.72 | 105.9 | 96.3 |
| adain+blend | 0.00180 | 0.00196 | 2.181 | 1.542 | 0.571 | 0.1035 | 23.61 | 38.66 | 0.7 | 0.9 |
| stytr2 | 0.00671 | 0.00738 | 1.840 | 0.825 | 0.505 | 0.1131 | 21.67 | 34.12 | 641.6 | 526.2 |
| stytr2+blend | 0.00143 | 0.00159 | 1.719 | 1.208 | 0.489 | 0.0796 | 21.44 | 33.41 | 1.0 | 1.0 |

- FID: ArtFID Inception-v3 2048-d features of every saved frame of a stream versus the 1000 reference style images (disjoint from the styles used); ArtFID = (1 + mean LPIPS to the content frame) * (1 + FID)
- CFSD：relu3_1 self-similarity KL on the central 480 px square of every 5th frame。指标实现 = B 的 train/lab/metrics_suite.py（content/style_upstream 与上游损失同口径，LPIPS AlexNet）。
- 耗时列：plain streams: full per-frame stylisation; +blend and +feat: the extra time of the blend (and of the second decoder pass) on top of the plain stream。

warping error 按序列（3 种风格平均）与按风格（5 条序列平均）：

| 流 | blackswan | camel | cows | dog | kite-surf | Cubism | Naive_Art_Primitivism | Rococo |
|---|---|---|---|---|---|---|---|---|
| input | 0.00085 | 0.00048 | 0.00058 | 0.00080 | 0.00160 | — | — | — |
| samam | 0.00334 | 0.00219 | 0.00306 | 0.00453 | 0.00944 | 0.00432 | 0.00805 | 0.00116 |
| samam+feat | 0.00183 | 0.00108 | 0.00152 | 0.00226 | 0.00476 | 0.00249 | 0.00385 | 0.00053 |
| samam+blend | 0.00076 | 0.00047 | 0.00059 | 0.00104 | 0.00238 | 0.00092 | 0.00186 | 0.00036 |
| adain | 0.00641 | 0.00647 | 0.00520 | 0.01163 | 0.01275 | 0.00697 | 0.01489 | 0.00363 |
| adain+blend | 0.00138 | 0.00130 | 0.00107 | 0.00244 | 0.00280 | 0.00142 | 0.00314 | 0.00083 |
| stytr2 | 0.00470 | 0.00466 | 0.00482 | 0.00797 | 0.01141 | 0.00573 | 0.01110 | 0.00330 |
| stytr2+blend | 0.00103 | 0.00091 | 0.00093 | 0.00169 | 0.00261 | 0.00118 | 0.00236 | 0.00076 |

逐格（序列 × 风格，共 15 格）的 warping error 排序，不是边际均值：
- samam 低于 stytr2 与 adain：15/15。
- stytr2 低于 adain：14/15，例外 cows × Rococo（samam 0.00043，samam+feat 0.00019，samam+blend 0.00011，adain 0.00152，adain+blend 0.00034，stytr2 0.00246，stytr2+blend 0.00048）。
- samam+blend 低于 stytr2+blend 与 adain+blend：14/15，例外 kite-surf × Cubism（samam 0.00796，samam+feat 0.00460，samam+blend 0.00176，adain 0.00939，adain+blend 0.00196，stytr2 0.00808，stytr2+blend 0.00173）。
- 每种方法 +blend 低于其平面流：15/15。
- samam+feat 低于 samam：15/15。

![video](fig_lab_video_quality.svg)

## 2. 参数量 / MACs / 延迟：x4 与 x8 对照论文（lab-lynx-01，第二账号）

- Tesla T4，torch 2.10.0+cu128，CUDA 选择性扫描 True；协议：thop.profile(net, (content, style)) with random 512 x 512 inputs, as in the upstream __main__ block; parameters = sum of numel over all tensors；延迟 median of 30 timed passes after 10 warm-up passes, device synchronised; content_only re-uses a cached style embedding。

| 模型 | 参数 numel (M) | thop params (M) | thop MACs full 512² (G) | flop counter MACs (G) | full 256² ms | full 512² ms | full 1024² ms | content-only 512² ms | 峰值 MB @512² full |
|---|---|---|---|---|---|---|---|---|---|
| samam_x4 | 20.141 | 18.937 | 103.86 | 121.20 | 106.0 | 400.8 | 1733.0 | 310.6 | 729 |
| samam_x8 | 19.772 | 18.568 | 30.65 | 34.98 | 39.1 | 110.8 | 428.7 | 85.8 | 251 |
| adain | 7.011 | 7.011 | 189.83 | 189.81 | 24.5 | 101.5 | — | 68.5 | 271 |
| stytr2 | 35.394 | 22.787 | 141.68 | 399.16 | 53.5 | 420.6 | — | 303.5 | 1364 |
| 论文（RTX 3090） | 18.5 | | 77.1 | | | 34 | | | |

- samam_x4 按模块参数：content_encoder 1.047 M，style_encoder 1.047 M，global_embedder 4.720 M，SAVSSGs 12.596 M，decoder 0.730 M
- samam_x8 按模块参数：content_encoder 1.084 M，style_encoder 1.084 M，global_embedder 4.130 M，SAVSSGs 12.596 M，decoder 0.877 M
- samam_x4 纯 torch 扫描口径：thop 103.86 G，flop counter 125.49 G，full 512² 15657 ms
- samam_x8 纯 torch 扫描口径：thop 30.65 G，flop counter 36.05 G，full 512² 3791 ms
- thop 只计挂钩的标准层（卷积/线性/归一化），不含选择性扫描核与注意力矩阵乘；flop counter 计所有 aten 矩阵乘/卷积但同样看不到融合 CUDA 扫描。
- samam_x8 full 512² 110.8 ms（T4）÷ FP32 峰值比 4.4（3090/T4）≈ 25 ms，论文 34 ms（3090）：同量级；thop params 18.568 M vs 论文 18.5 M（Δ +0.068 M），numel 19.772 M。
- samam_x4 full 512² 400.8 ms（T4）÷ FP32 峰值比 4.4（3090/T4）≈ 91 ms，论文 34 ms（3090）：差 2.7×；thop params 18.937 M vs 论文 18.5 M（Δ +0.437 M），numel 20.141 M。
- 论文 MACs 77.1 G 对照（512²，x8 除注明外）：thop MACs 30.65 G（0.40×），flop counter MACs 34.98 G（0.45×），flop counter FLOPs 69.96 G（0.91×），flop counter MACs（纯 torch 扫描） 36.05 G（0.47×），flop counter FLOPs（纯 torch 扫描） 72.10 G（0.94×），x4 thop MACs 103.86 G（1.35×）——没有一个口径落在 ±5% 内，论文的计数协议无法从代码复原。
- samam_x8 像素 ×4 的缩放：256²→512² 延迟 ×2.83，峰值显存 ×1.99；512²→1024² 延迟 ×3.87，峰值显存 ×2.97（像素线性 = ×4）。
- samam_x4 像素 ×4 的缩放：256²→512² 延迟 ×3.78，峰值显存 ×2.94；512²→1024² 延迟 ×4.32，峰值显存 ×3.64（像素线性 = ×4）。
- adain 像素 ×4 的缩放：256²→512² 延迟 ×4.15，峰值显存 ×1.71（像素线性 = ×4）。
- stytr2 像素 ×4 的缩放：256²→512² 延迟 ×7.85，峰值显存 ×4.19（像素线性 = ×4）。
- samam_x8 纯 torch 扫描 vs mamba-ssm 融合核（512² full）：3791 ms vs 110.8 ms（×34），峰值显存 2395 vs 251 MB。
- samam_x4 纯 torch 扫描 vs mamba-ssm 融合核（512² full）：15657 ms vs 400.8 ms（×39），峰值显存 9304 vs 729 MB。
- samam_x8 512² 缓存风格后（content-only）85.8 ms，比 full 少 23%。
- adain 512² 缓存风格后（content-only）68.5 ms，比 full 少 33%。
- stytr2 512² 缓存风格后（content-only）303.5 ms，比 full 少 28%。

![speed](fig_lab_speed.svg)

## 3. 演示（lab-tern-02，第二账号）

- official_x8：lab-weights/SaMam_patchsize_x8.ckpt，step 200000，variant base，missing 0 / unexpected 0，参数 19.772 M
- short_run_step_6675：lab-ckpt-a/model_only.pt，step 6675，variant base，missing 0 / unexpected 0，参数 19.772 M
- short_run_step_2000：lab-ckpt-a/step_002000_model_only.pt，step 2000，variant base，missing 0 / unexpected 0，参数 19.772 M

| 模型 | 分辨率 | full ms | content-only ms | content_upstream | style_upstream | n |
|---|---|---|---|---|---|---|
| official_x8 | 256 | 62.3 | 32.5 | 0.910 | 1.181 | 12 |
| official_x8 | 512 | 114.6 | 85.0 | 0.923 | 0.877 | 12 |
| official_x8 | 1024 | 355.0 | 328.2 | 1.083 | 0.804 | 12 |
| short_run_step_6675 | 256 | 59.8 | 30.9 | 1.599 | 1.794 | 12 |
| short_run_step_6675 | 512 | 113.7 | 85.8 | 1.455 | 1.578 | 12 |
| short_run_step_6675 | 1024 | 353.2 | 329.8 | 1.316 | 1.474 | 12 |
| short_run_step_2000 | 256 | 59.4 | 30.8 | 2.139 | 2.603 | 12 |
| short_run_step_2000 | 512 | 114.9 | 85.0 | 1.944 | 2.504 | 12 |
| short_run_step_2000 | 1024 | 357.9 | 327.2 | 1.679 | 2.709 | 12 |

- 网格：grids/overview_256.jpg，grids/overview_512.jpg，grids/overview_1024.jpg，grids/full_1024_000000308089_Impressionism__claude-monet_valley-of-the-creuse-afternoon-sunlight.jpg，grids/full_1024_000000142674_Impressionism__claude-monet_valley-of-the-creuse-afternoon-sunlight.jpg（results/r3/raw/lab-tern-02/artifacts/）。
- 内容 lab-subset/data512/content/000000308089.jpg, lab-subset/data512/content/000000142674.jpg, lab-subset/data512/content/000000378659.jpg, lab-subset/data512/content/000000045335.jpg；风格 lab-subset/data512/style/Impressionism__claude-monet_valley-of-the-creuse-afternoon-sunlight.jpg, lab-subset/data512/style/Post_Impressionism__albert-marquet_farmyard-at-la-percaillerie-normandy-1901.jpg, lab-subset/data512/style/Post_Impressionism__edouard-cortes_les-halles.jpg。
- short_run_step_6675（step 6675）相对官方 x8 的 VGG 距离：256²：content ×1.76，style ×1.52；512²：content ×1.58，style ×1.80；1024²：content ×1.22，style ×1.83。
- short_run_step_2000（step 2000）相对官方 x8 的 VGG 距离：256²：content ×2.35，style ×2.20；512²：content ×2.11，style ×2.85；1024²：content ×1.55，style ×3.37。
- 三个 checkpoint 结构相同，full 延迟只差测量噪声：256² 59.4–62.3 ms，512² 113.7–114.9 ms，1024² 353.2–357.9 ms（每格 1 次，先 warm-up；1024² 是 512² 内容图上采样，风格图固定 512²）。
- 官方 x8 512² 单次 full 114.6 ms / content-only 85.0 ms，与 lynx-01 的 30 次中位（见 §2）同量级；官方 x8 的 style_upstream 随分辨率下降（256² 1.181，512² 0.877，1024² 0.804），content_upstream 略升（256² 0.910，512² 0.923，1024² 1.083）。

## 4. 交叉核对：lynx-01 的 content-only 延迟 → tern-03 的 ms/帧

- 视频帧 480×856 = 1.567 × 512²；视频作业每帧只跑 content 分支（风格嵌入缓存），所以按像素线性外推 content-only 512² 的中位延迟。

| 模型 | content-only 512² ms（lynx-01） | ×像素比 预测 ms/帧 | tern-03 实测 ms/帧 | 实测/预测 |
|---|---|---|---|---|
| samam_x8 | 85.8 | 134.5 | 134.3 | 1.00 |
| adain | 68.5 | 107.4 | 105.9 | 0.99 |
| stytr2 | 303.5 | 475.7 | 641.6 | 1.35 |

- 线性外推对 SaMam 与 AdaIN 应当接近 1（卷积/选择性扫描都随像素线性）；StyTR² 的注意力随 token 数平方增长，实测/预测 > 1 是预期内的。

