# 基线同协议评测 @512²（lab-quartz-02）

来源：新号 kernel `lab-quartz-02`（Lab Quartz 02），调度器取回 `results/r1/raw/lab-quartz-02/artifacts/`（summary.json / table.md / report.md / pairs_*.json / comparison_grid.jpg）。协议 = R1：COCO val2017 前 20 张 × WikiArt 40 张 = 800 对，内容/风格都 Resize(短边 512)+CenterCrop 到 512²，输出 8-bit PNG 落盘后再评测；指标代码 = B 的 `train/lab/metrics_suite.py`（与 `common/metrics.py` 逐指标对拍 maxAbs 0，见 train/lab/PARITY.md）；FID/ArtFID 用 ArtFID Inception（art_inception.pth）、参考 = 同 40 张风格图；AdaIN / StyTR² 加载器 = C 的 `app/lab/style_models.py`（权重来源：AdaIN = naoto0804/pytorch-AdaIN @47950d0 的 release decoder.pth + vgg_normalised.pth 编码器（PyTorch 复现版，非 Huang & Belongie 的 Torch 原版）；StyTR² = diyiiyiii/StyTR-2 @c11ea32 官方发布的 iter_160000 embedding/transformer/decoder 三件；SaMam = 官方 Google Drive SaMam_patchsize_x8.ckpt；全部经新号 dataset lab-weights / lab-refnets 挂载）；SaMam x8 官方 ckpt 在同一 session 再跑一遍作锚。T4，mamba-ssm CUDA scan。
kernel 总时长 1894.9 s；CUDA scan：`{'ok': True, 'version': '2.3.2.post1', 'seconds': 97.5, 'error': ''}`；环境：`{'torch': '2.10.0+cu128', 'cuda': '12.8', 'gpu': 'Tesla T4', 'python': '3.12.13'}`

## 0. 读数（A 的判断，数字全部来自 §1–§4）

1. **锚复现 R1**：本轮 SaMam x8 与 R1 逐项差 LPIPS -0.0014 / FID -0.12 / ArtFID -0.20 / CFSD 0.0040 / SSIM -0.0057 / 内容 -0.0108 / 风格 0.0004 / 前向 0.0022 s，且与 lab-quartz-01 的锚逐位相同（0.4681 / 23.99034 / 36.689 / 0.5743）——新号管道（PNG 落盘、短边裁切、B 的 metrics_suite、新 dataset）与 R1 等价，差的量级就是 PNG 量化 + 裁切 vs 拉伸；三网的行可以与 R1 表并排。
2. **内容保真族（LPIPS、内容损失、SSIM、CFSD）：SaMam < StyTR² < AdaIN 全部成立，且成对差远大于标准误**：SaMam − StyTR² LPIPS -0.0663（SE 0.0015，胜率 96%，风格分组 40/40）、内容 -0.444（SE 0.006，胜率 100%，风格分组 40/40）、SSIM +0.0671（SE 0.0013，胜率 97%，风格分组 40/40）、CFSD -0.0177（SE 0.0019，胜率 76%，风格分组 33/40）；SaMam − AdaIN LPIPS -0.1467（SE 0.0022，胜率 100%，风格分组 40/40）、SSIM +0.2524（SE 0.0030，胜率 100%，风格分组 40/40）。方向与论文 Table 1 一致（论文 LPIPS SaMam 0.388 < StyTR² 0.499，CFSD 0.270 < 0.423）；相对差 StyTR²/SaMam LPIPS 比 1.142（论文 1.285）。
3. **风格统计族（VGG 五层风格损失）：StyTR² 0.949 < AdaIN 1.133 < SaMam 1.150**——成对 SaMam − StyTR² +0.202（SE 0.009，胜率 14%，风格分组 2/40）（StyTR² 在绝大多数对上更贴风格统计），SaMam − AdaIN +0.017（SE 0.024，胜率 33%，风格分组 13/40）（不显著）。在我们的图源上 SaMam 的输出离风格图的 VGG 统计最远。
4. **Inception 族（FID / ArtFID，40 张参考）：AdaIN 19.74 < StyTR² 21.13 < SaMam 23.99；ArtFID 33.50 < 33.95 < 36.69——与论文的 SaMam 17.9 < StyTR² 25.2（ArtFID 26.3 < 39.3）方向相反**。三网共用同一 40 张参考与同一 800 对，FID 差 2.9–4.3 与 40 张参考下 FID 的 bootstrap 区间半宽 ≈2（lab-quartz-01）同量级；成对差的噪声小于边际噪声，但没有 Inception 特征无法量化 → 只写“在我们的协议上 SaMam 的 FID/ArtFID 不占优”，不写“更差”。这与第 3 点自洽：FID 量的是风格化集与画作集的分布距离，SaMam 保内容多、贴风格统计少，FID 自然不占优。
5. **给终稿 Table 1 的校准**：“我们 − 论文”不是常数偏移——SaMam LPIPS 0.080 / FID 6.0 / ArtFID 10.4；StyTR² 0.035 / -4.1 / -5.3。所以不能用一个“协议偏移”把我们的数字平移到论文上；能保住的是内容保真族的排序与量级，Inception 族的排序在我们的集上翻转。建议写法：Table 1 里我们的三行并排 + 论文两行灰色；正文一句“同协议下 SaMam 内容保真最好（LPIPS / SSIM / CFSD / 内容损失，800 对成对胜率 ≥ 75%，LPIPS/SSIM ≥ 96%），风格统计与 FID/ArtFID 不占优；论文的 FID/ArtFID 排序未在我们的图源与 40 张参考协议下复现”。
6. **效率（同 session、T4、800 对逐对均值、含风格分支）**：AdaIN 0.055 s / 185 MB / 7.01 M；SaMam 0.135 s / 257 MB / 19.77 M；StyTR² 0.354 s / 1290 MB / 35.39 M。StyTR²/SaMam 前向时间比 2.62（论文 0.385/0.034 = 11.3；C 的 R3 full 口径 0.473/0.108 = 4.4）；AdaIN/SaMam 前向时间比 0.40（C 的 R3 full 口径 0.106/0.108 = 0.98）。AdaIN 本轮 0.055 s 与 C 的 R3 full 0.106 s 不一致（计时口径不同：C 为 bench 协议中位数 n=10，本轮为逐对 forward 均值），原因未查，两处不并排；参数量三网与 C 的 7.01 / 19.77 / 35.39 M 一致。
7. **kernel 事实**：推 19:24:30Z → 完 2026-09-28T19:56:52Z，kernel 日志 1944.9 s = 0.540 h（needH 0.7；mamba wheel 安装 97.5 s；风格化墙钟 AdaIN 142 / SaMam 206 / StyTR² 378 s；评测各 ≈347 s）；三网 800/800、无 partial、notes 空；两个时间盒（3000 / 3900 s）都没触发。

## 1. 结果表

| 网络 | 对数 | LPIPS(alex)↓ | FID↓ | ArtFID↓ | CFSD↓ | 内容损失(上游 relu4_1+5_1) | 风格损失(上游 5 层) | SSIM↑ | 前向 s/张(T4) | 峰值显存 MB | 参数 M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AdaIN（naoto0804/pytorch-AdaIN release decoder + vgg_normalised 编码器） | 800 | 0.6148 | 19.74 | 33.50 | 0.1819 | 2.058 ± 0.388 | 1.133 ± 0.814 | 0.322 | 0.055 | 185 | 7.011 |
| SaMam x8（官方 ckpt，本轮锚） | 800 | 0.4681 | 23.99 | 36.69 | 0.1381 | 1.145 ± 0.408 | 1.150 ± 0.430 | 0.574 | 0.135 | 257 | 19.772 |
| StyTR²（官方 iter 160000） | 800 | 0.5344 | 21.13 | 33.95 | 0.1558 | 1.590 ± 0.427 | 0.949 ± 0.392 | 0.507 | 0.354 | 1290 | 35.394 |
| SaMam x8（R1 st-r1-eval-01，同协议早先一轮） | 800 | 0.4695 | 24.11 | 36.89 | 0.1341 | 1.156 ± 0.409 | 1.150 ± 0.430 | 0.580 | 0.133 | 256 | 19.772 |
| 论文 Table 1 SaMam（512²，RTX 3090，图源未知） | 800 | 0.3884 | 17.946 | 26.305 | 0.2703 | — | — | — | 0.034 | — | 18.50 |
| 论文 Table 1 StyTR²（同上） | 800 | 0.4992 | 25.204 | 39.285 | 0.4226 | — | — | — | 0.385 | — | 35.39 |

读法：前三行是本轮同 session 的数字；第四行是 R1（老号 st-r1-eval-01）同协议的早先一轮；末两行是论文 Table 1 抄录（灰色事实，图源未知、RTX 3090），**只能看量级与相对顺序，不能与我们的行并排排名**。

## 2. 锚：SaMam x8 本轮 vs R1

| 量 | 本轮锚 | R1 早先 | 差 |
| --- | --- | --- | --- |
| lpips_alex | 0.4681 | 0.4695 | -0.0014 |
| fid | 23.9903 | 24.1100 | -0.1197 |
| art_fid | 36.6889 | 36.8900 | -0.2011 |
| cfsd | 0.1381 | 0.1341 | 0.0040 |
| ssim | 0.5743 | 0.5800 | -0.0057 |
| content_upstream | 1.1452 | 1.1560 | -0.0108 |
| style_upstream | 1.1504 | 1.1500 | 0.0004 |
| forward_seconds | 0.1352 | 0.1330 | 0.0022 |

锚若与 R1 一致（LPIPS ±0.005、FID ±0.3、ArtFID ±0.5 量级），说明新号管道（PNG 落盘、短边 Resize+CenterCrop、B 的 metrics_suite、新 dataset）与 R1 等价，基线行可与 R1 的表直接并排。

## 3. 校准行：同协议下基线偏多少

| 指标 | SaMam 我们 | SaMam 论文 | 差（我们−论文） | StyTR² 我们 | StyTR² 论文 | 差（我们−论文） | StyTR²/SaMam 我们 | StyTR²/SaMam 论文 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LPIPS | 0.4681 | 0.3884 | 0.0797 (+20.5%) | 0.5344 | 0.4992 | 0.0352 (+7.1%) | 1.142 | 1.285 |
| FID | 23.9903 | 17.9460 | 6.0443 (+33.7%) | 21.1258 | 25.2040 | -4.0782 (-16.2%) | 0.881 | 1.404 |
| ArtFID | 36.6889 | 26.3050 | 10.3839 (+39.5%) | 33.9500 | 39.2850 | -5.3350 (-13.6%) | 0.925 | 1.493 |
| CFSD | 0.1381 | 0.2703 | -0.1322 (-48.9%) | 0.1558 | 0.4226 | -0.2668 (-63.1%) | 1.128 | 1.563 |

- 差列 = 我们 − 论文；比值列 = StyTR²/SaMam（>1 表示 StyTR² 更差），比的是论文里的相对顺序在我们的图源上是否保持。
- 论文对 AdaIN 无任何定量数字，AdaIN 行全部自测。
- StyTR²/SaMam 前向时间比 2.62（论文 0.385/0.034 = 11.3；C 的 R3 full 口径 0.473/0.108 = 4.4）
- AdaIN/SaMam 前向时间比 0.40（C 的 R3 full 口径 0.106/0.108 = 0.98）

## 4. 同协议下的排序（本轮三网）

- LPIPS（越低越好）：SaMam x8 0.4681 < StyTR² 0.5344 < AdaIN 0.6148
- FID（越低越好）：AdaIN 19.745 < StyTR² 21.126 < SaMam x8 23.990
- ArtFID（越低越好）：AdaIN 33.499 < StyTR² 33.950 < SaMam x8 36.689
- CFSD（越低越好）：SaMam x8 0.1381 < StyTR² 0.1558 < AdaIN 0.1819
- 内容损失（越低越好）：SaMam x8 1.145 < StyTR² 1.590 < AdaIN 2.058
- 风格损失（越低越好）：StyTR² 0.949 < AdaIN 1.133 < SaMam x8 1.150
- SSIM（越高越好）：SaMam x8 0.574 > StyTR² 0.507 > AdaIN 0.322
- 前向 s/张（越低越好）：AdaIN 0.055 < SaMam x8 0.135 < StyTR² 0.354

### 4b. 成对差

逐对成对差（800 对，SaMam − X；负值 = SaMam 更低；SE = sd/√n；胜率 = SaMam 更好的对的比例；分组 = 按 40 张风格 / 20 张内容取均值后 SaMam 更好的组数）

| 指标 | X | 均值差 | SE | t | SaMam 胜率 | 风格分组 | 内容分组 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LPIPS | StyTR² | -0.0663 | 0.0015 | -45.5 | 0.960 | 40/40 | 20/20 |
| 内容损失(上游) | StyTR² | -0.4444 | 0.0056 | -78.8 | 0.998 | 40/40 | 20/20 |
| 风格损失(上游 5 层) | StyTR² | +0.2018 | 0.0093 | +21.6 | 0.145 | 2/40 | 0/20 |
| SSIM | StyTR² | +0.0671 | 0.0013 | +52.6 | 0.970 | 40/40 | 20/20 |
| CFSD | StyTR² | -0.0177 | 0.0019 | -9.4 | 0.755 | 33/40 | 16/20 |
| LPIPS | AdaIN | -0.1467 | 0.0022 | -67.2 | 0.998 | 40/40 | 20/20 |
| 内容损失(上游) | AdaIN | -0.9126 | 0.0105 | -87.1 | 1.000 | 40/40 | 20/20 |
| 风格损失(上游 5 层) | AdaIN | +0.0173 | 0.0235 | +0.7 | 0.329 | 13/40 | 8/20 |
| SSIM | AdaIN | +0.2524 | 0.0030 | +85.1 | 1.000 | 40/40 | 20/20 |
| CFSD | AdaIN | -0.0438 | 0.0014 | -31.9 | 0.939 | 38/40 | 20/20 |

## 5. 限定语

- 图源不同：论文 800 对的来源未写；我们的 20 内容 × 40 风格是固定列表（results/r1/eval_list.json）。绝对值不可直比，见 §3 的“差”列只作量级参考。
- FID/ArtFID 用 40 张风格图作参考：40 张参考带来的 FID 偏差 ≈ 10（见 results/r1/fid_n/README.md：N_r 40→1000 时 FID 28.4→14.4），三网共用同一 40 张，**相互比较**不受影响，与论文比受影响。
- CFSD 按 StyleID 描述自写（vgg19 relu3_1 patch 自相似 KL），论文未给公式，口径不确定；我们三网的 CFSD 都远低于论文（0.27/0.42），差别在口径不在模型。
- 预处理：本轮内容/风格都短边 Resize+CenterCrop；R1 是 Resize 到 512² 直接拉伸。锚的差里含这项。
- 各网官方测试脚本的预处理（尺寸、是否裁剪）互不相同；本轮三网统一到同一预处理与同一评测集，因此三网之间可比，与各自论文里的数字不可直比。
- 延迟是 T4 上的前向均值（含风格分支，不含 PNG 落盘），论文 RTX 3090；比值比绝对值可靠。
- 每网独立 try/except；若某行为“失败/部分”，其余行仍有效，见 notes。

## 6. notes（kernel 原样）

- （无）

## 7. 文件

- `results/r1/raw/lab-quartz-02/artifacts/summary.json`（键：models.{adain,samam,stytr2}.metrics.{n,partial,aggregate.KEY.{mean,std,n},set_level.{fid,art_fid},seconds}、models.X.stylise.{forward_seconds_mean,forward_seconds_median,peak_memory_mb,wall_seconds}、models.X.parameters_m、anchor_deltas.KEY.{this_run,earlier,delta}、notes、elapsed_seconds）
- `results/r1/raw/lab-quartz-02/artifacts/table.md`、`report.md`（kernel 生成，英文）；`pairs_<net>.json` 800 行逐对指标；`comparison_grid.jpg` 4 对 × 5 列（内容 / 风格 / AdaIN / SaMam / StyTR²）
- 本文件与 `results/r1/baselines_512.json` 由 `common/post_quartz02.py` 从 summary.json 生成；kernel 生成器 `common/make_lab_quartz02.py`
- 论文数字来源：paper/paper_facts.md（D，Table 1 p. 6）
