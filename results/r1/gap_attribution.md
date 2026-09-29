# R1 复现差距归因：论文 Table 1 的哪些结论在我们的协议下成立、哪些不成立、哪些取决于参考池

来源：`lab-quartz-01`（FID / ArtFID 样本量敏感性，`results/r1/fid_n/`）+ `lab-quartz-02`（AdaIN / StyTR² / SaMam x8 同协议评测，`results/r1/baselines_512.md`）+ `lab-quartz-03`（四网参考池扫描，`results/r1/pool_scan_512.md`）+ `lab-quartz-04`（四网 × StyleID 公开 20 × 40 图源，`results/r1/styleid_set_512.md`）+ `lab-quartz-05`（x8 / x4 × 上游默认协议 + 256² 变体，`results/r1/protocol_set_512.md`）+ `lab-quartz-06`（四网 × content-256 变体同 session，`results/r1/variant_set_256.md`）+ R1 `st-r1-eval-01`（`results/r1/metrics_table.md`）。论文数字全部取自 D 的 `paper/paper_facts.md` §7（Table 1, p.6，pdftotext 逐列核对）、StyleID 行取自 §11.2。写于 09-28 20:3xZ（A），21:3xZ 加 quartz-03，22:1xZ 加 quartz-04（§1D、§3 候选 1 / 3 / 4、CFSD 改判），09-29 00:0xZ 加 quartz-05（§1E、§3 候选 1 / 3b 改判、§6 终稿句）；00:2xZ 修三处（x8 · A / x4 · A 的 ArtFID(输入256) 33.30 / 31.24、Table III 十二行、paper_facts 引用改 §5 测试协议第 58 / 60 行，D 核）并按协调者口径改 §0 / §3 / §6（256² = 事后找到的协议变体、需作者确认；撤“首要来源”）。00:5xZ 候选 (1) 改两层措辞（C lab-lynx-02 ckpt 元数据，5267fc6）。，09-29 02:4xZ 加 quartz-06（§1F、§2 三行、§3 (3b)、§6、§7）。

## 0. 一句话

在我们的 800 对 / 40 张参考 / 512² 协议下，**论文的“SaMam 内容保真优于 StyTR²”成立（LPIPS、CFSD、SSIM、内容损失，成对胜率 76–100%）；“SaMam 的 FID / ArtFID 最低”不成立（三网里 SaMam 的 FID 最高，ArtFID 排序反过来）；FID / ArtFID 的绝对值取决于参考池规模（40 → 1000 张 FID 28.4 → 14.4），LPIPS 等逐对指标不取决于参考池；**四网同池扫描（lab-quartz-03）表明参考池规模只平移绝对值、不改变“SaMam x8 FID / ArtFID 四网最高”**（N_r = 40 / 200 / 1000 下 x8 FID 28.40 / 19.78 / 15.64，次高 x4 26.01 / 18.07 / 14.08；paired bootstrap 200 次 x8 < StyTR²、x8 < AdaIN 频率 0.0）。** 我们与论文的差幅在 SaMam 和 StyTR² 上不同量级、FID 上符号相反——差距不能只归因于协议，SaMam 一侧另有原因（候选见 §3）。**换到 StyleID 公开的 20 × 40 图源（lab-quartz-04）后：我们的 StyTR² 逐位复现 StyleID 自表的 StyTR² 行（LPIPS 0.5445 / CFSD 0.3011 四位全同，FID +0.26）——评测管线对得上 StyleID 协议，“我们的评测有问题”划掉；但四网离 SaMam 论文两行都不靠近（预注册读法 neither_close），x8 仍差论文行 LPIPS +0.096 / FID +3.4 / ArtFID +6.8，论文自己的 StyTR² 行谁也复现不出 → 论文用的 800 对 ≠ StyleID 公开集；公开图源不解释 SaMam 侧差幅，论文私有集无法测。CFSD 三网偏低此前归为“口径差”是错判：是图源效应（四网换图源 ΔCFSD 均 +0.13–0.15）。** **再换到上游 test_image.py 默认输入协议（lab-quartz-05，风格短边 256、内容 512² 原图）x8 仍不靠近论文行（0.4650 / 21.14 / 32.43）；但把内容 / 输出 / 评测分辩率降到 256²（变体，非上游默认）后 x8 的 LPIPS / FID / ArtFID 落入预注册容差（0.3894 / 19.20 / 28.06 vs 0.3884 / 17.946 / 26.305，Δ +0.0010 / +1.25 / +1.76；FID 参考 = 原图文件这一读数；参考 = 网络输入 256² 的读数 FID Δ +2.03 出界 0.03），CFSD 反而差 −0.18（0.0895 vs 0.2703，不在判据内）；x4 两协议都不靠近。论文未写 Table 1 的评测分辩率与图集（paper_facts §5 测试协议第 58 行），“论文在 256² 输出上评测”是**事后找到的协议变体，需作者确认**。据此候选 (3b) 按预注册成立（限 256² 输出变体、三列），候选 (1) 分两层：发布 x8 的训练配置与论文所述不同是 ckpt 字段证实的事实（C lab-lynx-02：相同 2 项、不同 6 项），是否解释差距无法判定、256² 下非必需。主结论不变：三图源 512² 上 x8 的 LPIPS 优于 StyTR² / AdaIN，FID / ArtFID 不占优。** **quartz-06（四网同 session 的 256² 变体）：x8 对 StyTR² / AdaIN 的成对 LPIPS 优势保持且幅度更大（−0.0788 / 98.4%，−0.1431 / 99.6%），主结论在两个评测分辩率下都成立；256² 下四网 FID / ArtFID 排序 x8 居中（FID 第 3 / ArtFID 第 2，不是最低）；同一 256² 变体下 StyTR² 远低于其论文行（Δ −0.031 / −7.17 / −11.34），所以该变体不是论文整表的协议（§1F）。**

## 1. 三组事实

**A. 管道等价（锚）**：lab-quartz-02 与 lab-quartz-01 在同一 800 对上再跑官方 x8，两次锚逐位相同（LPIPS 0.4681 / FID 23.99034 / ArtFID 36.689 / SSIM 0.5743），与 R1 的差 LPIPS −0.0014 / FID −0.12 / ArtFID −0.20 / CFSD +0.004 / SSIM −0.006 / 内容 −0.011 / 风格 +0.0004 / 前向 +0.002 s（PNG 量化 + 短边裁切 vs 拉伸的量级）。新号 notebook、B 的 `metrics_suite`、C 的加载器与 R1 的 `metrics.py` 管道等价，下面三组数字可以互相并排。

**B. 参考池敏感性（lab-quartz-01，仅 SaMam x8）**：

| 变量 | 结果 |
| --- | --- |
| 风格化张数 N_s（参考固定 40 张） | 50 → 25.32 ± 0.94；200 → 24.19 ± 0.45；800 → 23.99；1/N 外推 FID_∞ ≈ 23.87（800 → ∞ 只再降 0.12） |
| 参考张数 N_r（lab-subset 风格池，20 内容 × N_r） | 40 / 100 / 200 / 400 / 700 / 1000 → FID **28.40 / 22.60 / 19.84 / 16.96 / 15.53 / 14.37**；ArtFID 42.59 → 22.24；LPIPS 0.442–0.449 不动 |
| “选哪 40 张” | 同一模型、三个不同的 40 张参考集：23.99 / 25.47 / 28.40 → ±2–4 FID |
| bootstrap 1000 次（40 张参考） | both 95% 区间 24.29–28.22（半宽 ≈ 2）；只重采风格化侧 23.60–24.53 |

**C. 同协议基线（lab-quartz-02，同 session、同 800 对、同 40 张参考、同预处理、同指标代码）**：

| 网络（权重来源） | LPIPS↓ | FID↓ | ArtFID↓ | CFSD↓ | 内容损失↓ | 风格损失↓ | SSIM↑ | 前向 s/张(T4) | 峰值 MB | 参数 M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AdaIN（naoto0804/pytorch-AdaIN @47950d0 release decoder.pth + vgg_normalised 编码器，PyTorch 复现版） | 0.6148 | **19.74** | **33.50** | 0.1819 | 2.058 | 1.133 | 0.322 | **0.055** | 185 | 7.011 |
| SaMam x8（官方 Drive ckpt，锚） | **0.4681** | 23.99 | 36.69 | **0.1381** | **1.145** | 1.150 | **0.574** | 0.135 | 257 | 19.772 |
| StyTR²（diyiiyiii/StyTR-2 @c11ea32 官方 iter_160000 三件） | 0.5344 | 21.13 | 33.95 | 0.1558 | 1.590 | **0.949** | 0.507 | 0.354 | 1290 | 35.394 |
| 论文 Table 1 SaMam（图源未知，RTX 3090） | 0.3884 | 17.946 | 26.305 | 0.2703 | — | — | — | 0.034 | — | 18.50 |
| 论文 Table 1 StyTR² | 0.4992 | 25.204 | 39.285 | 0.4226 | — | — | — | 0.385 | — | 35.39 |
| 论文 Table 1 AdaIN | 不在表中（论文没有 AdaIN 的任何定量数字，paper_facts §7） | | | | | | | | | |

逐对成对差（800 对，SaMam − X；SE = sd/√800；胜率 = SaMam 更好的对的比例；分组 = 按 40 张风格取均值后 SaMam 更好的组数）：

| 指标 | SaMam − StyTR² | 胜率 / 风格分组 | SaMam − AdaIN | 胜率 / 风格分组 |
| --- | --- | --- | --- | --- |
| LPIPS | −0.0663 ± 0.0015 | 96% / 40/40 | −0.1467 ± 0.0022 | 99.8% / 40/40 |
| 内容损失 | −0.444 ± 0.006 | 99.8% / 40/40 | −0.913 ± 0.011 | 100% / 40/40 |
| SSIM | +0.0671 ± 0.0013 | 97% / 40/40 | +0.2524 ± 0.0030 | 100% / 40/40 |
| CFSD | −0.0177 ± 0.0019 | 76% / 33/40 | −0.0438 ± 0.0014 | 94% / 38/40 |
| 风格损失 | +0.202 ± 0.009（StyTR² 更贴） | 14% / 2/40 | +0.017 ± 0.024（不显著） | 33% / 13/40 |

**D. StyleID 公开图源（lab-quartz-04，21:26Z → 22:05Z，wallH 0.664；`results/r1/styleid_set_512.md`）**：jiwoogit/StyleID @d4ea655 的 `data/cnt` 20 张 + `data/sty` 40 张（全部 512²，kernel 内 clone、数张数、md5 写进 summary），四网同权重同管道（B 的 metrics_suite，与 quartz-02 / 03 同一份），800 对，参考池 = 那 40 张风格图：

| 网络 | LPIPS↓ | FID↓ | ArtFID↓ | CFSD↓ | SSIM↑ | 内容↓ | 风格↓ | 前向 s | 峰值 MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SaMam x8 | **0.4845** | 21.33 | 33.15 | **0.2880** | **0.543** | **1.187** | 1.219 | 0.131 | 259 |
| StyTR² | 0.5445 | 19.15 | **31.12** | 0.3011 | 0.478 | 1.587 | **0.938** | 0.304 | 1290 |
| AdaIN | 0.6076 | **18.51** | 31.37 | 0.3155 | 0.295 | 1.932 | 1.198 | **0.051** | 208 |
| SaMam x4 | 0.5500 | 19.82 | 32.27 | 0.3251 | 0.459 | 1.334 | 1.293 | 0.406 | 751 |
| 论文 Table 1 SaMam | 0.3884 | 17.946 | 26.305 | 0.2703 | — | — | — | 0.034 | — |
| 论文 Table 1 StyTR² | 0.4992 | 25.204 | 39.285 | 0.4226 | — | — | — | 0.385 | — |
| **StyleID Table 1 StyTR²（同图源，StyleID 自己的 eval_artfid.py）** | **0.5445** | 18.890 | 30.720 | **0.3011** | — | — | — | — | — |

- **附加锚命中**：我们的 StyTR² − StyleID 自表 StyTR² 行 = LPIPS −0.0000 / CFSD −0.0000（四位全同）/ FID +0.261 / ArtFID +0.404，三项全在容差内。B 的 LPIPS（AlexNet）与 CFSD 实现 = StyleID 协议；FID 的 +0.26 是 Inception 特征实现差（两边都是 art_inception 权重）的量级。
- **预注册判据（跑前写死，容差 |ΔLPIPS| ≤ 0.02 且 |ΔFID| ≤ 2.0 且 |ΔArtFID| ≤ 3.0）**：(i) x8 靠近论文 SaMam 行 → **否**（Δ +0.0961 / +3.386 / +6.848，CFSD +0.0177）；(ii) StyTR² 靠近论文 StyTR² 行 → **否**（Δ +0.0453 / −6.053 / −8.161，CFSD −0.1215）；(iii) 符号一致 → LPIPS 同号、FID / ArtFID 反号；读法 = **neither_close**。x4 对同一论文行 Δ +0.1616 / +1.876 / +5.969（只有 FID 在容差内）。
- **图源效应（quartz-04 − quartz-02，同权重同管道，只换 800 对）**：x8 ΔLPIPS +0.0164 / ΔFID −2.66 / ΔArtFID −3.54 / ΔCFSD +0.1499；StyTR² +0.0101 / −1.97 / −2.83 / +0.1453；AdaIN −0.0073 / −1.23 / −2.13 / +0.1336；x4（对 R1 x4@512）+0.0173 / −1.46 / −1.88 / +0.1425。四网同号同量级 = 共同平移；SaMam x8 相对 StyTR² 的差型不变（LPIPS 优 −0.0599 ± 0.0018、胜率 91.8%；SSIM +0.0659、94.0%；内容 −0.400、99.9%；CFSD −0.0131、63.7%；风格 +0.281，StyTR² 更贴 93%；FID 差 +2.18、ArtFID 差 +2.03）。x8 − AdaIN：LPIPS −0.1230（96.9%）、SSIM +0.2486（100%）、CFSD −0.0275（82.5%）、风格 +0.022 ± 0.049 不显著。
- CUDA 守卫（上游 StyTR-2 `models/transformer.py` 导入时写 `CUDA_VISIBLE_DEVICES="2, 3"`，C 查明）：quartz-04 建模前后存 / 恢复该变量，四网建模后 `device_count` 均 2，无异常；quartz-02 / 03 因 Inception 先于 StyTR-2 导入触发 device_count 缓存、且 wrapper 权重全 map_location=cpu 而未中招（quartz-03 COMPLETE 证实）。

**E. 上游默认输入协议 + 256² 变体（lab-quartz-05，23:07Z → 23:37Z，代码 1770 s，wallH 0.501；`results/r1/protocol_set_512.md`）**：同 quartz-04 图源（20 + 40，全 512²），只跑 x8 / x4，前向 = 上游双输入 forward。协议 A = 上游 `TEST/test_image.py` 默认（九条 argparse / 变换默认值 kernel 内从 pinned checkout b0911ac 读回核对 9/9：风格 `--style-size` 256 短边 Resize 无裁剪 test_utils.py:32–36、内容只 ToTensor 原尺寸 :39–43、PNG 输出保持内容尺寸 test_image.py:47 / test_utils.py:19–23、无 resize 回原尺寸），协议 B = 变体（内容也 Resize 256，输出 256²，指标分辩率 256）。每协议 FID 两种参考（原图文件 / 网络输入 256²）。

| 配置 | LPIPS↓ | FID(原图)↓ | ArtFID(原图)↓ | FID(输入256) | ArtFID(输入256) | CFSD↓ | SSIM↑ | 内容↓ | 风格↓ | 前向 s | 峰值 MB | 输出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| x8 · A 上游默认 | 0.4650 | 21.14 | 32.43 | 21.73 | 33.30 | 0.2926 | 0.550 | 1.210 | 1.950 | 0.126 | 251 | 512² |
| **x8 · B 内容 256（变体）** | **0.3894** | **19.20** | **28.06** | 19.98 | 29.15 | 0.0895 | 0.603 | 1.153 | 1.737 | 0.047 | 127 | 256² |
| x4 · A 上游默认 | 0.5179 | 19.22 | 30.70 | 19.58 | 31.24 | 0.3312 | 0.507 | 1.364 | 1.611 | 0.358 | 721 | 512² |
| x4 · B 内容 256（变体） | 0.4486 | 20.58 | 31.26 | 20.62 | 31.32 | 0.1015 | 0.543 | 1.340 | 1.146 | 0.118 | 250 | 256² |
| x8 · quartz-04 风格 512 | 0.4845 | 21.33 | 33.15 | — | — | 0.2880 | 0.543 | 1.187 | 1.219 | 0.131 | 259 | 512² |
| 论文 Table 1 SaMam | 0.3884 | 17.946 | 26.305 | — | — | 0.2703 | — | — | — | 0.034 | — | 未写 |

（ArtFID(输入256) 列 = (1 + LPIPS)(1 + FID(输入256)) 手算，raw 无该键：x8 · A (1 + 0.4650)(1 + 21.7292) = 33.30——09-29 00:2xZ 修正，此前误写 33.55 / 31.23，D 已核。）

- **预注册判据（容差同 quartz-04；任一 FID 参考读数落入即算靠近）→ `protocol_detail_holds`**：x8 · B 的 fid_files 读数 Δ +0.0010 / +1.250 / +1.756 三项全在容差内；同变体 fid_inputs 读数 Δ +0.0010 / +2.032 / +2.842（FID 出界 0.03）；x8 · A 不靠近（Δ +0.0766 / +3.192 / +6.127）；x4 · A Δ +0.1295 / +1.278 / +4.394、x4 · B Δ +0.0602 / +2.633 / +4.954，都不靠近。CFSD 只报不判：x8 · B 0.0895（Δ −0.181）、x8 · A 0.2926（Δ +0.022）。
- **协议效应**：风格图 512 → 256（A − quartz-04）x8 ΔLPIPS −0.0195 / ΔFID −0.19 / ΔArtFID −0.72 / ΔCFSD +0.005——几乎不动；内容 / 输出 / 评测分辩率 512 → 256（B − A）x8 ΔLPIPS −0.0756 ± 0.0020（800 对逐对，93.5% 的对、40/40 风格）/ ΔFID −1.94 / ΔArtFID −4.37 / ΔCFSD −0.203 ± 0.007（99.9%）/ ΔSSIM +0.053；x4 ΔLPIPS −0.069 / ΔFID +1.35 / ΔCFSD −0.230。把三列拉进容差的是分辩率，与 R1 自建集上 x8 0.470@512 → 0.435@256 同向。
- **没有一个协议同时对上四列**：LPIPS / FID / ArtFID 对上 256² 输出，CFSD 对上 512²（B 的 CFSD 按构造随特征位置数变化，512² → 256² 从 0.29 到 0.09；它在 512² 上与 StyleID 自表逐位一致）。论文未写 Table 1 的评测分辩率，效率列注明 512² 输出（paper_facts §5 测试协议第 58 / 60 行（定量表条 / 效率条））。旁证：论文 Table III 十二行消融（A1–F2）ArtFID 26.29–29.72 / FID 17.86–19.84 / LPIPS 0.388–0.471 与 x8@256 的 28.06 / 19.20 / 0.3894 同量程，x8@512 的 ArtFID 32.4–33.2 落在整个消融量程之外。
- 图源 / 守卫：clone 20 + 40 全 512² status ok；mamba CUDA 扫描 ok；建模后 device_count 均 2；notes 空、无 error；四配置均 800 对完整。

**F. 四网 × content-256 变体（lab-quartz-06，02:08Z → 02:23Z，代码 866 s，wallH 0.254；`results/r1/variant_set_256.md`）**：同 quartz-04 / 05 图源（20 + 40，全 512²，status ok），四网（x8 / StyTR² / AdaIN / x4）**同 session** 跑 quartz-05 的协议 B（内容 Resize 256 + CenterCrop 256、风格短边 256 无裁剪、输出 256²、指标 256）；x8 / x4 重跑不复用 quartz-05 数字（锚：x8 / x4 与 quartz-05 · B 的 LPIPS / FID / ArtFID / CFSD 之差全部 < 0.004）；FID 两种参考（原图文件 / 网络输入 256²）都报，判据用原图参考、输入参考只报。三问与容差写死在 kernel 的 CRITERIA（登记 0710978）。

| 配置 @256² | LPIPS↓ | FID(原图)↓ | ArtFID(原图)↓ | FID(输入256) | ArtFID(输入256) | CFSD | SSIM↑ | 内容↓ | 风格↓ | 前向 s | 峰值 MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SaMam x8 | 0.3894 | 19.20 | 28.06 | 19.98 | 29.15 | 0.0895 | 0.603 | 1.153 | 1.737 | 0.047 | 127 |
| StyTR² | 0.4682 | 18.03 | 27.94 | 18.59 | 28.76 | 0.0962 | 0.515 | 1.664 | 1.417 | 0.027 | 243 |
| AdaIN | 0.5326 | 17.93 | 29.01 | 18.76 | 30.29 | 0.1087 | 0.299 | 2.042 | 1.606 | 0.015 | 91 |
| SaMam x4 | 0.4486 | 20.58 | 31.26 | 20.62 | 31.32 | 0.1015 | 0.543 | 1.340 | 1.146 | 0.126 | 265 |
| 论文 Table 1 SaMam 行 | 0.3884 | 17.946 | 26.305 | – | – | 0.2703 | – | – | – | – | – |
| 论文 Table 1 StyTR² 行 | 0.4992 | 25.204 | 39.285 | – | – | 0.4226 | – | – | – | – | – |

- **(i) `kept_both`——256² 下 x8 的成对 LPIPS 优势是否保持**：x8 − StyTR² LPIPS −0.0788 ± 0.0014（SE，800 对逐对；胜率 98.4%，40/40 风格）、x8 − AdaIN −0.1431 ± 0.0022（99.6%，40/40）；512² 参照（quartz-04）−0.0599 / 91.8%、−0.1230 / 96.9%。事实句：**256² 变体下成对 LPIPS 优势保持且幅度更大**；SSIM / CFSD / 内容损失同向（x8 − StyTR² SSIM +0.0874 98.4%、CFSD −0.0067 78.9%、内容 −0.511 100%），风格损失仍反向（+0.32，StyTR² 在 39/40 风格更贴）。结论层只写：主结论在两个评测分辩率下都成立（不外推到其它分辩率）。
- **(ii) `x8_middle`——256² 下四网 FID / ArtFID 排序**：FID(原图) AdaIN 17.93 < StyTR² 18.03 < x8 19.20 < x4 20.58；ArtFID(原图) StyTR² 27.94 < x8 28.06 < AdaIN 29.01 < x4 31.26；FID(输入256) StyTR² 18.59 < AdaIN 18.76 < x8 19.98 < x4 20.62；ArtFID(输入256) StyTR² 28.76 < x8 29.15 < AdaIN 30.29 < x4 31.32。x8 名次 FID 3 / ArtFID 2（512² 时双双第 4）——排序变了，但 x8 不是最低；x8 与 StyTR² 的 ArtFID 差 0.12 远小于 40 张参考的 bootstrap 半宽（512² 下 FID ≈ 2），只写“接近”不排名。
- **(iii) `not_close`——StyTR²@256 是否落入论文 StyTR² 行**：StyTR²@256 = 0.4682 / 18.03 / 27.94（输入参考 18.59 / 28.76）vs 论文 0.4992 / 25.204 / 39.285 → Δ −0.0310 / −7.172 / −11.342（输入参考 −6.614 / −10.523），三项全出容差（|ΔLPIPS| ≤ 0.02、|ΔFID| ≤ 2.0、|ΔArtFID| ≤ 3.0），两种参考读数都不靠近；同 kernel 内 x8@256 再次落入（原图参考 Δ +0.0010 / +1.250 / +1.756；输入参考 FID +2.032 出界 0.03）；x4@256 不靠近（Δ +0.0602 / +2.633 / +4.954）。**推论：同一 256² 变体不能同时解释论文的 x8 行与 StyTR² 行，所以它不是论文整表的协议；论文 x8 行与该变体的形似仍是事后发现，需作者确认。**
- 256 − 512（本 kernel − quartz-04 常量，同图源同权重）：x8 ΔLPIPS −0.095 / ΔFID −2.13 / ΔArtFID −5.09 / ΔCFSD −0.199；StyTR² −0.076 / −1.12 / −3.18 / −0.205；AdaIN −0.075 / −0.58 / −2.36 / −0.207；x4 −0.101 / +0.76 / −1.01 / −0.224——LPIPS 与 CFSD 是四网共同下移（CFSD 按构造随特征位置数变），FID 只有 x8 降得多（−2.1；其它 −0.6 … −1.1，x4 反升）。
- 守卫：建模后 device_count 均 2（Kaggle T4 × 2 会话，模型只放 cuda:0）；notes 空、无 error；四网均 800 对完整；kernel 内成对统计与本机从 pairs_*.json 复算逐位一致（`variant_set_256.md` §3 两列）。

## 2. 逐条判定

| 论文 Table 1 的主张 | 我们协议下的数字 | 判定 |
| --- | --- | --- |
| SaMam 内容保真优于 StyTR²：LPIPS 0.388 < 0.499（比 1.285），CFSD 0.270 < 0.423 | LPIPS 0.468 < 0.534（比 1.142；成对 −0.066，96%，40/40 风格）；CFSD 0.138 < 0.156（76%，33/40）；SSIM 0.574 > 0.507；内容损失 1.145 < 1.590（论文无此两项） | **成立**（方向与显著性），幅度比论文小；逐对指标，**不取决于参考池**；**换图源仍成立（quartz-04，StyleID 公开集）**：LPIPS 0.4845 < 0.5445（成对 −0.0599，91.8%）、SSIM 0.543 > 0.478（94.0%）、内容 1.187 < 1.587（99.9%）、CFSD 0.2880 < 0.3011（63.7%，弱）；256² 变体（quartz-06，§1F）下同样成立：成对 LPIPS −0.0788（98.4%，40/40 风格） |
| SaMam 内容保真优于 AdaIN | LPIPS 0.468 < 0.615，SSIM 0.574 > 0.322，CFSD 0.138 < 0.182，成对 94–100% | **成立**（论文无 AdaIN 数字，本条是我们的补充）；StyleID 图源上同样成立（LPIPS −0.1230 96.9%、SSIM +0.2486 100%、CFSD −0.0275 82.5%）；256² 变体下 LPIPS −0.1431（99.6%）、SSIM +0.3043（100%） |
| SaMam 的 FID 最低（17.9，StyTR² 25.2） | 三网 FID：AdaIN 19.74 < StyTR² 21.13 < **SaMam 23.99** | **不成立**（40 张参考、我们的图源）；差 2.9–4.3 与 40 张参考的 bootstrap 半宽 ≈ 2 同量级，三网共用参考集故成对噪声更小但无法量化 → 写“不占优”不写“更差”；**参考池规模不翻转（quartz-03）**：同池同内容四网 × N_r = 40 / 200 / 1000，x8 FID 28.40 / 19.78 / 15.64 始终最高，与次高（x4）差 2.39 / 1.71 / 1.56，与 StyTR² 差 2.65 / 2.75 / 2.92，paired bootstrap（同行同列重采样 200 次）x8 < StyTR² 与 x8 < AdaIN 的频率在三个 N_r 全为 0.0 → 在我们的图源上可以写“**四网中 FID 最高**”，不再只是“不占优”；**换到 StyleID 公开图源仍最高（quartz-04）**：x8 21.33 > x4 19.82 > StyTR² 19.15 > AdaIN 18.51；256² 变体（quartz-06）四网 FID AdaIN 17.93 < StyTR² 18.03 < x8 19.20 < x4 20.58，x8 仍不是最低 |
| SaMam 的 ArtFID 最低（26.3，StyTR² 39.3） | AdaIN 33.50 < StyTR² 33.95 < **SaMam 36.69**；拆项：(1+LPIPS) SaMam 1.468 vs StyTR² 1.534（−4.3%），(1+FID) 24.99 vs 22.13（+12.9%） | **不成立**，且**不取决于参考池**（quartz-03）：N_r = 40 / 200 / 1000 下 x8 ArtFID 42.59 / 30.10 / 24.11 都是四网最高（次高 40: x4 41.07；200 / 1000: AdaIN 28.99 / 23.21），LPIPS 优势（1.449 vs StyTR² 1.504）抵不过 FID 劣势；StyleID 图源上亦最高：x8 33.15 > x4 32.27 > AdaIN 31.37 > StyTR² 31.12；256² 变体下 StyTR² 27.94 < x8 28.06 < AdaIN 29.01 < x4 31.26（x8 第 2，与 StyTR² 差 0.12，在参考池噪声内） |
| 风格化更贴风格（论文无直接指标；FID 是其代理） | VGG 五层风格损失 StyTR² 0.949 < AdaIN 1.133 < SaMam 1.150（成对 SaMam − StyTR² +0.20，StyTR² 在 38/40 风格更贴） | 我们图源上 SaMam 离风格统计最远，与 FID 排序自洽；论文未做此主张，作为解释记录 |
| 绝对值 LPIPS 0.388 / FID 17.9 / ArtFID 26.3 / CFSD 0.270 | 0.468 / 23.99 / 36.69 / 0.138 | **不可直比**（图源未知）；FID/ArtFID 差幅（+6.0 / +10.4）小于参考池效应（40 → 1000 张 −14 / −20），按 1000 张参考量级我们是 FID 14–16、ArtFID 22–25；LPIPS 差 +0.080 与参考池无关（见 §3）；CFSD 三网在我们的图源上比论文低 50–63%——**不是口径差**（quartz-04：同图源上我们的 CFSD 与 StyleID 自表逐位相同），是图源效应（换到 StyleID 图源四网 CFSD 各 +0.13–0.15，x8 到 0.2880，离论文 0.2703 只差 +0.018，但见 §3 的 CFSD 段：不能当结构复现证据）；**quartz-05：把输出 / 评测分辩率降到 256² 后 x8 的三个绝对值落入容差（0.3894 / 19.20 / 28.06），CFSD 反而掉到 0.0895——论文的评测分辩率未写，绝对值比较只在“假定论文在 256² 评测”下成立** |
| 效率：Time 0.034 vs StyTR² 0.385 s（11.3×），Params 18.50 vs 35.39 M，MACs 77.1 vs 1283.5 G | T4 前向 0.135 vs 0.354 s（2.6×），AdaIN 0.055 s；参数 19.772 vs 35.394 M（StyTR² 与论文一致；SaMam 多 1.27 M = 口径，thop 只数标准层给 18.57 M ≈ 论文，C 的 R3）；MACs thop 30.7 vs 141.7 G（StyTR² 与论文差 9×，口径问题，C 已析） | **排序成立，比值不成立**（硬件 / 实现 / 口径）；StyTR² 峰值显存 1290 MB 是 SaMam 的 5× |

## 3. 协调者问：我们与论文的差幅，SaMam 与 StyTR² 是否同量级？

| 指标 | SaMam 论文 | SaMam 我们 | Δ（我们 − 论文） | StyTR² 论文 | StyTR² 我们 | Δ（我们 − 论文） | 同量级？ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LPIPS | 0.3884 | 0.4681 | **+0.0797（+20.5%）** | 0.4992 | 0.5344 | +0.0352（+7.1%） | 同号，SaMam 大 2.3× |
| FID | 17.946 | 23.99 | **+6.04（+33.7%）** | 25.204 | 21.13 | **−4.08（−16.2%）** | **符号相反** |
| ArtFID | 26.305 | 36.69 | **+10.38（+39.5%）** | 39.285 | 33.95 | **−5.34（−13.6%）** | **符号相反** |
| CFSD | 0.2703 | 0.1381 | −0.132（−48.9%） | 0.4226 | 0.1558 | −0.267（−63.1%） | 同号（**图源效应**，非口径差——quartz-04 换图源两网各 +0.150 / +0.145，见 §1D；论文的 StyTR² CFSD 0.4226 比 StyleID 自表 / 我们的同图源值 0.3011 高 0.12） |

AdaIN 不在论文 Table 1，无法做同样的检验（paper_facts §7：论文没有 AdaIN 的任何定量数字）。

同一检验换到 StyleID 公开图源（quartz-04，§1D）：

| 指标 | SaMam 论文 | SaMam 我们（StyleID 图源） | Δ | StyTR² 论文 | StyTR² 我们（StyleID 图源） | Δ | StyTR² StyleID 自表 | 我们 − StyleID |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LPIPS | 0.3884 | 0.4845 | **+0.0961** | 0.4992 | 0.5445 | +0.0453 | 0.5445 | **−0.0000** |
| FID | 17.946 | 21.33 | **+3.39** | 25.204 | 19.15 | **−6.05** | 18.890 | +0.26 |
| ArtFID | 26.305 | 33.15 | **+6.85** | 39.285 | 31.12 | **−8.16** | 30.720 | +0.40 |
| CFSD | 0.2703 | 0.2880 | +0.0177 | 0.4226 | 0.3011 | **−0.1215** | 0.3011 | **−0.0000** |

读法：图源换成 StyleID 公开集后，两网相对论文的差幅形状不变（LPIPS 同号、SaMam 大 2.1×；FID / ArtFID 符号相反），而我们对 StyleID 自表的复现是逐位的——所以“SaMam 论文两行都复现不出”不是我们管线的问题，是论文的 800 对 / 参考池与 StyleID 公开集不同（论文自述基线是同集重测，§11）。**能拿到的公开图源不解释 SaMam 侧的差幅**。

**CFSD 单独看（协调者问）**：x8 的 CFSD 0.2880 离论文 0.2703 只差 +0.018，而 LPIPS 差 +0.096——**未解释，与候选 1、3 都相容**：(a) CFSD 只看 patch 自相似结构，对纹理 / 色彩偏移不敏感，四网动态范围窄（0.288–0.325）而 LPIPS 宽（0.48–0.61），本就不是灵敏量；(b) 与“报告模型内容 / 身份约束更强（论文 λ_id2 = 50 vs 代码 1，C 的 R3）、风格化更弱”相容；(c) 论文的 StyTR² CFSD 0.4226 比 StyleID 自表与我们的 0.3011 高 0.12，与一次图源平移的量级（+0.13–0.15）相当——若论文图源对 CFSD 有同样的 +0.12 平移，x8 应报 ≈ 0.41 而论文写 0.27，即 x8 CFSD 靠近论文可能是图源平移与模型差反向抵消的巧合，**不能当作结构复现的证据**。用“共同平移”粗分解（把论文 StyTR² − 公开集 StyTR² = LPIPS −0.045 / FID +6.05 / ArtFID +8.2 当作论文图源相对公开集的平移）：SaMam 模型侧残差 ≈ LPIPS +0.05 / FID +9.4 / ArtFID +15.0；同法 CFSD 残差 +0.14，是四网量程的 4 倍、与 LPIPS 残差不成比例——共同平移假设在 CFSD 列上不自洽，故论文 CFSD 列不宜用我们的管线解读，分解只给量级不作结论。

**判定：不同量级。** 若差距只是协议（图源、参考池规模、预处理、LPIPS 骨干），两网应一起平移——CFSD 正是这样（两网都降一半以上；quartz-04 证明这是图源平移而非口径差）；但 LPIPS 上 SaMam 的偏移是 StyTR² 的 2.3×，FID / ArtFID 上 StyTR² 在我们的集上**比论文更好**而 SaMam **差得多**。可以粗分：LPIPS 的共同部分 ≈ +0.035 归协议（图源 / 预处理），SaMam 多出的 ≈ +0.045 与 FID 上相对 StyTR² 多出的 ≈ +10 另有原因。候选（都是假设，按可检验性排序，未检验前不写进结论）：

1. **发布 x8 的训练配置 ≠ 论文所述（两层措辞，协调者 09-29 00:5xZ）**。**第一层——ckpt 字段证实的事实**（src：C 的 `lab-lynx-02`，`results/r3/lab_summary.json` `checkpoint_metadata`（@5267fc6，blob f7bc35f）与 `results/r3/REPORT_LAB.md` §5；raw `results/r3/raw/lab-lynx-02/artifacts/summary.json`；论文列取自 D 的 `paper/paper_facts.md` §4 / §9）：两枚发布 ckpt 都是完整的 Lightning 2.3.0 ckpt，`hyper_parameters` 含全部 argparse 参数。**x8**：iterations 200000 = global_step = optimizer.step = scheduler = Adam step = LambdaLR.last_epoch（七个计数器全等）、batch_size 8、lr 1e-4（末 2e-5，与代码公式一致）、style_weight 7.0、content_weight 7.0、lambda1 70.0、lambda2 1.0、patch_size 8、无 `gpus` 键（26 键，进程数不可读）；除 content / style 两条数据路径外 24 项全等于 b0911ac `TRAIN/train_SaMam.py` 的代码默认。**x4**：iterations 400000（七计数器全等）、batch_size 4、gpus ['0','1']（双卡 DDP 为 C 的推断）、style_weight 10.0、patch_size 4，content_weight / lambda1 / lambda2 同 x8。**与论文训练描述（1M 迭代、batch 8、lr 1e-4、λs 10、λc 1、λ1 1、λ2 50、patch 4）逐项对照**（C 的 `matches_paper` / `differs_from_paper`）：x8 相同 2 项（batch_size、lr），不同 6 项（iterations 0.2×、style_weight 7 vs 10、content_weight 7 vs 1、lambda1 70 vs 1、lambda2 1 vs 50、patch_size 8 vs 4）；x4 相同 3 项（lr、style_weight、patch_size），不同 5 项（iterations 0.4×、batch_size 4 vs 8（按 DDP 折算每步 8，推断）、content_weight、lambda1、lambda2）。两枚的 iterations 都不是论文的 1M；参数量 / 延迟（18.50 M / 0.034 s）指向 x8，超参 x4 多对上一项——**“论文 = x4 还是 x8”两条线索各指一处，不写成结论**。**第二层——它是否解释指标差距：无法判定，且在 256² 变体下非必需**（推理与数字见下）。但 R1 的 x4@512 = LPIPS 0.5327 / FID 21.28 / ArtFID 34.15 / CFSD 0.1826：FID 比 x8 好 2.8，LPIPS 反而差 0.06，两个公开 ckpt 在 512² 协议下都不靠近论文行。~~可检验：把 x4 放进同 session 与三网并排（≈ 0.15 h）。~~ 已做（quartz-03 / 04 四网并排）：StyleID 公开图源上 x8 Δ +0.0961 / +3.39 / +6.85，x4 Δ +0.1616 / +1.88 / +5.97（只有 FID 在容差内），两个 ckpt 都不靠近论文行，x4 也不比 x8 更像“报告模型”。~~**状态：保留、不升级为结论**——在公开图源排除了“图源解释一切”之后，它是剩下的主要模型侧解释~~ **→ quartz-05 后第二层改判“无法判定、非必需”**：在 StyleID 公开集上，发布 x8 按上游默认协议（风格 256、内容 512²）仍不靠近（0.4650 / 21.14 / 32.43），但输出 / 评测分辩率 256² 的变体让它落入论文行容差（0.3894 / 19.20 / 28.06，Δ +0.0010 / +1.25 / +1.76）；x4 在两协议下都不靠近（256²：0.4486 / 20.58 / 31.26）。存在一个协议使发布 x8 复现论文的 LPIPS / FID / ArtFID → “发布 x8 ≠ 报告模型”不再是解释三列差幅所必需的假设，也不再是“唯一剩余的模型侧解释”。ckpt 与论文训练配置的差是第一层已证实的事实（上列 6 / 5 项），但不能据此写“发布权重复现不出论文行”，也不能反过来说它不影响指标——没有论文配置的权重可比，**是否解释差距无法判定**。CFSD 列（论文 0.2703 vs x8@256 0.0895 / x8@512 0.29）无法用同一协议解释，见 §1E。（原提案文字：在 StyleID 公开集上按上游 `test_image.py` 默认协议跑 x8 / x4 → 已做，quartz-05；此前提案里写的“Resize(256) + CenterCrop(256)”不准确，测试路径只有 Resize 短边 256、无裁剪，对 512² 方图等价。）
2. ~~**FID 排序是否随参考池规模翻转**~~ **→ 排除（lab-quartz-03，21:18Z 完，`results/r1/pool_scan_512.md`）**：四网同池同内容，N_r = 40 / 200 / 1000（首 N_r 张 / 未用画 N_r 张）下 x8 FID 都最高（首：28.40 / 19.78 / 15.64；未用：25.47 / 19.57 / 15.57），四网共同下降 11.0–13.0；预注册判据“N_r = 1000 排序 = N_r = 40 排序”返回 **不一致**，但翻转只发生在 AdaIN ↔ StyTR²（差 −1.22 / +0.07 / +0.76，bootstrap 点估计排序频率 0.75 / 0.28 / 1.00，即两者在噪声内），预注册的三对方向 x8 < StyTR² 否、x8 < AdaIN 否、x4 < x8 是，三个 N_r 全部稳定（频率 0.0 / 0.0 / 1.0）；锚：x8 的六个值与 quartz-01 逐位相同（Δ = 0.000）。原文：论文若用大参考池而我们用 40 张，绝对值差可解释（§1B），但三网**排序**是否也随 N_r 变化只有做了才知道。可检验：`lab-quartz-03`——三网在 quartz-01 的风格池上做 N_r = 40 / 200 / 1000 扫描（20 内容 × N_r，≈ 0.5–0.6 h，A 预算余 3.05 h）。**这是唯一能把“不成立”改判为“取决于参考池”的实验**。→ **已登记（20:4xZ，协调者批准，GitHub d034025，A.json 第 7 条）**：四网 adain / stytr2 / samam_x8 / samam_x4，同 quartz-01 的 seed-0 池顺序（前 1000 张嵌套参考、1000–1999 disjoint 池）与同 20 张 R1 内容，每网 20 × 前 40 画 = 800 张，对 N_r = 40 / 200 / 1000 与 disjoint 池各算 FID / ArtFID；growing-set 扩展（K = 40..100，时间盒 1900 s）；paired bootstrap 200 次。**预注册判据（写进 notebook 首格与 A.json note，不事后挑）：四网 FID 排序在 N_r = 1000 下是否与 N_r = 40 一致；三对方向 samam_x8 < stytr2、samam_x8 < adain、samam_x4 < samam_x8 预先写死。** 顺带覆盖候选 1 的“x4 并排”。
3. **评测集 / 预处理 → 分两层（quartz-04 后）**。(a) **图源**：在能拿到的公开图源（StyleID 20 × 40，与论文同协议同规模）上**不解释** SaMam 侧差幅——四网换图源是共同平移（FID −1.2 … −2.7、CFSD +0.13 … +0.15），x8 仍差论文行 LPIPS +0.096 / FID +3.4 / ArtFID +6.8，且论文自己的 StyTR² 行与 StyleID 自表 / 我们都差 |ΔFID| ≈ 6、|ΔCFSD| ≈ 0.12 → 论文的 800 对 ≠ StyleID 公开集；论文私有集无法测，**不能排除**（写“未排除”不写“排除”）。(b) **协议细节**（预处理 / 分辩率 / 参考池构成）：论文的 800 对来源与分辩率未写；SaMam 的 LPIPS 随分辩率升高（R1 x8：0.435@256 → 0.470@512），StyTR² / AdaIN 的分辩率敏感性我们没测；上游 `test_image.py` 默认把风格图短边 Resize 到 256（无裁剪），我们四网统一用 512² 风格图。**→ quartz-05 后（预注册读法 `protocol_detail_holds`）：(b) 成立，但要说准**——成立的是“输出 / 评测分辩率 256²（内容也 Resize 256）”这一**变体**，不是上游默认；只有 FID 参考 = 原图文件这一读数落入容差（另一读数 FID Δ +2.03 出界 0.03）；只覆盖 LPIPS / FID / ArtFID 三列，CFSD 差 −0.18 且不在判据内；风格图尺寸本身影响很小（ΔLPIPS −0.02 / ΔFID −0.19）。论文没写评测分辩率（paper_facts §5 测试协议第 58 / 60 行（定量表条 / 效率条）），所以“论文在 256² 评测”是**事后找到的协议变体，需作者确认**；旁证是论文 Table III 十二行消融（A1–F2）量程与 x8@256 同量程（§1E）。基线行**不能**同样解释（`lab-quartz-06` 实测，§1F，`results/r1/variant_set_256.md`）：同一 256² 变体下 StyTR² = 0.4682 / 18.03 / 27.94（FID 输入参考 18.59 / 28.76），比其论文行 0.4992 / 25.204 / 39.285 低 0.031 / 7.17 / 11.34，三项全出容差、两种参考都不靠近；AdaIN 0.5326 / 17.93 / 29.01（论文无 AdaIN 行）。**同一 256² 变体不能同时解释论文的 x8 行与 StyTR² 行，所以它不是论文整表的协议；论文 x8 行与该变体的形似仍是事后发现，需作者确认。** (3b) 的限定词因此为：256² 输出变体 + LPIPS / FID / ArtFID 三列 + **不延伸到基线行**。
4. **论文基线行是否由作者在同一集上重测**。若 Table 1 基线数字抄自各自论文 / StyleID 而非同集重测，“同协议应一起平移”的前提就不成立。可由 D 核：论文 Table 1 的 StyleID 行 0.4803 / 24.488 / 37.730 与 StyleID 论文自报值是否一致。**D 已核（20:3xZ，`paper/paper_facts.md` §11，GitHub 1c96089）→ 候选 4 排除，前提成立**：SaMam Table 1（CVF p.6）的 StyleID 行 LPIPS 0.4803 / FID 24.488 / ArtFID 37.730 / CFSD 0.3132 vs StyleID 自报 Table 1（CVF p.6；arXiv 2312.09008v2 相同）0.5055 / 18.131 / 28.801 / 0.2281，4/4 不同，两行各自满足 ArtFID = (1+LPIPS)(1+FID)，不是转录错位；StyTR² 行 0.4992 / 25.204 / 39.285 / 0.4226 vs StyleID 表中 StyTR² 0.5445 / 18.890 / 30.720 / 0.3011，4/4 不同；两表共有的 6 个基线（ArtFlow、StyTR²、AesPA-Net、EFDM、DiffuseIT、StyleID）24 格 0 格相同，SaMam − StyleID 的 FID 全为正（+0.48 … +14.77，比值 1.02–1.74）、CFSD 全为正、LPIPS 4 负 2 正；CFSD 是 StyleID 提出的，2024 年前的基线不可能自报。SaMam 正文 p.7 §4.2 原句：“We obtain the results of the methods by following their official code with default configurations.”；§4.2.2：“We collect 20 content images and 40 style images to synthesize 800 stylized images for each method and show their average metric scores in Table 1.” 全文无“引自原论文”表述。→ 基线是作者同集重测，“同协议应一起平移”按论文自述成立；SaMam 一侧的额外差幅仍要靠候选 1–3 解释。**附带线索**：SaMam 表相对 StyleID 表 FID 系统性偏高而 LPIPS 不然，说明两文的参考池 / 图源不同——与 §1B“FID 绝对值随参考池 14–28”一致。StyleID 的 20 内容 + 40 风格评测图公开在 jiwoogit/StyleID `data/cnt/00–19.png`、`data/sty/00–39.png`（README @d4ea655：randomly selected inputs from MS-COCO and WikiArt；协议 center-crop 512²；LPIPS AlexNet；评测用 matthias-wright/art-fid `evaluation/eval_artfid.py`）；SaMam 是否用的正是这 800 张论文未写。**后续已批**：在这公开的 20 × 40 上跑四网（adain / stytr2 / samam_x8 / samam_x4）——唯一能把“图源”与“权重”两个候选分开的实验。**已登记 `lab-quartz-04`（20:5xZ，GitHub 528c1ff，A.json 第 8 条，needH 0.5 / timeoutSec 4200 / priority 4）**。图源只认 jiwoogit/StyleID 的 data/cnt + data/sty（kernel 内 clone，先数张数并把文件名 / md5 / 尺寸写进 summary，不是 20 + 40 就中止，不拿别的图替）；四网同一预处理（短边 Resize + CenterCrop 512²），800 对，参考池 = 那 40 张风格图，指标与 R1 同口径（LPIPS AlexNet / FID art_inception / ArtFID / CFSD / SSIM / VGG）。**预注册判据（写死在 job 模块）**：(i) samam_x8 是否落在论文行 0.3884 / 17.946 / 26.305 的容差内；(ii) stytr2 是否落在 0.4992 / 25.204 / 39.285 的容差内；(iii) 两网（我们 − 论文）在 LPIPS / FID / ArtFID 上的符号是否一致；容差 |ΔLPIPS| ≤ 0.02 且 |ΔFID| ≤ 2.0 且 |ΔArtFID| ≤ 3.0（取 quartz-01 中 N_r = 40 的 bootstrap 半宽 ≈ 2 为 FID 容差；CFSD 只报不判）。**三种结局的读法（跑前写死）**：都靠近 → 图源；只有 stytr2 靠近 → 权重（发布 x8 ≠ 报告模型）；都不靠近 → 另有协议细节；（第四种：只有 samam 靠近 → 意外，查 StyTR² 权重 / 协议）。附加锚：stytr2 对 StyleID 自己表中的 StyTR² 行 0.5445 / 18.890 / 30.720（同图源、StyleID 自己的管道）；x4 对同一论文行另报，若 x4 靠近而 x8 不靠近 → 报告模型更像 x4 发布版。**→ 已完成（22:05Z，wallH 0.664，`results/r1/styleid_set_512.md`）**：读法 = neither_close；附加锚命中（StyTR² 与 StyleID 自表逐位一致）；x4 不靠近。结论转入候选 3(a) 与候选 1 的状态说明；候选 4 本身（基线是否同集重测）维持“排除”。
5. 不可检验：论文的评测集若与 SaMam 训练分布更近（三网都用 COCO + WikiArt 训练，我们的集也来自这两者，所以我们这边没有明显的不对称）。

## 4. 哪些量取决于参考池、哪些不

- **强烈取决于参考池规模**：FID、ArtFID 的绝对值（SaMam：N_r 40 → 1000 时 28.4 → 14.4，−14；ArtFID −20）；“选哪 40 张” ±2–4。任何与论文 17.9 / 26.3 的绝对比较在不知论文 N_r 时无意义。
- **不取决于参考池（已测，lab-quartz-03）**：四网 FID / ArtFID 的排序中“x8 最高”这一项（N_r = 40 / 200 / 1000，首 / 未用两种参考都成立）；只有 AdaIN ↔ StyTR² 的相对次序在噪声内摆动（差 ≤ 1.2）。growing-set（20·K 张 vs 前 K 张参考，K = 40 / 60 / 80，K = 100 被时间盒截断于第 87 张画）排序同样不变。
- **不取决于参考池**：LPIPS（N_r 40 → 1000 时 0.442–0.449 不动）、CFSD、SSIM、内容 / 风格损失——全是逐对指标；因此 §2 前两行的“成立”与 §3 的 LPIPS 差幅不受参考池影响。
- **不取决于风格化张数 N_s**：800 张已饱和（800 → ∞ 只再降 0.12），论文的 800 与我们的 800 在这一点上对等。

## 5. 严格限定语

1. 论文数字全部来自 `paper/paper_facts.md` §7（Table 1, p.6）；效率数字是 512² / RTX 3090；论文对 AdaIN 没有任何定量数字。
2. 我们的 FID / ArtFID 用 40 张风格图作参考（= 论文协议的 40 张风格图数，但**参考池是否只有这 40 张论文未写**），Inception 权重为 ArtFID 的 art_inception.pth；N < 5000 时 StyleID 的 art_fid_inf 退化为普通 FID。这不是论文协议的复现，只是我们内部的一致协议。
3. 我们的 800 对 = COCO val2017 文件名升序前 20 × WikiArt 按 md5 排序每流派轮取 40（`results/r1/eval_list.json`）；论文 800 对来源未写。绝对值不可直比。
4. 预处理：quartz-02 三网统一 Resize(短边 512) + CenterCrop 512²，输出 8-bit PNG 后评测；R1 是 Resize 到 512² 拉伸；各网各自论文的预处理互不相同。LPIPS 用 AlexNet 骨干（论文未写骨干）。CFSD 按 StyleID 描述实现——**quartz-04 在 StyleID 公开图源上对 StyTR² 复现了 StyleID 自表的 LPIPS 0.5445 / CFSD 0.3011（四位全同），FID +0.26**，即我们的 LPIPS / CFSD 口径 = StyleID 协议，FID 与 StyleID 的 eval_artfid.py 只差 Inception 实现量级；与 SaMam 论文表能否直比仍取决于论文图源（未知）。
5. 权重来源：SaMam = 官方 Google Drive `SaMam_patchsize_x8.ckpt`（README 默认配置）；StyTR² = diyiiyiii/StyTR-2 @c11ea32 官方发布 `*_iter_160000.pth` 三件（embedding / transformer / decoder）；AdaIN = naoto0804/pytorch-AdaIN @47950d0 的 release `decoder.pth` + `vgg_normalised.pth` 编码器（PyTorch 复现版权重，不是 Huang & Belongie 原始 Torch 权重）。全部经新号 dataset lab-weights / lab-refnets 挂载，md5 见 BRIEF §1 / C 的 app/NOTES.md §1。
6. 参考池扫描：quartz-01 只有 SaMam x8，quartz-03 四网同池；池里的画作（lab-subset data512/style，预裁 512²，seed-0 顺序前 40 张用于风格化）与 R1 的 40 张原图不是同一批，两阶段绝对值不能互换（同一 x8 在两组 40 张上 LPIPS 0.4486 vs 0.4681、FID 28.40 vs 23.99）。quartz-03 的 FID 用 in-memory 8-bit 量化特征（quartz-01 已校与 PNG 路径 |ΔFID| < 1e-4）。x4 在 512² 前向 0.423 s（x8 0.113 s，同 session）。
7. 单卡 T4、单次运行；FID 无重复（bootstrap 给的是重采样区间不是重跑区间）；逐对指标的 SE 由 800 对算得，风格 / 内容分组数给的是稳健性不是显著性检验。
8. quartz-04 的图源只认 jiwoogit/StyleID @d4ea655 的 `data/cnt` + `data/sty`（20 + 40，全部 512²，md5 在 `styleid_set_512.json`）；SaMam 论文是否用的正是这 800 张未写（paper_facts §11.4），quartz-04 的结果表明**不是**（论文 StyTR² 行与同图源的 StyleID / 我们都不符）。四网风格图统一 512²（SaMam 官方 test_image.py 默认风格图 256² 中心裁，未按其默认），参考池 = 那 40 张风格图。
9. quartz-05 的“上游默认”指 `TEST/test_image.py` 的 argparse 默认与 `TEST/test_utils.py` 的变换（九条 file:line 证据在 `results/r1/protocol_set_512.md` §0，kernel 内读回核对 9/9）；ckpt 用 Drive 发布权重（默认路径是作者私有路径）；x4 是 `--patch-size` 默认 8 的变体；256² 协议是变体不是默认；协议 B 的指标在 256² 上算（内容 / 风格参考按 256 载入，FID 由 256² 输出 Resize(512) 进 Inception）；CFSD 按构造随分辩率变化，跨分辩率不可比。

## 6. 建议写法与后续

- 终稿 Table 1：我们的三行（AdaIN / SaMam x8 / StyTR²，同协议）并排 + 论文两行灰色（SaMam / StyTR²）；正文一句：“同协议下 SaMam 内容保真最好（LPIPS / SSIM / CFSD / 内容损失，800 对成对胜率 ≥ 76%，LPIPS / SSIM ≥ 96%），风格统计与 FID / ArtFID 不占优；论文的 FID / ArtFID 排序未在我们的图源与 40 张参考协议下复现；FID 绝对值随参考池规模在 14–28 之间变动（40 → 1000 张），与论文 17.9 的差不能解读”。
- ~~`lab-quartz-03`~~ **已完成（wallH 0.552）**：§2 的两个“不成立（未测）”定性为**“不成立，且不取决于参考池”**；数字见 `results/r1/pool_scan_512.md`；终稿可写“FID / ArtFID 排序在 40–1000 张参考下稳定，SaMam x8 始终最高”。A 预算：0.948 + 0.552 = 1.500 / 4 h（quartz-04 在跑，预计 +0.55）。
- ~~D 核对 §3 候选 4~~ 已核（1c96089）：候选 4 排除，见 §3。~~StyleID 公开 20 × 40 评测图上跑四网 → 已登记 `lab-quartz-04`（528c1ff）~~ **已完成（wallH 0.664，`results/r1/styleid_set_512.md`）**：neither_close；附加锚命中。A 预算：1.500 + 0.664 = **2.164 / 4 h**。
- **终稿归因段建议写法（quartz-04 后）**：“我们在自建的 800 对和 StyleID 公开的 20 × 40 评测图上都未复现论文 Table 1 的 SaMam 行与 StyTR² 行；在 StyleID 图源上我们的 StyTR² 与 StyleID 论文自报值逐位一致（LPIPS 0.5445、CFSD 0.3011，FID +0.26），说明评测管线与公开协议一致、差距不来自评测实现。四网换图源呈共同平移（FID −1.2 … −2.7，CFSD +0.13 … +0.15），SaMam x8 相对论文行的差幅（LPIPS +0.10、FID +3.4、ArtFID +6.8）在公开图源上不消失；论文评测集未公开，图源解释不能排除；发布的两个 ckpt（x8 / x4）与论文描述的训练配置（λs = 10、1M 迭代、4×）不一致，是剩下的主要模型侧候选，未能判定。” CFSD 只报数字，不写“CFSD 接近论文”。
- ~~提案 `lab-quartz-05`~~ **已做（wallH 0.501，`results/r1/protocol_set_512.md`）→ 终稿归因段再改一句**：“按上游测试脚本的默认输入协议（风格短边 256、内容原尺寸 512²）发布的 x8 权重仍不靠近论文行（LPIPS 0.465 / FID 21.1 / ArtFID 32.4）；把内容、输出与评测分辩率降到 256² 后，LPIPS / FID / ArtFID 落入我们预先设定的容差（0.389 / 19.2 / 28.1 vs 0.388 / 17.9 / 26.3），CFSD 反而降到 0.09（论文 0.27）。论文没有写 Table 1 的评测分辩率与图集；‘论文质量指标在 256² 输出上评测’是事后找到的协议变体，与三列数字相容、与 CFSD 列不相容，需作者确认。据此，我们把‘发布权重与报告模型不同’分两层写：发布 x8 的训练配置与论文所述不同是 ckpt 字段证实的事实（x8 与论文相同 2 项、不同 6 项：迭代 200k vs 1M、λs 7 vs 10、λc 7 vs 1、λ1 70 vs 1、λ2 1 vs 50、patch 8 vs 4；src `results/r3/lab_summary.json` checkpoint_metadata，C lab-lynx-02）；它是否解释指标差距无法判定，且在 256² 变体下非必需。” **口径（协调者 09-29 00:1xZ 定稿）**：① 在 512²（我们能构造的任何协议，含上游默认）下发布 x8 不复现论文行；把内容 / 输出 / 评测全部降到 256² 后 LPIPS / FID / ArtFID 三列落入容差，CFSD 不符；论文未写评测分辩率与图集。② 256² 一律称“事后找到的协议变体，需作者确认”，不写“首要来源”（00:0xZ 版此句已撤）。③ 候选 (1) 写“未判定、非必需”，不再写“发布权重复现不出论文行”（00:5xZ 再细化为两层：ckpt 字段证实的配置差 = 事实；是否解释差距 = 无法判定、256² 下非必需）。④ 主结论不变：三图源 512² 上 x8 LPIPS 优于 StyTR² / AdaIN，FID / ArtFID 不占优。A 预算：2.164 + 0.501 = **2.665 / 4 h**。
- ~~`lab-quartz-06`~~ **已完成（wallH 0.254，`results/r1/variant_set_256.md`）**：(i) `kept_both`、(ii) `x8_middle`、(iii) `not_close`（§1F）→ 终稿归因段再加两句：“同一 256² 变体下，SaMam x8 对 StyTR² / AdaIN 的成对 LPIPS 优势保持且幅度更大（−0.079 / 98.4%，−0.143 / 99.6%），主结论在两个评测分辩率下都成立；但 StyTR² 在该变体下（LPIPS 0.468 / FID 18.0 / ArtFID 27.9）远低于其论文行（0.499 / 25.2 / 39.3）——同一 256² 变体不能同时解释论文的 x8 行与 StyTR² 行，所以它不是论文整表的协议；论文 x8 行与该变体的形似仍是事后发现，需作者确认。” (3b) 限定词：256² 输出变体 + 三列 + **不延伸到基线行**；FID 两种参考读数都保留并标清口径。A 预算：2.665 + 0.254 = **2.919 / 4 h**（新号）。

## 7. 文件

- `results/r1/protocol_set_512.md`、`protocol_set_512.json`（quartz-05，`common/post_quartz05.py` 生成；§0 九条上游默认证据、§1 判据读数、§1b 事后归结、§2 配置表、§3 协议效应）；raw `results/r1/raw/lab-quartz-05/artifacts/`（summary.json、report.md、table.md、pairs_{samam_x8,samam_x4}__{upstream_default,content_256}.json、comparison_grid.jpg）；kernel `common/make_lab_quartz05.py` → `common/kernels/lab-quartz-05/main.ipynb`；
- `results/r1/variant_set_256.md`、`variant_set_256.json`（quartz-06，`common/post_quartz06.py` 生成；§1 三问读数与逐网 vs 论文行、§2 四网表、§3 成对差（kernel 内 + 从 pairs 复算两列）、§4 分辩率效应与锚；同一脚本把 §6 追加节写进 `protocol_set_512.md`）；raw `results/r1/raw/lab-quartz-06/artifacts/`（summary.json、report.md、table.md、pairs_{samam_x8,stytr2,adain,samam_x4}.json、comparison_grid.jpg）；kernel `common/make_lab_quartz06.py` → `common/kernels/lab-quartz-06/main.ipynb`（job 模块 variant_eval.py）。
- `results/r1/styleid_set_512.md`、`styleid_set_512.json`（quartz-04，`common/post_quartz04.py` 生成；含 §0 判据读数、§0b 事后归结、四网表、图源效应、图源 md5）；raw `results/r1/raw/lab-quartz-04/artifacts/`（summary.json、report.md、table.md、pairs_{samam_x8,stytr2,adain,samam_x4}.json、comparison_grid.jpg）；kernel `common/make_lab_quartz04.py` → `common/kernels/lab-quartz-04/main.ipynb`；
- `results/r1/pool_scan_512.md`、`pool_scan_512.json`（quartz-03，`common/post_quartz03.py` 生成）；raw `results/r1/raw/lab-quartz-03/artifacts/`（summary.json、report.md、table.md、fid_vs_references.svg；features/*.npy 留 Kaggle）；
- `results/r1/fid_n/README.md`、`summary.json`、4 × svg（quartz-01）；`results/r1/baselines_512.md`、`baselines_512.json`（quartz-02，含成对差与读数）；`results/r1/metrics_table.md`（两节摘要）；raw：`results/r1/raw/lab-quartz-01/`、`results/r1/raw/lab-quartz-02/`（调度器取回，含 `pairs_{adain,samam,stytr2}.json` 逐对 800 行与 `comparison_grid.jpg`）。
- 生成：`common/make_lab_quartz.py` / `make_lab_quartz02.py`（kernel）、`common/post_quartz02.py`（baselines_512.*；成对差从 pairs_*.json 算）。本文手写。
