# 四网 × StyleID 公开 20 × 40 评测图（lab-quartz-04，512²）

来源：`results/r1/raw/lab-quartz-04/artifacts/summary.json`（2026-09-28T21:25:52Z → 2026-09-28T22:05:10Z，代码 2358 s）。图源：https://github.com/jiwoogit/StyleID @ d4ea655dc1f7（pin d4ea655），张数 {'content': 20, 'style': 40}（期望 {'content': 20, 'style': 40}），全部 512²：是，status：**ok**。四网同一预处理（短边 Resize + CenterCrop 512²），800 对，参考池 = 那 40 张风格图，B 的 metrics_suite 同口径。

## 0. 预注册判据读数

- 容差（跑前写死）：|ΔLPIPS| ≤ 0.02，|ΔFID| ≤ 2.0，|ΔArtFID| ≤ 3.0；三项同时满足才算“靠近”；CFSD 只报不判。
- (i) samam_x8 靠近论文行 0.3884 / 17.946 / 26.305：**否**
- (ii) stytr2 靠近论文行 0.4992 / 25.204 / 39.285：**否**
- (iii)（我们 − 论文）符号逐指标一致：{'lpips_alex': True, 'fid': False, 'art_fid': False}
- 读法（跑前写死的三种之一）：**neither_close** — another protocol detail remains
- samam_x4 对同一论文行：否
- SaMam x8 − 论文行：lpips_alex +0.0961，fid +3.386，art_fid +6.848，cfsd +0.0177；容差内 {'lpips_alex': False, 'fid': False, 'art_fid': False}
- StyTR² − 论文行：lpips_alex +0.0453，fid -6.053，art_fid -8.161，cfsd -0.1215；容差内 {'lpips_alex': False, 'fid': False, 'art_fid': False}
- SaMam x4 − 论文行：lpips_alex +0.1616，fid +1.876，art_fid +5.969，cfsd +0.0548；容差内 {'lpips_alex': False, 'fid': True, 'art_fid': False}
- StyTR² − StyleID 自表同名行（同图源、StyleID 管道）：lpips_alex -0.0000，fid +0.261，art_fid +0.404，cfsd -0.0000；容差内 {'lpips_alex': True, 'fid': True, 'art_fid': True}

## 0b. 事后归结（A 手写，判据读数在上，不改动）

1. **最重的事实是附加锚**：同图源上我们的 StyTR² 与 StyleID 自表的 StyTR² 行 LPIPS / CFSD 四位全同（0.5445 / 0.3011）、FID +0.26、ArtFID +0.40。即 B 的 metrics_suite（LPIPS AlexNet、CFSD 按 StyleID 描述实现）与 StyleID 的评测协议一致，FID 的 +0.26 是 Inception 特征实现差的量级。此前把“CFSD 三网比论文低 50–63%”归为“自写口径差”是**错判**：quartz-04 − quartz-02 四网 ΔCFSD 都是 +0.13–0.15（§2），CFSD 的差是图源效应，不是口径。
2. **SaMam 论文自己的 StyTR² 行（0.4992 / 25.204 / 39.285 / 0.4226）谁也复现不出**：与 StyleID 自表（0.5445 / 18.890 / 30.720 / 0.3011）和我们（0.5445 / 19.15 / 31.12 / 0.3011）都相距 |ΔFID| ≈ 6、|ΔCFSD| ≈ 0.12。论文的 800 对 / 参考池 ≠ StyleID 公开集（paper_facts §11 已核：论文自述基线是同集重测）。
3. **图源效应是共同平移**（§2）：换到 StyleID 图源后四网 FID −1.2 … −2.7、ArtFID −1.9 … −3.5、CFSD +0.13 … +0.15、LPIPS −0.007 … +0.017，SaMam x8 与 StyTR² 的差型（LPIPS 优 0.06、FID 差 2.2、ArtFID 差 2.0）与 quartz-02 / 03 相同；x8 在公开图源上离论文行仍差 LPIPS +0.096 / FID +3.4 / ArtFID +6.8。
4. 归结到候选：(3) 图源分两层——在能拿到的公开图源上它**不**解释 SaMam 侧的差幅；论文私有集无法测，不能排除。(1) “发布 x8 ≠ 报告模型”保留、不升级为结论（两个公开 ckpt 都不靠近论文行，x4 只有 FID 落在容差内）。(4) 已排除。“我们的评测有问题”划掉（附加锚）。
5. **CFSD 单独看**：x8 的 CFSD 0.2880 离论文 0.2703 只差 +0.018 而 LPIPS 差 +0.096——未解释，与 (1)(3) 两种假设相容：CFSD 只看 patch 自相似结构、对纹理 / 色彩偏移不敏感、动态范围窄（四网 0.288–0.325）而 LPIPS 宽（0.48–0.61）；且论文的 StyTR² CFSD 0.4226 比 StyleID / 我们的 0.3011 高 0.12，与一次图源平移的量级（+0.13–0.15）相当，x8 CFSD 靠近论文可能是图源平移与模型差反向抵消的巧合，**不能当作结构复现的证据**；论文 CFSD 列不宜用我们的管线解读。
6. 若按“共同平移”粗分解（用论文 StyTR² 行 − 公开集 StyTR²：LPIPS −0.045 / FID +6.05 / ArtFID +8.2 当作论文图源相对公开集的平移），SaMam 模型侧残差（我们的 x8 + 平移 − 论文 x8）≈ LPIPS +0.05 / FID +9.4 / ArtFID +15.0；同法算 CFSD 残差 +0.14，是四网量程（0.288–0.325）的 4 倍、与 LPIPS 残差（+10%）不成比例——共同平移假设在 CFSD 列上不自洽（也就是第 5 条的“抵消”），故这一分解只给量级，不作结论。

## 1. 四网同协议表（StyleID 图源）

| 网络 | LPIPS | FID | ArtFID | CFSD | SSIM | 内容损失 | 风格损失 | 前向 s | 峰值 MB | 参数 M | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SaMam x8 | 0.4845 | 21.33 | 33.15 | 0.2880 | 0.543 | 1.187 | 1.219 | 0.131 | 259 | 19.772 | 800 |
| StyTR² | 0.5445 | 19.15 | 31.12 | 0.3011 | 0.478 | 1.587 | 0.938 | 0.304 | 1290 | 35.394 | 800 |
| AdaIN | 0.6076 | 18.51 | 31.37 | 0.3155 | 0.295 | 1.932 | 1.198 | 0.051 | 208 | 7.011 | 800 |
| SaMam x4 | 0.5500 | 19.82 | 32.27 | 0.3251 | 0.459 | 1.334 | 1.293 | 0.406 | 751 | 20.141 | 800 |
| 论文 Table 1 samam | 0.3884 | 17.946 | 26.305 | 0.2703 | – | – | – | – | – | – | 800 |
| 论文 Table 1 stytr2 | 0.4992 | 25.204 | 39.285 | 0.4226 | – | – | – | – | – | – | 800 |
| StyleID Table 1 stytr2（同图源） | 0.5445 | 18.890 | 30.720 | 0.3011 | – | – | – | – | – | – | 800 |

论文行来自 `paper/paper_facts.md` §7；StyleID 行来自 §11.2。前向 s 是本 session 每张的前向时间（T4）。

## 2. 图源效应：同权重同管道，StyleID 图源（quartz-04）− 我们的 R1 图源（quartz-02，短边裁切协议）

| 网络 | ΔLPIPS | ΔFID | ΔArtFID | ΔCFSD | ΔSSIM | Δ内容 | Δ风格 |
|---|---|---|---|---|---|---|---|
| SaMam x8 | +0.0164 | -2.66 | -3.54 | +0.1499 | -0.031 | +0.042 | +0.069 |
| StyTR² | +0.0101 | -1.97 | -2.83 | +0.1453 | -0.030 | -0.003 | -0.010 |
| AdaIN | -0.0073 | -1.23 | -2.13 | +0.1336 | -0.027 | -0.126 | +0.065 |
| SaMam x4（对 R1 x4@512，拉伸协议，非同管道） | +0.0173 | -1.46 | -1.88 | +0.1425 | – | – | – |

读法：若各网 Δ 同号同量级 → 图源对各网是共同平移；SaMam 一侧若多出一块 → 权重 / 协议。x4 行的基线是 R1（拉伸 Resize），只供参考。

## 3. 图源记录

- 仓库 https://github.com/jiwoogit/StyleID，HEAD d4ea655dc1f7b19e0eac9553ad087132d18bb96f，pin d4ea655；content 20 张，style 40 张；文件名 / md5 / 宽高见 `styleid_set_512.json` 的 image_files。
- 原图尺寸集合：[(512, 512)]；全部 512²，短边缩放 + 中心裁与 StyleID 的中心裁等价。

## 4. 限定语与 notes

- 图源与论文/StyleID 协议相同（20 内容 + 40 风格 = 800 对，中心裁 512²），但论文是否用的正是这 800 张未写（paper_facts §11.4）；我们的管道（B 的 metrics_suite：LPIPS AlexNet、FID art_inception 40 张参考、CFSD 按 StyleID 描述实现）不是 StyleID 的 eval_artfid.py 代码本身，但在同图源上对 StyTR² 逐位复现了 StyleID 自表的 LPIPS 0.5445 与 CFSD 0.3011（四位全同），FID 只差 +0.26（Inception 特征实现差量级）——即我们的 LPIPS / CFSD 口径与 StyleID 一致，可与 StyleID 表直比；与 SaMam 论文表能否直比取决于论文的图源，仍未知。
- 权重：SaMam x8 / x4 官方 ckpt；StyTR² 官方 iter_160000；AdaIN 官方 release decoder。单卡 T4 单次运行。
- CUDA 守卫：{'samam_x8': 2, 'stytr2': 2, 'adain': 2, 'samam_x4': 2}（每网建模后 device_count；导入是否改动环境变量见 summary.networks.KEY.cuda_guard）。

## 5. 文件

- 本文与 `styleid_set_512.json` 由 `common/post_quartz04.py` 生成；raw：`results/r1/raw/lab-quartz-04/artifacts/`（summary.json、table.md、report.md、pairs_KEY.json、comparison_grid.jpg）。
- 生成 kernel：`common/make_lab_quartz04.py` → `common/kernels/lab-quartz-04/main.ipynb`。
