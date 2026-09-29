# SaMam x8 / x4 × 上游默认输入协议（lab-quartz-05，StyleID 公开 20 × 40 图源）

来源：`results/r1/raw/lab-quartz-05/artifacts/summary.json`（2026-09-28T23:07:38Z → 2026-09-28T23:37:08Z，代码 1770.0 s）。图源 https://github.com/jiwoogit/StyleID @ d4ea655dc1f7，张数 {'content': 20, 'style': 40}，全 512²：是，status ok。上游 checkout b0911ac655c2（pin b0911ac），默认协议证据 kernel 内读回核对：**全部通过**。只跑 x8 / x4；前向 = 上游双输入 forward；B 的 metrics_suite 同口径。

## 0. “上游默认”证据（kernel 从 pinned checkout 读回的原文，逐项核对）

| 项 | 文件:行 | 核对 | 结论 |
|---|---|---|---|
| style size | `TEST/test_image.py:48–49` | ✓ | --style-size, int, default 256: style images are resized so that the smaller edge has this size |
| style transform | `TEST/test_utils.py:32–36` | ✓ | Compose([Resize(size=size), ToTensor()]): aspect ratio kept, no crop (CenterCrop is imported on line 7 but not used by the test path) |
| content transform | `TEST/test_utils.py:39–43` | ✓ | content images are only converted to tensors: no resize, original size |
| output format | `TEST/test_image.py:47–47` | ✓ | --save-as default png |
| output saving | `TEST/test_utils.py:19–23` | ✓ | torchvision save_image of the model output; the output keeps the content size and is not resized back |
| output naming | `TEST/test_image.py:105–105` | ✓ | one PNG per (content i, style j) pair |
| scan implementation | `TEST/test_image.py:62–62` | ✓ | CUDA selective scan by default; this run matches it when the kernels install |
| patch size | `TEST/test_image.py:56–56` | ✓ | patch size 8 is the script default (the released patch-8 checkpoint); the patch-4 checkpoint is a variant on this item |
| checkpoint | `TEST/test_image.py:46–46` | ✓ | the default is a private local path and cannot be obtained; the released checkpoints are used instead (variant on this item) |

## 1. 预注册判据读数

- 问题：does any tested input protocol bring the released patch-8 weights within tolerance of the published row (LPIPS 0.3884, FID 17.946, ArtFID 26.305)?
- 容差：{'lpips_alex': 0.02, 'fid': 2.0, 'art_fid': 3.0}；每协议两种 FID 参考读数（原图文件 / 网络输入 256²），任一落入即算“靠近”。
- x8 各协议是否靠近：{'samam_x8__upstream_default': False, 'samam_x8__content_256': True}
- x4 各协议是否靠近：{'samam_x4__upstream_default': False, 'samam_x4__content_256': False}
- **读法：protocol_detail_holds** — candidate (3b) holds: a protocol variant reproduces the published row with the released weights（测过的 x8 协议：['samam_x8__content_256', 'samam_x8__upstream_default']）

- samam_x8__upstream_default [fid_files] − 论文行：LPIPS +0.0766 / FID +3.192 / ArtFID +6.127 / CFSD +0.0223；容差内 {'lpips_alex': False, 'fid': False, 'art_fid': False} → close=False
- samam_x8__upstream_default [fid_inputs] − 论文行：LPIPS +0.0766 / FID +3.783 / ArtFID +6.993 / CFSD +0.0223；容差内 {'lpips_alex': False, 'fid': False, 'art_fid': False} → close=False
- samam_x8__content_256 [fid_files] − 论文行：LPIPS +0.0010 / FID +1.250 / ArtFID +1.756 / CFSD -0.1808；容差内 {'lpips_alex': True, 'fid': True, 'art_fid': True} → close=True
- samam_x8__content_256 [fid_inputs] − 论文行：LPIPS +0.0010 / FID +2.032 / ArtFID +2.842 / CFSD -0.1808；容差内 {'lpips_alex': True, 'fid': False, 'art_fid': True} → close=False
- samam_x4__upstream_default [fid_files] − 论文行：LPIPS +0.1295 / FID +1.278 / ArtFID +4.394 / CFSD +0.0609；容差内 {'lpips_alex': False, 'fid': True, 'art_fid': False} → close=False
- samam_x4__upstream_default [fid_inputs] − 论文行：LPIPS +0.1295 / FID +1.632 / ArtFID +4.931 / CFSD +0.0609；容差内 {'lpips_alex': False, 'fid': True, 'art_fid': False} → close=False
- samam_x4__content_256 [fid_files] − 论文行：LPIPS +0.0602 / FID +2.633 / ArtFID +4.954 / CFSD -0.1688；容差内 {'lpips_alex': False, 'fid': False, 'art_fid': False} → close=False
- samam_x4__content_256 [fid_inputs] − 论文行：LPIPS +0.0602 / FID +2.673 / ArtFID +5.012 / CFSD -0.1688；容差内 {'lpips_alex': False, 'fid': False, 'art_fid': False} → close=False
- samam_x8 [quartz-04 风格 512 协议，常量] − 论文行：LPIPS +0.0961 / FID +3.384 / ArtFID +6.845 → close=False
- samam_x4 [quartz-04 风格 512 协议，常量] − 论文行：LPIPS +0.1616 / FID +1.874 / ArtFID +5.965 → close=False

## 1b. 事后归结（A 手写，09-29 00:0xZ；判据读数在上，不改动）

1. **预注册读法 = protocol_detail_holds，但要说准落入的是谁**：落入容差的是 **x8 · 协议 B（内容也 Resize 256，输出 256²）** 的 fid_files 读数 0.3894 / 19.20 / 28.06 vs 论文 0.3884 / 17.946 / 26.305（Δ +0.0010 / +1.25 / +1.76）；**不是上游默认协议**（协议 A：0.4650 / 21.14 / 32.43，Δ +0.0766 / +3.19 / +6.13，不靠近）。同一变体的另一读数（FID 参考 = 网络输入 256²）FID Δ +2.03 出界 0.03、ArtFID +2.84 在容差内。x4 两协议都不靠近（协议 B 0.4486 / 20.58 / 31.26）。
2. **是分辩率效应，不是风格图尺寸效应**：x8 上游默认 − quartz-04 风格 512：ΔLPIPS −0.0195 / ΔFID −0.19 / ΔArtFID −0.72（风格图 512 → 256 几乎不动）；内容 256 − 上游默认：ΔLPIPS −0.0756 ± 0.0020（800 对逐对；93.5% 的对、40/40 风格更低）/ ΔFID −1.94 / ΔArtFID −4.37 / ΔCFSD −0.203 ± 0.007（99.9% 的对）/ ΔSSIM +0.053。与 R1 在自建集上 x8 0.470@512 → 0.435@256 同向。
3. **CFSD 不符且方向相反——没有一个协议同时对上四列**：协议 B 的 CFSD 0.0895 vs 论文 0.2703（Δ −0.181，不在判据内），而 512² 协议下 0.2926（quartz-04 0.2880）与论文只差 +0.02。B 的 CFSD（relu3_1 自相似 softmax 的 KL，batchmean）按构造随特征位置数变化，同一网络 512² → 256² 从 0.29 掉到 0.09；quartz-04 已证它在 512² 上与 StyleID 自表逐位一致。即 LPIPS / FID / ArtFID 三列对上 256² 输出，CFSD 列对上 512²。
4. **论文写了什么**（paper_facts §5 测试协议第 58 / 60 行（定量表条 / 效率条））：Table 1 的内容 / 风格图来源与分辩率论文未给；效率列注明 512 × 512 输出。因此“论文质量指标在 256² 输出上评测”是**事后找到的协议变体，需作者确认**，不是论文陈述。旁证：论文 Table III 十二行消融（A1–F2）的 ArtFID 26.29–29.72 / FID 17.86–19.84 / LPIPS 0.388–0.471 与我们 x8@256 的 28.06 / 19.20 / 0.3894 同量程，而 x8@512 的 ArtFID 32.4–33.2 落在整个消融量程之外。
5. **对候选的影响**：(3b) 按预注册**成立**，限定为“输出 256² 的评测协议、FID 参考 = 原图文件”这一变体与 LPIPS / FID / ArtFID 三列；(1)“发布 x8 ≠ 报告模型”**不再是唯一剩余的模型侧解释，也不再是解释三列差幅所必需**——存在一个协议让发布 x8 落入论文行容差；训练配置差异（style_weight 7 vs 论文 λs 10、200k vs 1M）仍是事实，但不能再据此写“发布权重复现不出论文行”；状态改“未判定、非必需”。(3a) 私有图源仍不能排除，且 Δ +0.0010 有巧合成分：LPIPS@256 的 SE 0.0042，同协议换图集的差在 ±0.02（quartz-04 vs quartz-02 x8 +0.016）。
6. **基线行（lab-quartz-06 实测，09-29 02:2xZ，`results/r1/variant_set_256.md`，本文 §6）**：同一 content-256 变体下 StyTR² = 0.4682 / 18.03 / 27.94、AdaIN = 0.5326 / 17.93 / 29.01（LPIPS / FID(原图) / ArtFID(原图)）；StyTR² 比其论文行 0.4992 / 25.204 / 39.285 低 0.031 / 7.17 / 11.34（三项出容差，FID 两种参考都不靠近）→ 同一 256² 变体不能同时解释论文的 x8 行与 StyTR² 行，所以它不是论文整表的协议；论文 x8 行与该变体的形似仍是事后发现，需作者确认；基线行的差仍归图集 / 参考池；CFSD 列在任何协议下都不能用我们的管线解读。

## 2. 配置表（StyleID 图源，800 对）

| 配置 | LPIPS | FID(原图) | ArtFID(原图) | FID(输入256) | ArtFID(输入256) | CFSD | SSIM | 内容 | 风格 | 前向 s | 峰值 MB | 参数 M | 输出尺寸 | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SaMam x8 · 协议 A · 上游默认（内容 512² 原图、风格短边 256 无裁剪） | 0.4650 | 21.14 | 32.43 | 21.73 | 33.30 | 0.2926 | 0.550 | 1.210 | 1.950 | 0.126 | 251 | 19.772 | [512, 512] | 800 |
| SaMam x8 · 协议 B · 变体（内容也 Resize 256，输出 256²） | 0.3894 | 19.20 | 28.06 | 19.98 | 29.15 | 0.0895 | 0.603 | 1.153 | 1.737 | 0.047 | 127 | 19.772 | [256, 256] | 800 |
| SaMam x4 · 协议 A · 上游默认（内容 512² 原图、风格短边 256 无裁剪） | 0.5179 | 19.22 | 30.70 | 19.58 | 31.24 | 0.3312 | 0.507 | 1.364 | 1.611 | 0.358 | 721 | 20.141 | [512, 512] | 800 |
| SaMam x4 · 协议 B · 变体（内容也 Resize 256，输出 256²） | 0.4486 | 20.58 | 31.26 | 20.62 | 31.32 | 0.1015 | 0.543 | 1.340 | 1.146 | 0.118 | 250 | 20.141 | [256, 256] | 800 |
| SaMam x8 · quartz-04 风格 512 协议 | 0.4845 | 21.33 | 33.15 | – | – | 0.2880 | 0.543 | 1.187 | 1.219 | – | – | – | [512, 512] | 800 |
| SaMam x4 · quartz-04 风格 512 协议 | 0.5500 | 19.82 | 32.27 | – | – | 0.3251 | 0.459 | 1.334 | 1.293 | – | – | – | [512, 512] | 800 |
| 论文 Table 1 SaMam | 0.3884 | 17.946 | 26.305 | – | – | 0.2703 | – | – | – | – | – | – | – | 800 |

论文行来自 `paper/paper_facts.md` §7；quartz-04 行来自 `results/r1/styleid_set_512.json`。指标分辩率：协议 A 512、协议 B 256（内容 / 风格参考按该分辩率载入）。

## 3. 协议效应

- 上游默认 − quartz-04 风格 512（同权重同图源，只换风格图尺寸 512 → 256）：SaMam x8 ΔLPIPS -0.0195 / ΔFID -0.19 / ΔArtFID -0.72 / ΔCFSD +0.0046；SaMam x4 ΔLPIPS -0.0321 / ΔFID -0.60 / ΔArtFID -1.57 / ΔCFSD +0.0061
- 内容 256 − 上游默认（再把内容 / 输出 / 指标分辩率降到 256）：SaMam x8 ΔLPIPS -0.0756 / ΔFID -1.94 / ΔArtFID -4.37 / ΔCFSD -0.2031；SaMam x4 ΔLPIPS -0.0693 / ΔFID +1.35 / ΔArtFID +0.56 / ΔCFSD -0.2297

## 4. 限定语与 notes

- 图源同 quartz-04（jiwoogit/StyleID data/cnt + data/sty，全 512²）；论文是否用的正是这 800 张未写；论文的 FID 参考池未写，此处两种参考都报。
- “上游默认”指 TEST/test_image.py 的 argparse 默认与 TEST/test_utils.py 的变换（§0 逐项）；ckpt 用 Drive 发布权重（默认路径是作者私有路径，不可得）；x4 是 --patch-size 默认 8 的变体。
- 指标：B 的 metrics_suite（quartz-04 已证 LPIPS / CFSD 与 StyleID 自表逐位一致、FID +0.26）；协议 B 的 FID 由 256² 输出 Resize(512) 进 Inception。
- CUDA 守卫（建模后 device_count）：{'samam_x8__upstream_default': 2, 'samam_x8__content_256': 2, 'samam_x4__upstream_default': 2, 'samam_x4__content_256': 2}。单卡 T4 单次运行。

## 5. 文件

- 本文与 `protocol_set_512.json` 由 `common/post_quartz05.py` 生成；raw `results/r1/raw/lab-quartz-05/artifacts/`（summary.json、table.md、report.md、pairs_KEY__PROTOCOL.json、comparison_grid.jpg）。
- 生成 kernel：`common/make_lab_quartz05.py` → `common/kernels/lab-quartz-05/main.ipynb`（job 模块 protocol_eval.py）。

<!-- lab-quartz-06 appendix (written by common/post_quartz06.py; re-run it after post_quartz05.py) -->

## 6. 追加：四网同 session 的 content-256 变体（lab-quartz-06，`variant_set_256.md`）

§1b 第 6 条“StyTR² / AdaIN 未在 256² 跑”已由 lab-quartz-06 实测关闭；数字与三问读数全文见 `variant_set_256.md`，这里只放结论所需的几行：

- 三问读数：(i) `kept_both`、(ii) `x8_middle`、(iii) `not_close`。
- 256² 变体四网：SaMam x8 0.3894 / 19.20 / 28.06；StyTR² 0.4682 / 18.03 / 27.94；AdaIN 0.5326 / 17.93 / 29.01；SaMam x4 0.4486 / 20.58 / 31.26（LPIPS / FID(原图) / ArtFID(原图)）。
- StyTR²@256 − 论文 StyTR² 行：ΔLPIPS -0.0310 / ΔFID -7.17 / ΔArtFID -11.34（原图参考；输入参考 ΔFID -6.61 / ΔArtFID -10.52），三项全出容差，两种参考都不靠近；x8@256 − 论文 SaMam 行 ΔLPIPS +0.0010 / ΔFID +1.25 / ΔArtFID +1.76（原图参考，落入）。
- 推论：同一 256² 变体不能同时解释论文的 x8 行与 StyTR² 行，所以它不是论文整表的协议；论文 x8 行与该变体的形似仍是事后发现，需作者确认。(3b) 的限定词：256² 输出变体 + LPIPS / FID / ArtFID 三列 + 不延伸到基线行。
- 主结论层：256² 变体下 x8 对 StyTR² / AdaIN 的成对 LPIPS 优势保持且幅度更大（见 `variant_set_256.md` §3），主结论在两个评测分辩率（512² / 256² 变体）下都成立。

<!-- /lab-quartz-06 appendix -->
