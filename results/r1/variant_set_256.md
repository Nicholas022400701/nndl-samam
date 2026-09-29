# 四网 × content-256 变体（lab-quartz-06，StyleID 公开 20 × 40 图源，同 session）

来源：`results/r1/raw/lab-quartz-06/artifacts/summary.json`（2026-09-29T02:08:36Z → 2026-09-29T02:23:02Z，代码 866.2 s）。图源 https://github.com/jiwoogit/StyleID @ d4ea655dc1f7，张数 {'content': 20, 'style': 40}，全 512²：是，status ok。变体 = quartz-05 协议 B（内容 Resize 256 + CenterCrop 256、风格短边 256 无裁剪、输出 256²、指标 256）；四网同 session 重跑（x8 / x4 不复用 quartz-05 数字）；FID 两种参考（原图文件 / 网络输入 256²）。完成的网络：['adain', 'samam_x4', 'samam_x8', 'stytr2']。

## 1. 预注册判据读数（写死在 kernel 的 CRITERIA）

- **(i) 256² 下 x8 对 StyTR² / AdaIN 的成对 LPIPS 优势是否保持 → `kept_both`**：the content-fidelity advantage of the patch-8 weights over both baselines does not depend on the evaluation resolution
  - 按基线：{'stytr2': True, 'adain': True}；512² 参照（quartz-04）：{'stytr2': {'lpips_alex': {'mean': -0.0599, 'win_rate': 0.918}}, 'adain': {'lpips_alex': {'mean': -0.123, 'win_rate': 0.969}}}
- **(ii) 256² 下四网 FID / ArtFID 排序、x8 是否最低 → `x8_middle`**：the order changes at 256 but the patch-8 weights are not the lowest
  - x8 名次（1 = 最低）：FID(原图) 3 / ArtFID(原图) 2 / FID(输入256) 3；相对 512² 排序是否变化：{'fid': True, 'art_fid': True}
  - 256² fid 低→高：['adain', 'stytr2', 'samam_x8', 'samam_x4']
  - 256² art_fid 低→高：['stytr2', 'samam_x8', 'adain', 'samam_x4']
  - 256² fid_inputs 低→高：['stytr2', 'adain', 'samam_x8', 'samam_x4']
  - 256² art_fid_inputs 低→高：['stytr2', 'samam_x8', 'adain', 'samam_x4']
  - 512² fid 低→高（quartz-04 常量）：['adain', 'stytr2', 'samam_x4', 'samam_x8']
  - 512² art_fid 低→高（quartz-04 常量）：['stytr2', 'adain', 'samam_x4', 'samam_x8']
- **(iii) StyTR²@256 是否落入论文 StyTR² 行容差 → `not_close`**：the 256 variant does not bring the transformer baseline near its published row; that statement is now measured, not extrapolated
  - 两种读数：{'fid_files': False, 'fid_inputs': False}

- SaMam x8@256 [fid_files] − 论文行：LPIPS +0.0010 / FID +1.250 / ArtFID +1.756 / CFSD -0.1808；容差内 {'lpips_alex': True, 'fid': True, 'art_fid': True} → close=True
- SaMam x8@256 [fid_inputs] − 论文行：LPIPS +0.0010 / FID +2.032 / ArtFID +2.842 / CFSD -0.1808；容差内 {'lpips_alex': True, 'fid': False, 'art_fid': True} → close=False
- StyTR²@256 [fid_files] − 论文行：LPIPS -0.0310 / FID -7.172 / ArtFID -11.342 / CFSD -0.3264；容差内 {'lpips_alex': False, 'fid': False, 'art_fid': False} → close=False
- StyTR²@256 [fid_inputs] − 论文行：LPIPS -0.0310 / FID -6.614 / ArtFID -10.523 / CFSD -0.3264；容差内 {'lpips_alex': False, 'fid': False, 'art_fid': False} → close=False
- SaMam x4@256 [fid_files] − 论文行：LPIPS +0.0602 / FID +2.633 / ArtFID +4.954 / CFSD -0.1688；容差内 {'lpips_alex': False, 'fid': False, 'art_fid': False} → close=False
- SaMam x4@256 [fid_inputs] − 论文行：LPIPS +0.0602 / FID +2.673 / ArtFID +5.012 / CFSD -0.1688；容差内 {'lpips_alex': False, 'fid': False, 'art_fid': False} → close=False

## 2. 四网表（256² 变体，800 对）

| 网络 | LPIPS | FID(原图) | ArtFID(原图) | FID(输入256) | ArtFID(输入256) | CFSD | SSIM | 内容 | 风格 | 前向 s | 峰值 MB | 参数 M | 输出 | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SaMam x8 | 0.3894 | 19.20 | 28.06 | 19.98 | 29.15 | 0.0895 | 0.603 | 1.153 | 1.737 | 0.047 | 127 | 19.772 | [256, 256] | 800 |
| StyTR² | 0.4682 | 18.03 | 27.94 | 18.59 | 28.76 | 0.0962 | 0.515 | 1.664 | 1.417 | 0.027 | 243 | 35.394 | [256, 256] | 800 |
| AdaIN | 0.5326 | 17.93 | 29.01 | 18.76 | 30.29 | 0.1087 | 0.299 | 2.042 | 1.606 | 0.015 | 91 | 7.011 | [256, 256] | 800 |
| SaMam x4 | 0.4486 | 20.58 | 31.26 | 20.62 | 31.32 | 0.1015 | 0.543 | 1.340 | 1.146 | 0.126 | 265 | 20.141 | [256, 256] | 800 |
| SaMam x8 @512（quartz-04 常量） | 0.4845 | 21.33 | 33.15 | – | – | 0.2880 | – | – | – | – | – | – | [512, 512] | 800 |
| StyTR² @512（quartz-04 常量） | 0.5445 | 19.15 | 31.12 | – | – | 0.3011 | – | – | – | – | – | – | [512, 512] | 800 |
| AdaIN @512（quartz-04 常量） | 0.6076 | 18.51 | 31.37 | – | – | 0.3155 | – | – | – | – | – | – | [512, 512] | 800 |
| SaMam x4 @512（quartz-04 常量） | 0.5500 | 19.82 | 32.27 | – | – | 0.3251 | – | – | – | – | – | – | [512, 512] | 800 |
| 论文 Table 1 samam 行 | 0.3884 | 17.946 | 26.305 | – | – | 0.2703 | – | – | – | – | – | – | 未写 | 800 |
| 论文 Table 1 stytr2 行 | 0.4992 | 25.204 | 39.285 | – | – | 0.4226 | – | – | – | – | – | – | 未写 | 800 |

ArtFID(输入256) = (1 + LPIPS)(1 + FID(输入256))。论文行来自 `paper/paper_facts.md` §7；512² 行来自 `results/r1/styleid_set_512.json`（quartz-04）。

## 3. 成对差（x8 − 其它网络，同 800 对；均值 ± SE，胜率 = x8 更好的对的比例，风格 = 按风格均值 x8 更好的风格数）

| 比较 | 量 | kernel 内 | 从 pairs_*.json 复算 |
|---|---|---|---|
| samam_x8_minus_stytr2 | LPIPS | -0.0788 ± 0.0014，胜率 98.4%，40/40 风格，显著 | -0.0788 ± 0.0014，胜率 98.4%，40/40 风格，显著 |
| samam_x8_minus_stytr2 | CFSD | -0.0067 ± 0.0006，胜率 78.9%，34/40 风格，显著 | -0.0067 ± 0.0006，胜率 78.9%，34/40 风格，显著 |
| samam_x8_minus_stytr2 | SSIM | +0.0874 ± 0.0014，胜率 98.4%，40/40 风格，显著 | +0.0874 ± 0.0014，胜率 98.4%，40/40 风格，显著 |
| samam_x8_minus_stytr2 | 内容损失 | -0.5107 ± 0.0058，胜率 100.0%，40/40 风格，显著 | -0.5107 ± 0.0058，胜率 100.0%，40/40 风格，显著 |
| samam_x8_minus_stytr2 | 风格损失 | +0.3205 ± 0.0088，胜率 8.0%，1/40 风格，不显著 / 反向 | +0.3205 ± 0.0088，胜率 8.0%，1/40 风格，不显著 / 反向 |
| samam_x8_minus_adain | LPIPS | -0.1431 ± 0.0022，胜率 99.6%，40/40 风格，显著 | -0.1431 ± 0.0022，胜率 99.6%，40/40 风格，显著 |
| samam_x8_minus_adain | CFSD | -0.0192 ± 0.0007，胜率 90.2%，37/40 风格，显著 | -0.0192 ± 0.0007，胜率 90.2%，37/40 风格，显著 |
| samam_x8_minus_adain | SSIM | +0.3043 ± 0.0033，胜率 100.0%，40/40 风格，显著 | +0.3043 ± 0.0033，胜率 100.0%，40/40 风格，显著 |
| samam_x8_minus_adain | 内容损失 | -0.8888 ± 0.0113，胜率 100.0%，40/40 风格，显著 | -0.8888 ± 0.0113，胜率 100.0%，40/40 风格，显著 |
| samam_x8_minus_adain | 风格损失 | +0.1311 ± 0.0585，胜率 13.4%，5/40 风格，不显著 / 反向 | +0.1311 ± 0.0585，胜率 13.4%，5/40 风格，不显著 / 反向 |
| samam_x8_minus_samam_x4 | LPIPS | -0.0592 ± 0.0012，胜率 97.4%，40/40 风格，显著 | -0.0592 ± 0.0012，胜率 97.4%，40/40 风格，显著 |
| samam_x8_minus_samam_x4 | CFSD | -0.0120 ± 0.0007，胜率 89.1%，39/40 风格，显著 | -0.0120 ± 0.0007，胜率 89.1%，39/40 风格，显著 |
| samam_x8_minus_samam_x4 | SSIM | +0.0597 ± 0.0012，胜率 97.1%，40/40 风格，显著 | +0.0597 ± 0.0012，胜率 97.1%，40/40 风格，显著 |
| samam_x8_minus_samam_x4 | 内容损失 | -0.1872 ± 0.0048，胜率 91.8%，40/40 风格，显著 | -0.1872 ± 0.0048，胜率 91.8%，40/40 风格，显著 |
| samam_x8_minus_samam_x4 | 风格损失 | +0.5914 ± 0.0114，胜率 0.0%，0/40 风格，不显著 / 反向 | +0.5914 ± 0.0114，胜率 0.0%，0/40 风格，不显著 / 反向 |

- 512² 参照（quartz-04）：x8 − StyTR² LPIPS −0.0599（91.8%）；x8 − AdaIN LPIPS −0.1230（96.9%）。

## 4. 分辩率效应与锚

- 256 − 512（本 kernel − quartz-04 常量，同图源同权重）：SaMam x8 ΔLPIPS -0.0951 / ΔFID -2.13 / ΔArtFID -5.09 / ΔCFSD -0.1985；StyTR² ΔLPIPS -0.0763 / ΔFID -1.12 / ΔArtFID -3.18 / ΔCFSD -0.2049；AdaIN ΔLPIPS -0.0750 / ΔFID -0.58 / ΔArtFID -2.36 / ΔCFSD -0.2068；SaMam x4 ΔLPIPS -0.1014 / ΔFID +0.76 / ΔArtFID -1.01 / ΔCFSD -0.2236
- 锚：x8 / x4 本次 − quartz-05 协议 B（同变体、不同 session）：SaMam x8 ΔLPIPS +0.0000 / ΔFID -0.0037 / ΔArtFID +0.0010 / ΔCFSD -0.0000；SaMam x4 ΔLPIPS +0.0000 / ΔFID -0.0014 / ΔArtFID -0.0012 / ΔCFSD +0.0000（只报不判；应很小）

## 5. 限定语与 notes

- 图源同 quartz-04 / 05；论文是否用的正是这 800 张未写；论文 FID 参考池未写，此处两种参考都报；256² 是事后找到的协议变体，需作者确认。
- 三网的 256² 数字只在本 kernel 内可比；StyTR² 的位置编码按内容网格插值（C 的包装器）、AdaIN pad 到倍数——与 quartz-04 同一包装器。
- CUDA 守卫（建模后 device_count）：{'samam_x8': 2, 'stytr2': 2, 'adain': 2, 'samam_x4': 2}；device_count 2 = Kaggle T4 × 2 会话，模型只放 cuda:0，单次运行。

## 6. 文件

- 本文与 `variant_set_256.json` 由 `common/post_quartz06.py` 生成；raw `results/r1/raw/lab-quartz-06/artifacts/`（summary.json、table.md、report.md、pairs_NETWORK.json、comparison_grid.jpg）。
- 生成 kernel：`common/make_lab_quartz06.py` → `common/kernels/lab-quartz-06/main.ipynb`（job 模块 variant_eval.py）。
