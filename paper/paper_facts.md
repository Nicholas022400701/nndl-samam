# SaMam 论文事实表（paper_facts.md）

来源与页码约定
- 正文：CVF Open Access PDF，`paper/upstream/samam_cvpr2025.pdf`（11 页；PDF 第 k 页 = 论文集页 28467+k）。下文写 **p.k**。
- 补充材料：`paper/upstream/samam_cvpr2025_supp.pdf`（9 页），下文写 **S.k**。
- 上游代码：github.com/Chernobyllight/SaMam @ b0911ac（快照在 `paper/upstream/repo_snapshot/`，只含 6 个文件），下文写 **code:文件:行**。
- 只写 PDF/代码里能逐字对上的内容。论文没写的一律写"论文未给"。所有数字均由 pdftotext 文本复核，Table 1 十五列逐列对齐核过。
- 论文与代码不一致处集中在第 9 节，是 A/B/C 对齐协议时必须先看的部分。
- 转文本：`pdftotext -layout`（poppler）。2026-09-27 由 agent D 核实。
- StyleID 原文（§11 用）：CVF Open Access PDF `paper/upstream/styleid_cvf.pdf`（openaccess.thecvf.com/content/CVPR2024/papers/Chung_Style_Injection_in_Diffusion_A_Training-free_Approach_for_Adapting_Large-scale_CVPR_2024_paper.pdf；11 页，论文集 8795–8805，PDF 第 k 页 = 8794+k），下文写 **SID p.k**；arXiv 2312.09008v2（2024-03-20）`paper/upstream/styleid_arxiv.pdf` 的 Table 1 数字与 CVF 版逐位相同。§11 于 2026-09-28 由 agent D 补。

## 1. 出版信息（p.1, p.9–11）
- 题目：SaMam: Style-aware State Space Model for Arbitrary Image Style Transfer。作者 Hongda Liu, Longguang Wang, Ye Zhang, Ziru Yu, Yulan Guo（通讯）。单位：中山大学深圳校区；空军航空大学。（p.1）
- CVPR 2025，论文集页 28468–28478（PDF 页脚；Crossref DOI 10.1109/CVPR52734.2025.02651 同）。BRIEF 所记 "Highlight" 在 PDF 正文与补充材料里都没有出现；我没有核过上游 README 或 CVPR 官方接收列表，此说法标**待核**，报告里不要写 Highlight，除非有人核到出处。
- 正文参考文献 65 条（p.9–11）。补充材料参考文献 13 条（S.6–S.9）。

## 2. 任务与结构定义（p.1–5）
- 任务：任意图像风格迁移（arbitrary style transfer, AST）。输入内容图 Ic ∈ R^{3×4H×4W}、风格图 Is ∈ R^{3×4Hs×4Ws}；编码器输出内容特征 Ec ∈ R^{C×H×W}、风格嵌入 Es ∈ R^{C×Hs×Ws}；输出 Ics ∈ R^{3×4H×4W}。即论文记号下编码器下采样 **4×**。（p.3, §3.2）
- 三大块：Style Mamba Encoder、Content Mamba Encoder、Style-aware Mamba Decoder。（p.3, Fig.2a）
- 编码器（§3.3, p.3）：Patch Embed 下采样 → 若干 VSSM（沿用 VMamba SS2D 的 Linear→DWConv→SS2D→Linear 流程）→ 末端一个 LoE。
- 解码器（§3.4, p.4）：Ec、Es 进若干 SAVSSG，每个 SAVSSG 含若干 SAVSSM，SAVSSG 末端有 LoE；最后一个"类似 [4, 52]（StyleBank、MicroAST）"的轻量解码器出图。
- 深度默认（S.6 Table III "Ours" 行；code:TRAIN/train_SaMam.py:78-80）：编码器 VSSMs = 2，每个 SAVSSG 含 SAVSSMs = 2，SAVSSGs = 2。
- 通道默认（p.6 §4.1；S.6 Table III）：C = 256（特征通道），E = 512（扩展维），N = 16（SSM 状态维）。VSSM 中的 C/E/N 与 SAVSSM 相同（p.6）。对应代码 `--embed-dim 256 --expand 2.0 --d-state 16`（code:TRAIN/train_SaMam.py:81,85,84）。

### 2.1 组件定义
- **Zigzag Scan**（p.3 §3.3）：四方向扫描；从 4 个顶点出发，以顺时针的第一列（或行）为起始扫描线，在换行/换列时保持空间连续（蛇形），目的：避免光栅扫描换行处相邻 token 的衰减项 A 突变导致的语义不连续与不自然纹理。灵感来自 [23] ZigMa、[57] PlainMamba。对照：Vim 的 sweep scan、VMamba 的 cross scan（Fig.2b）。消融 B 用 cross scan 替换（p.7）。
- **LoE (Local Enhancement)**（p.3–4 §3.3）：放在 VSSM 末端与每个 SAVSSG 末端；= 一个卷积层（补局部特征，缓解 1D 展平造成的 "local pixel forgetting"）+ 一个通道注意力层（缓解隐状态多导致的 "channel redundancy"）。思路引自 MambaIR [19]。
- **SAVSSM (Style-aware Vision State Space Module)**（p.4–5 §3.4.1, Fig.3, Algorithm 1）：流程 SAIN(Ec,Es) → Linear (C→E) → SiLU(SConv(·,Es)) → 四条路径各一个 S7 Block（zigzag 四方向，L = H·W）→ 四路输出相加 → SAIN → Linear (E→C) + SCM(Ec,Es)（残差支路）。
- **S7 Block (Style-aware S6 Block)**（p.4 §3.4.1, Algorithm 1 第 8–18 行；S.1–S.2 §1）：B、C、Δ 由输入序列 x 线性预测（同 S6，Δ 过 softplus）；**A ∈ R^{N×E} 与 D ∈ R^{E} 由 Embedder(Es) 从风格嵌入预测**（Eq.5），而标准 S6 的 A、D 是可学习常量。离散化 Ā = exp(Δ⊗A)，B̄ = Δ⊗B。两点动机：(1) 风格选择性——隐状态更新同时受内容与风格影响；(2) 效率——A、D 展开成全局卷积核与逐通道缩放（S.1 Eq.I–VII 推导 y = C·(K⊛x)+D∗x）。消融 D 用 S6 替换（A、D 改为普通参数，S.2 Algorithm I）。
- **SConv (Style-aware Convolution)**（p.5）：受 AdaConv [3] 启发，用 Embedder(Es) 生成深度卷积核 K ∈ R^{C×1×kw×kh}，对 Ec 做 depthwise 卷积，替代 DWConv。kw、kh 数值论文未给。消融 E 用 DWConv 替换。
- **SCM (Style-aware Channel Modulation)**（p.5）：受 CResMD [20] 启发，Es → Embedder → sigmoid → 通道系数 v ∈ R^C，逐通道缩放 Ec；放在残差支路。消融 F 移除。
- **SAIN (Style-aware Instance Norm)**（p.5, Fig.4）：Es 经 embedder 预测 γ、β（论文原文写 "mean γ and variance β"），做实例归一化后的仿射。**SAIN-zero**：SAIN 与 SCM 的 embedder 初始化为输出零向量，使整个 SAVSSM 初始化为恒等映射（引 Goyal [16]、DiT [39]）。Fig.4 比较了多种 norm 策略训练曲线，SAIN-zero 最好（p.5, p.8）。消融 G 用普通 IN 替换。
- 编码器 VSSM 内部与 VMamba 一致；SAVSSM 相对 VSSM 的差别 = SAIN、SConv、S7、SCM 四处（p.4–5）。

## 3. 损失函数（p.5 §3.5, Eq.6–9）
- L = Lc + λs·Ls + λid1·Lid1 + λid2·Lid2，**论文给 λs = 10, λid1 = 1, λid2 = 50**（p.5）。⚠ 与代码不一致，见第 9 节。
- Lc = Σ_{l∈{lc}} ||φl(Ics) − φl(Ic)||²，φl 为预训练 VGG-19 第 l 层特征；层集合 {lc} 论文未列。代码：relu4_1 与 relu5_1，且两边特征先做 mean/std 归一化（`normal()`），MSE（code:LOSS/losses.py:114-115）。
- Ls = Σ_{l∈{ls}} (||μ(φl(Ics)) − μ(φl(Is))||² + ||σ(φl(Ics)) − σ(φl(Is))||²)，即 AdaIN 式 mean/std 匹配（不是 Gram）；{ls} 论文未列。代码：relu1_1、2_1、3_1、4_1、5_1 五层，MSE（code:LOSS/losses.py:118-120）。
- Lid1 = ||Icc − Ic||² + ||Iss − Is||²（像素级）；Lid2 = Σ_{l∈{lid}} (||φl(Icc) − φl(Ic)||² + ||φl(Iss) − φl(Is)||²)（特征级）。Icc/Iss 为内容图（风格图）同时作内容与风格输入的输出。引自 StyTr² [8]、AesPA [22]。代码 Lid2 用上述五层、不归一化（code:LOSS/losses.py:127-135）。
- VGG 权重：代码用 `LOSS/vgg_ckp/vgg_normalised.pth`（AdaIN 系列常用的 normalised VGG-19，含首层 1×1 卷积；code:LOSS/losses.py:10,17）。

## 4. 训练细节（p.6 §4.1 + 代码）
| 项 | 论文 | 代码默认 (b0911ac) |
|---|---|---|
| 内容数据 | MS-COCO [30]（未指明 train2017）| `--content` 默认路径 `.../train2017`（code:TRAIN/train_SaMam.py:65）|
| 风格数据 | WikiArt [41]（"select style images from"，未给数量）| `--style` 默认路径 `.../train`（painter-by-numbers train 目录名）|
| 输入分辨率 | 内容与风格图 rescale 到 256×256 | Resize(512,512) → RandomCrop(256)，内容风格同（code:TRAIN/lightning_module/datamodule.py:38-46）|
| batch | 8 对 content-style patch | `--batch-size 8` |
| 优化器 | Adam [28] | Adam |
| 初始 lr | 1e-4 | 1e-4 |
| lr 调度 | 每 0.25M 迭代减半 | LambdaLR：lr = lr0/(1+2e-5·iter)（code:lightningmodel.py:148-149）；200k 步时 = 2e-5 |
| 迭代数 | **1M** | **200_000**（train_SaMam.py:52；test_image.py:46 默认 ckpt 名 iteration_200000.ckpt）|
| 训练硬件/时长 | 论文未给 | README 未给（待核）|
| 验证 | 未给 | `--val-interval 1000`，val 内容 CenterCrop(256)，风格 Resize 256 + CenterCrop |
| patch/下采样 | 记号写 4H×4W→H×W（4×）| `--patch-size 8` 默认；官方给 x8 与 x4 两个 ckpt（BRIEF §1）|

## 5. 测试协议（p.6–7 §4.1–4.2, S.5）
- 定量表（Table 1）：**20 张内容图 × 40 张风格图 = 800 张结果/方法**，报平均值（p.7 §4.2.2(1)）。内容/风格图具体来源与分辩率论文未给（合理推断来自 COCO/WikiArt，但论文没写，标"待核"）。
- 基线结果获取：跑各方法官方代码、默认配置（p.7 §4.2）。
- 效率（Table 1 说明）：Run time 与 MACs 在 **512×512 输出分辨率、单卡 NVIDIA RTX 3090** 上测（p.6）。DiffuseIT 与 VCT 不报 MACs（推理时训练）（p.7）。
- 代码测试默认（`TEST/test_image.py`，上游 Chernobyllight/SaMam @b0911ac）：风格图 `--style-size` 默认 256（test_image.py:48–49，help 原文 "Style images are resized such that the smaller edge has this size"），变换 `TEST/test_utils.py:32–36` `style_transforms(size)` = `Compose([Resize(size), ToTensor()])` → 短边 256、保长宽比、**无中心裁**（test_utils.py:7 导入了 CenterCrop 但测试路径未用）；内容图 `TEST/test_utils.py:39–43` `content_transforms()` 只有 ToTensor → 原尺寸不缩放；输出 test_image.py:47 `--save-as` 默认 png，test_utils.py:19–23 `save()` = torchvision `save_image`，不 resize 回原尺寸，test_image.py:105 每对一文件 `{i:02}--{j:02}.png`；test_image.py:62 `--mamba-from-trion` 默认 1；:56 `--patch-size` 默认 8；:46 `--model_ckpt` 默认为作者本机私有路径 iteration_200000.ckpt（不可得）。中心裁只在训练/验证侧：`TRAIN/lightning_module/dataset.py:36`（style_transforms = Resize + CenterCrop）与 `datamodule.py:53`（val 内容 CenterCrop(256)）。对 512² 方图，短边 256 无裁剪与中心裁 256 结果相同，数字层面无影响。（2026-09-28 修正，quartz-05 登记 3a8af0b 之后：旧写法“再中心裁 256×256（code:TEST/test_image.py:48; dataset.py:32-46）”把训练侧 dataset.py 的变换误记为测试路径；A 指出，D 对 GitHub 上述四个文件 @b0911ac 逐行复核。）
- ERF（S.5 §3.1）：随机 50 内容 + 50 风格，缩放到 256×256，生成 2500 张，对中心像素求平均 ERF，比较 AdaIN/AesPA/S2WAT/StyTr²/CAPVST/SaMam（S.6 Fig.III）。正文 Fig.6 展示 SaMam 训练前后 ERF（p.7）。
- 用户研究（S.5 §3.4, Table II）：25 内容 × 25 风格 → 每人 25 组样本，40 人共 1000 票；三维度 content / style / overall。SaMam 得票 641/605/627。
- Content leak 实验（S.5 §3.3, Fig.V–VI）：同一风格化反复 1、10、20 轮。

## 6. 评价指标定义（p.6 §4.1）
- 协议沿用 StyleID [6]。
- **LPIPS ↓**：衡量内容保真（stylized vs content）。骨干网络（AlexNet/VGG）论文未给 → 以 StyleID 官方评测代码为准，待核。（2026-09-28 补：StyleID 原文 SID p.6 写 LPIPS 用 AlexNet 特征空间，见 §11.5；SaMam 论文本身仍未给。）
- **FID ↓**：衡量风格相似（stylized 集合 vs style 集合）。
- **ArtFID ↓ = (1 + LPIPS) × (1 + FID)**（p.6，出自 Wright & Ommer [54]）。
- **CFSD ↓**（content feature structural distance）：额外内容保真指标，"衡量图像 patch 之间的空间相关性"；**公式论文未给**，定义在 StyleID 论文，实现以 StyleID 官方代码为准。注意 Table 2、Table III 表头把它误排成 "CSFD"（p.7, S.6），同一指标。
- 论文没有报 SSIM，也没有报 VGG content/style loss 数值作为指标。

## 7. 主表数字（Table 1, p.6；15 列逐列核对）
| 方法 | 类别 | LPIPS↓ | FID↓ | ArtFID↓ | CFSD↓ | MACs(G)↓ | Time(s)↓ | Params(M)↓ |
|---|---|---|---|---|---|---|---|---|
| AesPA [22] | CNN | 0.4050 | 20.236 | 29.837 | 0.3291 | 334.3 | 0.348 | 24.20 |
| EFDM [60] | CNN | 0.5252 | 34.834 | 54.655 | 0.3391 | 63.3 | 0.027 | 7.01 |
| ATK [64] | CNN | 0.4320 | 24.788 | 36.928 | 0.3683 | 291.4 | 0.049 | 11.18 |
| UCAST [61] | CNN | 0.5786 | 30.527 | 49.768 | 0.3566 | 142.4 | 0.055 | 10.52 |
| StyTr² [8] | Transformer | 0.4992 | 25.204 | 39.285 | 0.4226 | 1283.5 | 0.385 | 35.39 |
| S2WAT [58] | Transformer | 0.4256 | 23.430 | 34.827 | 0.3736 | 582.6 | 0.278 | 64.96 |
| StyleFormer [55] | Transformer | 0.4898 | 28.798 | 44.392 | 0.3976 | 172.1 | 0.207 | 19.90 |
| STTR [48] | Transformer | 0.5755 | 30.302 | 49.316 | 0.3517 | 110.4 | 0.181 | 45.64 |
| ArtFlow [1] | Reversible-NN | 0.5671 | 29.199 | 47.325 | 0.3125 | 517.0 | 0.152 | 6.46 |
| CAPVST [53] | Reversible-NN | 0.4955 | 26.330 | 40.871 | 0.2912 | 179.9 | 0.048 | 4.09 |
| DiffuseIT [29] | Diffusion | 0.6954 | 37.172 | 64.702 | 0.7294 | – | 705.214 | 559.00 |
| ZStar [9] | Diffusion | 0.5674 | 31.240 | 50.534 | 0.4277 | 6639.0 | 42.439 | 1066.24 |
| StyleID [6] | Diffusion | 0.4803 | 24.488 | 37.730 | 0.3132 | 6094.6 | 47.746 | 1066.24 |
| VCT [5] | Diffusion | 0.5429 | 37.485 | 59.379 | 0.4671 | – | 680.972 | 1066.24 |
| **SaMam** | Mamba | **0.3884** | **17.946** | **26.305** | **0.2703** | 77.1 | 0.034 | 18.50 |
- 效率结论（p.7）：MACs 与时间仅次于 EFDM。
- 补充 Table I（S.2）：Mamba-ST [S3]（Botti et al., arXiv 2409.10385）LPIPS 0.5058 / FID 22.663 / ArtFID 35.632 / CFSD 0.4120 / MACs 859.9 G / Time 0.138 s / Params 40.03 M；SaMam 同上。
- **AdaIN 不在 Table 1 中**，论文没有 AdaIN 的任何定量数字（只在 S.6 Fig.III ERF 里出现）。我们与 AdaIN 的对比数字必须自测。

## 8. 消融（Table 2, p.7；Table III, S.6）
Table 2（组件消融，同一 800 张协议）：
| 配置 | 改动 | ArtFID↓ | FID↓ | LPIPS↓ | CFSD↓ |
|---|---|---|---|---|---|
| A | Ours | 26.305 | 17.946 | 0.3884 | 0.2703 |
| B | Zigzag Scan → Cross Scan | 26.808 | 18.293 | 0.3895 | 0.2955 |
| C | 去掉 LoE | 28.607 | 19.257 | 0.4122 | 0.2970 |
| D | S7 Block → S6 Block | 30.476 | 20.905 | 0.3913 | 0.2756 |
| E | SConv → DWConv | 31.446 | 21.044 | 0.4265 | 0.2973 |
| F | 去掉 SCM | 29.341 | 20.066 | 0.3928 | 0.3235 |
| G | SAIN-zero → IN | 30.112 | 20.435 | 0.4048 | 0.3110 |
- 论文**没做**的消融：identity loss 去除、patch size 8 vs 4、训练分辩率、扫描方向数（只做 zigzag vs cross 四方向）。这几项是我们 R2 可补的空白。
- 正文 p.7 关于 B 的原句 "cross scan method jointly reduces ArtFID and CSFD" 与数字矛盾（cross scan 数字更差），按数字理解为 zigzag 更好。

Table III（结构容量消融，S.6；C/E/N 未标者 = 256/512/16）：
| 变体 | VSSMs | SAVSSMs | SAVSSGs | C | E | N | ArtFID↓ | FID↓ | LPIPS↓ | CFSD↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 4 | 2 | 2 | 256 | 512 | 16 | 26.739 | 18.113 | 0.3990 | 0.2990 |
| A2 | 1 | 2 | 2 | 256 | 512 | 16 | 29.722 | 19.839 | 0.4263 | 0.3165 |
| B1 | 2 | 4 | 2 | 256 | 512 | 16 | 26.411 | 17.986 | 0.3911 | 0.2750 |
| B2 | 2 | 1 | 2 | 256 | 512 | 16 | 29.130 | 19.668 | 0.4094 | 0.3187 |
| C1 | 2 | 2 | 4 | 256 | 512 | 16 | 26.288 | 17.855 | 0.3942 | 0.2735 |
| C2 | 2 | 2 | 1 | 256 | 512 | 16 | 28.570 | 18.947 | 0.4323 | 0.2936 |
| D1 | 2 | 2 | 2 | 512 | 512 | 16 | 26.302 | 17.914 | 0.3906 | 0.2710 |
| D2 | 2 | 2 | 2 | 128 | 512 | 16 | 27.953 | 18.295 | 0.4487 | 0.2815 |
| E1 | 2 | 2 | 2 | 256 | 768 | 16 | 26.292 | 17.942 | 0.3880 | 0.2723 |
| E2 | 2 | 2 | 2 | 256 | 256 | 16 | 27.462 | 18.460 | 0.4112 | 0.2802 |
| F1 | 2 | 2 | 2 | 256 | 512 | 32 | 26.671 | 18.193 | 0.3896 | 0.2838 |
| F2 | 2 | 2 | 2 | 256 | 512 | 8 | 28.427 | 18.330 | 0.4706 | 0.2917 |
| Ours | 2 | 2 | 2 | 256 | 512 | 16 | 26.305 | 17.946 | 0.3884 | 0.2703 |

## 9. 论文 vs 代码 不一致清单（A/B/C 对齐前必读）
1. **损失权重**：论文 λs=10, λid1=1, λid2=50，内容项系数 1（p.5 Eq.6）；代码 content_weight 7, style_weight 7, lambda1 70（像素级 id1）, lambda2 1（特征级 id2）（code:train_SaMam.py:92-96; lightningmodel.py:143）。代码与 StyTr² 的 70/1 约定一致，论文写法与之相反。短程复现按代码默认（官方 ckpt 大概率由代码训出），论文写法只在报告"协议差异"节说明，不猜哪个是笔误。
2. **迭代数与 lr 调度**：论文 1M 迭代、每 0.25M 减半；代码默认 200k、1/(1+2e-5·iter) 衰减。
3. **训练裁剪**：论文 "rescale 到 256×256"；代码 Resize 512×512 后 RandomCrop 256。
4. **下采样倍数**：论文记号 4×；代码默认 patch-size 8，另给 x4 权重。Table 1 的 77.1 G MACs / 18.50 M 参数对应哪个 patch 论文未标 → A 在 R1 用 thop/fvcore 各测一遍（512×512 输入）与 77.1 G 对照，能对上的那个就是论文配置。
5. **训练硬件与时长**：论文与 README 均未给。

## 10. 与我们实验的对应关系（给 A/B/C 的最小结论）
- A 的评测集：论文协议是 20 内容 × 40 风格 = 800 张；来源未写。我们用 COCO val2017 前 20 + WikiArt 20（或 40）张固定列表，报告里写明与论文不同来源，不宣称可与 Table 1 直接比。
- A 的 metrics.py 必须有：LPIPS（内容）、FID（风格）、ArtFID = (1+LPIPS)(1+FID)、CFSD（按 StyleID 代码）；VGG content/style loss 与 SSIM 是我们的附加项，论文没有。
- 效率对比：论文条件是 512×512 输出、RTX 3090、MACs（不是 FLOPs）；我们在 T4 上测，绝对时间不可比，只比相对比例与随分辩率的增长趋势。
- B 的消融：论文 Table 2 已覆盖 zigzag/LoE/S7/SConv/SCM/SAIN；我们只能做短程训练，数字不可与 Table 2 直接比，只比同一短程协议下的相对变化。identity loss、patch 4/8 是论文没做的。
- C 的视频应用：论文完全没有视频实验，也没有时序一致性指标；这是纯增量。

## 11. Table 1 基线行 vs StyleID 原文的逐位对比（2026-09-28 补；协调者 20:4xZ 核对任务，A 的 gap_attribution.md §3 候选 4）

只报逐位对比与页码，不解释差异来源。SaMam 页码 = 正文 CVF PDF（p.6 = 论文集 28473，p.7 = 28474）；StyleID 页码 = SID p.k（见文件头）。两份 StyleID PDF 均 `pdftotext -layout` 复核。

### 11.1 问题 ①：SaMam Table 1 的 StyleID 行 vs StyleID 自报值 —— **4/4 指标不同，0 格逐位相同**
| 指标 | SaMam Table 1 "StyleID [6]" 列（p.6） | StyleID Table 1 "Ours"（SID p.6） | 差（SaMam − StyleID） |
|---|---|---|---|
| LPIPS↓ | 0.4803 | 0.5055 | −0.0252 |
| FID↓ | 24.488 | 18.131 | +6.357 |
| ArtFID↓ | 37.730 | 28.801 | +8.929 |
| CFSD↓ | 0.3132 | 0.2281 | +0.0851 |
- StyleID 自己的 Table 3 配置 A "Ours (γ = 0.75, default)" = ArtFID 28.80 / FID 18.13 / LPIPS 0.505（SID p.8），与其 Table 1 一致（四舍五入）。
- 两行各自满足 ArtFID = (1+LPIPS)(1+FID)：1.4803 × 25.488 = 37.730；1.5055 × 19.131 = 28.802 → 不是转录错位，是两组不同的测量值。

### 11.2 问题 ②：SaMam Table 1 的 StyTR² 行 vs StyleID Table 1 的 StyTR2 列 —— **4/4 不同，0 格相同**
| 指标 | SaMam "StyTr2 [8]"（p.6） | StyleID "StyTR2"（SID p.6） | 差 |
|---|---|---|---|
| LPIPS↓ | 0.4992 | 0.5445 | −0.0453 |
| FID↓ | 25.204 | 18.890 | +6.314 |
| ArtFID↓ | 39.285 | 30.720 | +8.565 |
| CFSD↓ | 0.4226 | 0.3011 | +0.1215 |
- 同样各自自洽：1.4992 × 26.204 = 39.285；1.5445 × 19.890 = 30.720。

### 11.3 两表共有的全部 6 个基线（引用同一原始论文；SaMam 引号 / StyleID 引号）：**24 格 0 格逐位相同**
ArtFlow An et al. [1 / 1]、StyTR² Deng et al. [8 / 9]、AesPA-Net Hong et al. [22 / 16]、EFDM Zhang et al. [60 / 51]、DiffuseIT Kwon & Ye [29 / 22]、StyleID Chung et al. [6 / Ours]。格式 LPIPS / FID / ArtFID / CFSD；差 = SaMam − StyleID。
| 方法 | SaMam Table 1（p.6） | StyleID Table 1（SID p.6） | 差 | FID 比 |
|---|---|---|---|---|
| AesPA(-Net) | 0.4050 / 20.236 / 29.837 / 0.3291 | 0.5135 / 19.760 / 31.420 / 0.2464 | −0.1085 / +0.476 / −1.583 / +0.0827 | ×1.02 |
| EFDM | 0.5252 / 34.834 / 54.655 / 0.3391 | 0.6430 / 20.062 / 34.605 / 0.3346 | −0.1178 / +14.772 / +20.050 / +0.0045 | ×1.74 |
| StyTR² | 0.4992 / 25.204 / 39.285 / 0.4226 | 0.5445 / 18.890 / 30.720 / 0.3011 | −0.0453 / +6.314 / +8.565 / +0.1215 | ×1.33 |
| ArtFlow | 0.5671 / 29.199 / 47.325 / 0.3125 | 0.5562 / 21.252 / 34.630 / 0.2920 | +0.0109 / +7.947 / +12.695 / +0.0205 | ×1.37 |
| DiffuseIT | 0.6954 / 37.172 / 64.702 / 0.7294 | 0.6921 / 23.065 / 40.721 / 0.3428 | +0.0033 / +14.107 / +23.981 / +0.3866 | ×1.61 |
| StyleID | 0.4803 / 24.488 / 37.730 / 0.3132 | 0.5055 / 18.131 / 28.801 / 0.2281 | −0.0252 / +6.357 / +8.929 / +0.0851 | ×1.35 |
- 名字相近但不是同一篇、不配对：SaMam 的 UCAST [61]（Zhang et al. 2023）vs StyleID 的 CAST（Zhang et al. 2022）。AdaIN 只在 StyleID 表里（SaMam 无 AdaIN 数字，见 §7）。
- 事实性推论（不涉及原因）：CFSD 是 StyleID 提出的指标（SID p.6 原句 "we additionally introduce Content Feature Structural Distance (CFSD)"），2024 年以前的基线论文不可能自报 CFSD；Table 1 里 2024 年前基线的 CFSD 若非重测，唯一可抄来源是 StyleID 的表，而两表 CFSD 无一格相同。

### 11.4 问题 ③：SaMam 正文对基线数字来源的措辞（逐字）
- p.7 §4.2 首段："We obtain the results of the methods by following their official code with default configurations."
- p.7 §4.2.2 (1) Stylization Quality："We collect 20 content images and 40 style images to synthesize 800 stylized images for each method and show their average metric scores in Table 1."
- p.6 §4.1 Evaluation Metrics："Following the protocol of StyleID [6], we use ArtFID [54] and content feature structural distance (CFSD) as metrics."
- 正文 PDF 全文与 Table 1 标题均无"数字引自原论文 / reported in / taken from"之类表述（grep reported in / taken from / from their paper / borrow：0 命中）。
- SaMam **没有**说明其 20 + 40 张图是否就是 StyleID 的那一组（§5 已记"来源未写"）——查不到。

### 11.5 StyleID 一侧的协议原句与公开评测图（供 A 对照）
- SID p.6："All input images are center-cropped to 512 × 512 resolution. Also, for quantitative comparison, we randomly selected 20 content and 40 style images from each dataset, yielding 800 stylized images as StyTR2 [9] has done."
- SID p.6："We employ the publicly available implementations of all baselines, using their recommended configurations."
- SID p.6（CFSD 段）："since LPIPS utilizes the feature space of AlexNet [20] pre-trained for classification task on ImageNet" → StyleID 协议的 LPIPS 是 AlexNet 骨干（补 §6 的"待核"：与我们 metrics.py 的 LPIPS(alex) 同骨干）。
- StyleID 仓库 github.com/jiwoogit/StyleID（README @ d4ea655）公开了评测用的 20 张内容图 `data/cnt/00–19.png` 与 40 张风格图 `data/sty/00–39.png`（README 原句："For a quantitative evaluation, we incorporate a set of randomly selected inputs from MS-COCO and WikiArt in './data' directory." … "(40 styles, 20 contents -> 800 style images, 800 content images)"），评测脚本用 matthias-wright/art-fid（`evaluation/eval_artfid.py`）。是否与 SaMam 所用的 800 张相同：SaMam 论文未写，查不到。

### 11.6 结论（只陈述核到的事实）
SaMam Table 1 的 StyleID 行与 StyTR² 行**不是** StyleID 论文自报值的转抄（0/8 格相同；6 个共有基线 0/24 格相同），SaMam 正文明确写基线结果来自"跑官方代码、默认配置"、在其自己的 800 张上算平均 → 按论文自述，Table 1 内 SaMam 行与各基线行是同集、同协议。SaMam 的 800 张是否即 StyleID 公开的 800 张：论文未写。
