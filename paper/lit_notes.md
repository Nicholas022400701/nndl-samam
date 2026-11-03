# 文献核查笔记 · nndl-samam（agent D，核查日 2026-09-27）

规矩：每条都在 2026-09-27 用一手记录核过（Crossref DOI 记录、PMLR / NeurIPS 论文集页、CVF 开放获取页、Kaggle 官方页），核法写在 `refs.bib` 每条上方的注释里，原始记录存 `verify/crossref_meta.json`、`verify/fetch_meta.log`（复跑：`cd paper/verify && python3 fetch_meta.py`）。凭记忆的一条都没写。

2026-11-03（天才）按项目引用纪律（2026-10-22：只引正式出版版本，有 DOI 或论文集页；预印本一律不引、不列）改写本文件：S4 → ICLR 2022、Mamba → COLM 2024、ReCoNet → ACCV 2018（LNCS 11366）、DAVIS 2017 → 官方数据页（key 改为 davis2017）；gatys2015neural 只有预印本，删除，引用并入 gatys2016image；下面每条的链接一律改为 DOI / 论文集页，核法里不再列预印本记录。

每条格式：**bib key** — 它对本文有什么用。｜核法｜链接

## 1. 研究对象与协议来源

- **liu2025samam** — 被复现的论文本身。方法节、复现表、消融表、协议差异节全都对着它写；数字与页码见 `paper_facts.md`。｜Crossref DOI 10.1109/CVPR52734.2025.02651 + CVF 页 + PDF 页脚｜https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_SaMam_Style-aware_State_Space_Model_for_Arbitrary_Image_Style_Transfer_CVPR_2025_paper.pdf
- **chung2024styleid** — SaMam 的评测协议来源（LPIPS/FID/ArtFID/CFSD，p.6 原话 "Following the protocol of StyleID"）；CFSD 的定义只在这篇里有，A 写 metrics.py 时按它的官方代码。｜Crossref DOI 10.1109/CVPR52733.2024.00840 + CVF 页｜https://doi.org/10.1109/CVPR52733.2024.00840
- **botti2025mambast** — 与 SaMam 同期的另一 Mamba 风格迁移方法（WACV 2025），补充材料 Table I 把它当唯一同类基线；Related works 里"Mamba 做风格迁移"只有这两篇。｜Crossref WACV 2025 DOI 10.1109/WACV61041.2025.00757｜https://doi.org/10.1109/WACV61041.2025.00757

## 2. 状态空间模型与 Mamba（Related works 2.2 节的骨干）

- **gu2021s4** — S4：结构化状态空间的起点，Preliminaries 里 Eq.1–4（连续 ODE → ZOH 离散 → RNN 形式 → 全局卷积核 K）出自这条线。｜OpenReview 会议页：ICLR 2022，Accept (Oral)，2026-11-03 核｜https://openreview.net/forum?id=uYLFoz1vlAC
- **gu2023mamba** — Mamba/S6：让 B、C、Δ 依赖输入（selective scan）+ 硬件感知并行扫描；SaMam 的 S7 就是在 S6 上把 A、D 改成由风格嵌入预测。讲 S7 之前必须先讲清 S6 的哪些参数是输入相关的。｜OpenReview 会议页：COLM 2024，Accept，2026-11-03 核｜https://openreview.net/forum?id=tEYskw1VY2
- **dao2024mamba2** — Mamba-2/SSD：证明 SSM 与（掩码）注意力的对偶。补充材料 §2 引它来解释 Mamba-ST 为什么是"注意力视角"、SaMam 为什么是"全局卷积视角"；讨论节可以用。｜PMLR v235/dao24a｜https://proceedings.mlr.press/v235/dao24a.html
- **liu2024vmamba** — VMamba：SS2D 块与四方向 cross scan。SaMam 编码器 VSSM 直接沿用 Linear→DWConv→SS2D→Linear；消融 B 的对照扫描就是 cross scan。｜NeurIPS 2024 论文集页｜https://proceedings.neurips.cc/paper_files/paper/2024/hash/baa2da9ae4bfed26520bb61d259a3653-Abstract-Conference.html
- **zhu2024vim** — Vision Mamba (Vim)：双向 sweep scan 的 ViT 式骨干。Fig.2(b) 把它与 VMamba 并列当作"已有扫描方式"。｜PMLR v235/zhu24f｜https://proceedings.mlr.press/v235/zhu24f.html
- **guo2024mambair** — MambaIR：提出 "local pixel forgetting" 与 "channel redundancy" 两个问题并用卷积 + 通道注意力补，SaMam 的 LoE 就是这个思路；消融 C（去 LoE）的动机引它。｜Crossref ECCV 2024 DOI 10.1007/978-3-031-72649-1_13｜https://doi.org/10.1007/978-3-031-72649-1_13

## 3. 神经风格迁移（Related works 2.1 节 + 基线）

- **gatys2016image** — 优化式风格迁移的起点，Gram 统计量定义风格；Introduction 第一句引（原并列的 gatys2015neural 只有预印本，2026-11-03 按引用纪律删除，引用并入本条）。｜Crossref CVPR 2016 DOI 10.1109/CVPR.2016.265｜https://doi.org/10.1109/CVPR.2016.265
- **huang2017adain** — AdaIN：mean/std 对齐做任意风格迁移。三重身份：(1) SaMam 风格损失 Eq.8 就是 AdaIN 的 mean/std 匹配；(2) SAIN 是 AdaIN 思路的可学习版；(3) 我们 R1/R3 的 CNN 基线与 ERF 对照就是 AdaIN（论文只在补充 Fig.III 用过它，没有定量数字，我们自测）。｜CVF 页 + Crossref ICCV 2017 DOI 10.1109/ICCV.2017.167｜https://doi.org/10.1109/ICCV.2017.167
- **li2017wct** — WCT：白化-着色变换的任意风格迁移，Related works 里"CNN + 特征统计变换"这条线的另一代表。｜NeurIPS 2017 页｜https://papers.nips.cc/paper_files/paper/2017/hash/49182f81e6a13cf5eaa496d51fea6406-Abstract.html
- **park2019sanet** — SANet：把注意力引入任意风格迁移（内容-风格特征互注意力），Related works 里"注意力式 CNN 方法"的起点。｜Crossref CVPR 2019 DOI 10.1109/CVPR.2019.00603｜https://doi.org/10.1109/CVPR.2019.00603
- **liu2021adaattn** — AdaAttN：注意力加权的逐点 AdaIN；同一条线的后续，也是 SaMam 讨论"注意力方法难保局部细节"时的典型对象。｜Crossref ICCV 2021 DOI 10.1109/ICCV48922.2021.00658｜https://doi.org/10.1109/ICCV48922.2021.00658
- **deng2022stytr2** — StyTr²：Transformer 风格迁移代表，SaMam Table 1 里 Transformer 组的主对手（LPIPS 0.4992 / ArtFID 39.285 / 1283.5 G MACs / 35.39 M）；identity loss 与 Lid1/Lid2 写法从它来；我们 R1/R3 的 Transformer 基线与效率对照就是它（官方仓库 diyiiyiii/StyTR-2）。｜CVF 页 + Crossref CVPR 2022 DOI 10.1109/CVPR52688.2022.01104｜https://doi.org/10.1109/CVPR52688.2022.01104
- **chandran2021adaconv** — AdaConv：由风格预测 depthwise 卷积核，SaMam 的 SConv 明确说"inspired by AdaConv"，S7 把 A 展开成风格相关全局卷积核的想法也引它；上游代码致谢的 ada-conv-pytorch 是它的非官方实现。｜CVF 页 + Crossref CVPR 2021 DOI 10.1109/CVPR46437.2021.00788｜https://openaccess.thecvf.com/content/CVPR2021/html/Chandran_Adaptive_Convolutions_for_Structure-Aware_Style_Transfer_CVPR_2021_paper.html
- **an2021artflow** — ArtFlow：可逆网络风格迁移，Table 1 的 Reversible-NN 组；补充材料 §3.3 的 "content leak" 概念也引它。｜Crossref CVPR 2021 DOI 10.1109/CVPR46437.2021.00092｜https://doi.org/10.1109/CVPR46437.2021.00092
- **zhang2022cast** — CAST：对比学习做风格表示，Related works 里"风格表示学习"一条；SaMam Table 1 的 UCAST 是它的期刊扩展（UCAST 本身我们不单独引）。｜Crossref SIGGRAPH '22 DOI 10.1145/3528233.3530736｜https://doi.org/10.1145/3528233.3530736

## 4. 指标

- **zhang2018lpips** — LPIPS 定义；论文用它衡量内容保真（stylized vs content）。骨干（AlexNet/VGG）论文未说，以 StyleID 代码为准。｜Crossref CVPR 2018 DOI 10.1109/CVPR.2018.00068｜https://doi.org/10.1109/CVPR.2018.00068
- **heusel2017fid** — FID 定义；论文用它衡量风格相似（stylized 集合 vs style 集合）。｜NeurIPS 2017 页｜https://papers.nips.cc/paper_files/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html
- **wright2022artfid** — ArtFID = (1+LPIPS)(1+FID)，SaMam 主指标（Fig.1 横轴、Table 1/2 第一行）。｜Crossref GCPR 2022 DOI 10.1007/978-3-031-16788-1_34｜https://doi.org/10.1007/978-3-031-16788-1_34

## 5. 视频风格迁移与时序一致性（R3 应用节）

- **ruder2016video** — 最早的视频风格迁移；定义了用光流把前一帧结果 warp 到当前帧、在非遮挡区算差的时序损失，我们的 warping error 指标就是这个定义。｜Crossref GCPR 2016 DOI 10.1007/978-3-319-45886-1_3（LNCS 9796 pp.26–36）｜https://doi.org/10.1007/978-3-319-45886-1_3
- **chen2017coherent** — 前馈式在线视频风格迁移（特征层 warp + 融合），我们"前帧特征混合"稳定化变体的先例。｜Crossref ICCV 2017 DOI 10.1109/ICCV.2017.126｜https://doi.org/10.1109/ICCV.2017.126
- **gao2018reconet** — ReCoNet：实时相干视频风格迁移，特征级 + 输出级时序损失；Related works 一句话。会议版 2026-11-03 经 Crossref 核到：Computer Vision – ACCV 2018，LNCS 11366，pp. 637–653，Springer Cham（出版 2019）。｜Crossref DOI 10.1007/978-3-030-20876-9_40｜https://doi.org/10.1007/978-3-030-20876-9_40
- **wang2020rerevst** — ReReVST（Consistent Video Style Transfer via Relaxation and Regularization，TIP 2020）：不训练视频专用网络、靠松弛与正则化让单图模型输出时序稳定——与我们"不重训 SaMam、只在推理时稳定化"的做法最接近。｜Crossref TIP DOI（vol.29 pp.9125–9139）｜https://doi.org/10.1109/TIP.2020.3024018
- **deng2021mccnet** — MCCNet：任意视频风格迁移（多通道相关），SaMam 引它作内容/风格损失来源 [7]；也是视频节的相关工作。｜Crossref AAAI 2021 DOI 10.1609/aaai.v35i2.16208｜https://doi.org/10.1609/aaai.v35i2.16208
- **teed2020raft** — RAFT 光流；我们用 torchvision 的预训练 RAFT 算 warping error 的光流与遮挡掩码。｜Crossref ECCV 2020 DOI 10.1007/978-3-030-58536-5_24｜https://doi.org/10.1007/978-3-030-58536-5_24

## 6. 分析工具、骨干、数据集

- **luo2016erf** — 有效感受野定义（输出中心像素对输入的梯度幅值图）；SaMam Fig.6 / 补充 Fig.III 用它，我们 R1 的 ERF 对比也按它。｜NeurIPS 2016 页｜https://papers.nips.cc/paper_files/paper/2016/hash/c8067ad1937f728f51288b3eb986afaa-Abstract.html
- **simonyan2015vgg** — VGG-19：损失网络（relu1_1–relu5_1）与 AdaIN 编码器。｜ICLR 2015 接收列表（oral；该届会议无 DOI），2026-11-03 核｜https://iclr.cc/archive/www/doku.php%3Fid=iclr2015:accepted-main.html
- **lin2014coco** — MS-COCO：内容图来源（训练 train2017，我们评测取 val2017）。｜Crossref ECCV 2014 DOI 10.1007/978-3-319-10602-1_48｜https://doi.org/10.1007/978-3-319-10602-1_48
- **davis2017** — DAVIS 2017：视频帧集来源（R3）。2017 挑战赛技术报告只有预印本，按引用纪律改引官方数据页（TrainVal 480p）；key 由 ponttuset2017davis 改为 davis2017（2026-11-03）。｜DAVIS 官方页｜https://davischallenge.org/davis2017/code.html
- **painterbynumbers** — WikiArt / painter-by-numbers：风格图来源。SaMam 引 WikiArt 用的是一篇会计教育文章（[41] Phillips & Mackintosh 2011），与数据集无关，我们不照抄，直接引 Kaggle 竞赛页。页面不显示年份，故 bib 不写 year。｜Kaggle 页｜https://www.kaggle.com/competitions/painter-by-numbers

## 未收录 / 有保留

- **S4 的 ICLR 2022、Mamba 的 COLM 2024 会议信息**：2026-09-27 核不到（OpenReview 有浏览器验证、dblp 超时）；2026-11-03 已在 OpenReview 核到（见上），bib 已改为会议版。
- **ReCoNet 的会议版**：2026-09-27 我猜的 WACV DOI 10.1109/WACV45572.2020.9093466 解析出来是另一篇论文（Self-Orthogonality Module），已弃用；2026-11-03 经 Crossref 核到 ACCV 2018 章节 DOI（见上）。
- **AdaConv 的预印本**：不存在；脚本里我曾误把 AdaAttN 的预印本号映射到 adaconv，已删除，bib 以 CVF + Crossref 为准。
- **UCAST、AesPA、EFDM、ATK、S2WAT、StyleFormer、STTR、CAPVST、DiffuseIT、ZStar、VCT**（SaMam Table 1 其余基线）：本项目不复现它们，只在复现表里转录 SaMam 报告的数字并注明"数字取自 SaMam Table 1"，因此不单独入 bib；要引再核。
- **Phillips & Mackintosh 2011（SaMam 的 WikiArt 引文 [41]）**：会计教育案例文章，与数据集无关，不收。
- **ZigMa、PlainMamba**（zigzag scan 的灵感来源 [23][57]）：只在讲 zigzag 动机时可能用一句，暂不收；要用先核正式出版版本（DOI / 论文集页），核不到就不引。
- **CVF 与 IEEE 页码差**：AdaConv（CVF 7972–7981 / IEEE 7968–7977）、StyTr²（CVF 11326–11336 / IEEE 11316–11326）、AdaIN（CVF 1501–1510 / IEEE 1510–1519）。bib 印 CVF 页码，注释记 IEEE 页码。
