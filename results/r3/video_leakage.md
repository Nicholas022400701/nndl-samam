# SaMam 视频输出左上角「人脸碎片」核实报告（Rococo 风格）

- 范围：只核实、不改任何交付物、不下机制结论。全程 CPU（图像读取 / 模板匹配 / 拼图），GPU 墙钟不变。
- 触发：协调者 08:3xZ 转达的发现：cows × Rococo 的 SaMam 与 SaMam+blend 输出左上角有一张人脸碎片（眼、鼻、嘴），input 同区域是纯草地，StyTR² / AdaIN 没有。
- 数据来源：cows × Rococo 与 dog × Naive Art 五路 30 帧本地抽帧 `results/r3/frames_demo/frames/`（856×480 PNG）；其余 cell 的帧用本地 CLI 从视频作业 lab-tern-03 的输出目录按文件名拉取（`frames/<stream>/<seq>/<style>/<t>.png`，共 66 帧，0 GPU）；风格图取自 512 风格池 `data512/style/` 的同名 jpg（512×512，与作业所用同一文件）。
- 脚本：`app/lab/leakage_check.py`（输出全部图与数字），数字：`results/r3/video_leakage/leakage_numbers.json`。
- 总图（共享机）：**`/data/samam/results/r3/video_leakage/fig_leakage_summary.png`**（3162×3544；仓内文本版 `fig_leakage_summary.svg`，JPEG q70 内嵌，2141×2400）。分图：`panel_A_identity.png`（是否同一张脸 / 尺度）、`panel_B_rococo_cells.png`（五个 Rococo cell）、`panel_C_cows_controls.png`（同 cell 各路对照）、`panel_D_other_styles.png`（另两个风格）、`cows_allframes_contact.png`（cows 五路 × 30 帧左上角接触表）。

## 1. 现象在哪里（cows × Rococo，856×480 帧）

| 部件 | 帧内位置（px，x 向右 y 向下） |
|---|---|
| 眼（含上方眉影） | x 5–38，y 18–32；瞳孔约 (22, 25)；被左帧边裁掉内眼角一侧 |
| 鼻孔（两点） | x 12–30，y 74–82 |
| 嘴（上下唇） | x 10–35，y 93–102 |
| 面颊边缘 → 右侧变深色 | x≈45（y 40–100）；x≈40（y≈130） |
| 肤色区域整体 | x 0–50，y 12–140 |

- SaMam 30/30 帧、SaMam+blend 30/30 帧都有，位置不随帧变化（眼模板匹配位置 x 4–8、y 20–22，见 §3）；30 帧平均图（总图 A 第 4 格）里眼、鼻孔、嘴仍清晰，说明碎片基本静止。
- 同一 cell 的 input 该区域是草地；StyTR² 与 AdaIN 30 帧都没有这张脸（§4）。
- 碎片颜色始终是肤色（粉棕），与该处内容颜色无关（cows 绿草、kite-surf 蓝海、dog 灰墙，见 §3 图 B）。

## 2. 是否同一张脸 / 同一只眼、有没有翻转缩放（总图 A）

风格图 Chardin *Portrait of a Young Girl (1777)*（512×512）里女孩脸朝观者右侧偏转；观者右侧那只眼 + 鼻 + 嘴 + 右面颊边缘在 10 px 网格上人工读出的坐标，与碎片对照：

| 地标 | 风格图 (px) | SaMam cows f0 帧 (px) |
|---|---|---|
| 眼中心 | (325, 182) | (22, 25) |
| 眼横向跨度（内眼角–外眼角） | 305–345（40 px） | 5–38（33 px；内侧可能被帧边裁掉） |
| 鼻孔中心 | (313, 230) | (21, 78) |
| 嘴中心 | (300, 252) | (22, 98) |
| 面颊边缘（眼下约 18 px 处） | (355, 200) | (45, 45) |

- 由地标得到的「帧 / 风格图」比例：眼宽 0.82；眼→鼻孔竖向 1.10；眼→嘴竖向 1.04；眼→面颊边缘横向 0.77。即横向约 0.8×、竖向约 1.05×，读数不确定度约 ±0.1（碎片模糊）。总图 A 第 6 格是按 sx=0.77、sy=1.04 缩放并对齐眼中心的风格图，可与第 3/4 格直接比。
- 翻转：碎片里眼在上、鼻孔在下、嘴更下，瞳孔偏帧右，面颊右侧是深色背景，x 60–90 没有第二只眼。这与**未翻转**的风格图观者右半张脸被左帧边切掉一部分的布局一致；总图 A 第 7 格给出水平翻转版风格图供比对（翻转后第二只眼与发/帽应出现在右侧，碎片里没有）。
- 说明：把风格图整脸 / 单眼作模板在各向异性尺度下向帧内搜索（或反向）时，归一化互相关不具区分力（风格化后纹理与渲染都变了，控制帧也能到 0.45–0.6），所以尺度与翻转只用上述人工地标判断，不用模板分数。

## 3. 另四个 Rococo cell 的 SaMam 帧（总图 B；帧 0/5/10/15/20/25/29 各 7 张）

方法：用 cows f0 碎片的「眼」（高通亮度，框 (4,22)–(60,62)）作模板，在每帧左上 220×180 区域做归一化互相关（NCC）；分数高且落在同一位置 = 同一渲染的眼出现在同一像素位置。参考分布：cows input 30 帧 0.16–0.20，cows StyTR² 0.22–0.35，cows AdaIN 0.19–0.27，各 cell input ≤ 0.37，dog / kite-surf 的 StyTR² / AdaIN ≤ 0.42（且都不在碎片位置）。

| cell | f0 | f5 | f10 | f15 | f20 | f25 | f29 | 落在碎片位置的帧 |
|---|---|---|---|---|---|---|---|---|
| cows | 1.00 @(4,22) | 0.88 @(4,22) | 0.88 @(4,22) | 0.68 @(5,22) | 0.81 @(4,22) | 0.58 @(4,21) | 0.93 @(4,22) | 30/30（全 30 帧 0.56–1.00） |
| kite-surf | 0.36（别处；肉眼可见淡肤色块） | 0.70 @(5,21) | 0.77 @(8,22) | 0.74 @(8,21) | 0.78 @(6,21) | 0.50 @(4,21) | 0.51 @(4,18) | 6/7 |
| dog | 0.28 @(4,21)（淡） | 0.47 @(4,21) | 0.30（别处） | 0.34（别处） | 0.34（别处） | 0.40 @(3,22) | **0.87 @(4,22)** | 4/7（清晰 1、弱 3） |
| blackswan | 0.28（别处） | 0.30（别处） | 0.31（别处） | 0.38（别处） | 0.70 @(4,21) | 0.68 @(4,21) | 0.59 @(3,20) | 3/7 |
| camel | 0.30 | 0.26 | 0.22 | 0.22 | 0.22 | 0.24 | 0.26 | 0/7（全部别处） |

- SaMam+blend f15：cows 0.78 @(4,20)、kite-surf 0.72 @(7,21)、dog 0.34、blackswan 0.39、camel 0.24 —— 与同帧 SaMam 一致。
- 事实：凡出现，位置都在模板原点 x 3–8、y 18–22（同一像素位置，与内容序列无关）；是否看得见随内容变化：cows 全程、kite-surf 第 5 帧起、blackswan 第 20 帧起、dog 只在 f29 清晰（f0/f5/f25 弱），camel 七帧都没有（camel 左上角是密叶 / 树干）。肉眼看图 B：出现时都是同样的肤色块 + 眼影，dog f29 / blackswan f20–29 / kite-surf f5–29 与 cows 的碎片形状一致。
- 对照：五个 cell 的 input 帧（f0/15/29）在该位置都不匹配（≤ 0.37）。

## 4. 同 cell 的 StyTR² / AdaIN（总图 C、接触表）

- cows × Rococo 30 帧全查：眼模板 NCC StyTR² 0.22 / 0.27 / 0.35（min / 中位 / max），AdaIN 0.19 / 0.22 / 0.27，input 0.16 / 0.18 / 0.20，最佳匹配位置都不在碎片处（0/30）；接触表 `cows_allframes_contact.png` 五路 × 30 帧左上角 110×150 逐帧肉眼看过：StyTR² 左上是暗绿纹理加一道亮斑（约 (120–160, 65)，随帧微动），AdaIN 是暗绿纹理加竖向暗纹，都不成脸。
- dog / kite-surf × Rococo 的 StyTR² / AdaIN f0、f29（作业输出拉取）：NCC 0.28–0.42，不在碎片位置，肉眼无脸。
- SaMam vs SaMam+blend：30 帧都 30/30 出现，数值几乎一样（中位 0.80 vs 0.78）。

## 5. 另两个风格的 SaMam 帧（总图 D）

- Cubism（Konchalovsky, *Still Life with Violin*）与 Naive Art（Rousseau, *The Wedding Party*）各 5 个 cell 的 SaMam f15 整帧与左上角都看过：没有可辨认的脸、人形、小提琴或其它物体；左上角是笔触 / 叶片纹理。可记录的观察：Cubism 的 cows、blackswan 与 Naive 的 cows、kite-surf 沿左帧边有竖向条纹（只记录，不解释）。眼模板 NCC 0.20–0.40，均在参考分布内。

## 6. 其它可复核的数字

- 30 帧亮度时间标准差（眼框内 / 整帧）：SaMam 6.7 / 14.0，SaMam+blend 5.1 / 13.3，StyTR² 1.8 / 18.5，AdaIN 3.2 / 13.8，input 10.4 / 26.0（原样给出；三种风格化输出在该角都比 input 平稳，不能单独作为「碎片静止」的证据，静止性以 §3 的 30/30 同位置匹配为准）。
- 帧间跨序列相关（f15，左上 (0,15)–(64,140) 高通亮度；早前临时脚本所得，未入仓）：Rococo cows–kite-surf +0.36、dog–kite-surf +0.16，其余 ≈ 0；Cubism / Naive 任意两 cell ≤ +0.24；input 对照 ≤ 0.09。

## 7. 未做 / 边界

- 不推断机制（为什么在固定像素位置、为什么与内容无关、与 856×480 vs 512×512 尺寸的关系等不在本报告内）。
- 其它四个 cell 只看了 7/30 帧；samam+feat 流未查；地标为人工读数（±0.1 尺度不确定度）。
- 所有交付物（视频、幻灯片、REPORT、zip）未改动。

## 8. cows × Rococo 三家帧级指标（runs[] 直拷，供论文/幻灯引用）

来源：`results/r3/raw/lab-tern-03/artifacts/summary.json` 的 `runs[]`（sequence = cows，style = Rococo…），每流 30 帧均值；定义与全表见 `results/r3/REPORT_LAB.md`（style / content = 上游 SaMam 训练用的 VGG 风格 / 内容损失，越小越接近风格图 / 内容帧；LPIPS(O,C) = AlexNet LPIPS，输出 vs 内容帧；CFSD = relu3\_1 自相似 KL，每 5 帧取中央 480 px；E\_warp 同 §1 定义）。数字原样四位小数。

| 流 | style\_upstream ↓ | style\_relu1\_4 ↓ | content\_upstream ↓ | content\_relu4\_1 | content\_relu5\_1 | LPIPS(O,C) ↓ | CFSD ↓ | E\_warp ↓ |
|---|---|---|---|---|---|---|---|---|
| samam | 1.2093 | 0.3994 | 0.8448 | 0.3622 | 0.4826 | 0.3519 | 0.0579 | 0.00043 |
| samam+blend | 1.4198 | 0.4588 | 0.8089 | 0.3510 | 0.4579 | 0.3673 | 0.0576 | 0.00011 |
| samam+feat | 1.6283 | 0.7410 | 1.1249 | 0.4904 | 0.6345 | 0.4676 | 0.0694 | 0.00019 |
| stytr2 | 1.0536 | 0.2979 | 1.5710 | 0.6634 | 0.9076 | 0.4781 | 0.0916 | 0.00246 |
| stytr2+blend | 1.1262 | 0.3085 | 1.5009 | 0.6271 | 0.8738 | 0.4939 | 0.0849 | 0.00048 |
| adain | 1.1307 | 0.2490 | 1.8766 | 0.7795 | 1.0971 | 0.5557 | 0.1056 | 0.00152 |
| adain+blend | 1.3610 | 0.4729 | 2.0081 | 0.8392 | 1.1689 | 0.5935 | 0.1033 | 0.00034 |

15 cell 均值（plain 三流，同 summary 的 `streams` 表）：

| 流 | style\_upstream | content\_upstream | LPIPS(O,C) | CFSD | E\_warp |
|---|---|---|---|---|---|
| samam | 1.1152 | 1.2036 | 0.4004 | 0.0590 | 0.00451 |
| stytr2 | 0.8253 | 1.8398 | 0.5049 | 0.1131 | 0.00671 |
| adain | 0.9309 | 2.1386 | 0.5675 | 0.1399 | 0.00849 |

事实（只读数字）：
- 本 cell 三家 plain 流的 style\_upstream：SaMam 1.2093 > AdaIN 1.1307 > StyTR² 1.0536（SaMam 最高 = 离风格图最远）；content\_upstream：SaMam 0.8448 < StyTR² 1.5710 < AdaIN 1.8766；LPIPS(O,C)：SaMam 0.3519 < StyTR² 0.4781 < AdaIN 0.5557；CFSD：SaMam 0.0579 < StyTR² 0.0916 < AdaIN 0.1056。
- 15 cell 均值同向：style\_upstream SaMam 1.1152 > AdaIN 0.9309 > StyTR² 0.8253；content\_upstream SaMam 1.2036 < StyTR² 1.8398 < AdaIN 2.1386。
- cows × Rococo 的 style\_upstream 在 samam 的 15 个 cell 里从高到低排第 6（最高 dog × Naive_Art_Primitivism 1.4241）。
- cows × Rococo 的 style\_upstream 在 stytr2 的 15 个 cell 里从高到低排第 3（最高 kite-surf × Naive_Art_Primitivism 1.1291）。
- cows × Rococo 的 style\_upstream 在 adain 的 15 个 cell 里从高到低排第 6（最高 kite-surf × Naive_Art_Primitivism 1.5610）。
- SaMam 五个 Rococo cell 的 style\_upstream：blackswan 1.0794、camel 1.1407、cows 1.2093、dog 1.2691、kite-surf 1.0913。
- +blend / +feat 两种稳定化流的 style\_upstream 都比 plain 高（SaMam 1.4198 / 1.6283 vs 1.2093），与 REPORT\_LAB.md 的全表趋势一致。
