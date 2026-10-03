# SCRIPT · SaMam final presentation (AI3003 NNDL)

Speaker mapping (placeholders; the order is decided by the team lead and the pinyin spelling is to be confirmed — names in this file only, never on slides 2–39):

| Placeholder | Slides | Name (pinyin, family name first) | 姓名 |
|---|---|---|---|
| Speaker 1 | 1–5 | Ou Zihao | 区梓灏 |
| Speaker 2 | 6–10 | Pang Yinuo | 庞一诺 |
| Speaker 3 | 11–15 | Yao Yanshui | 姚堰水 |
| Speaker 4 | 16–21 | Chen Zihan | 陈梓涵 |
| Speaker 5 | 22–24 | Wang Sihao | 王思皓 |

Total: **2010 words ≈ 14:21 at 140 words per minute** (target 13:00; hard window 12–15 min; each speaker ≥ 2 min). Per speaker: Speaker 1 338 words ≈ 2:25 · Speaker 2 429 words ≈ 3:04 · Speaker 3 435 words ≈ 3:06 · Speaker 4 511 words ≈ 3:39 · Speaker 5 297 words ≈ 2:07.

How to read: each page has one section; the **EN** paragraph is what is said, the **中** paragraph is a sentence-by-sentence Chinese reading version. Stage cues are bilingual and inline: `[click] [点击]` = one fragment (`[click ×3]` = three), `[video plays] [视频起播]` = the clip starts by itself on entering the page, `[next] [下一页]` = turn the page. Speak the words in the slide text exactly as they appear (numbers, "not better", "post-hoc variant", "undecided"). The `N` overlay in the deck shows a two-line cue for each page; this file is the full text. Timing per page is at 140 wpm; the deck's `data-time` values are set from this file.

## 01 · Title (Speaker 1 · 0:21 · 48 words)

**EN** Good afternoon. We are the SaMam group, and this is our final presentation for AI3003. SaMam is a Mamba-based style transfer model; we tried to reproduce it, attribute its gaps, ablate its parts, and test it on video and for speed. Five of us will speak in turn. [next] [下一页]

**中** 下午好。我们是 SaMam 组，这是我们 AI3003 的期末答辩。SaMam 是一个基于 Mamba 的风格迁移模型；我们尝试复现它、归因它的差距、消融它的部件，并在视频和速度上测试它。我们五个人将依次发言。[next] [下一页]

<!-- src: paper/slides/src/m01.html -->

## 02 · Three questions (Speaker 1 · 0:27 · 63 words)

**EN** Three questions. [click] [点击] First, is the paper reproducible? Official weights on three image sets at two resolutions — R1, slides 6 to 10. [click] [点击] Second, does the model transfer? Temporal consistency on video and speed against resolution — R3, slides 16 to 21. [click] [点击] Third, what matters inside the model? Five ablations and the effective receptive field — R2, slides 11 to 15. Backup tables: appendix A1 to A16. [next] [下一页]

**中** 三个问题。[click] [点击] 第一，论文可复现吗？官方权重跑在三个图像集、两种分辨率上——R1，第 6 到 10 页。[click] [点击] 第二，模型可迁移吗？视频时序一致性和速度随分辨率的变化——R3，第 16 到 21 页。[click] [点击] 第三，模型内部什么起作用？五个消融加有效感受野——R2，第 11 到 15 页。备用表格：附录 A1 到 A16。[next] [下一页]

<!-- src: paper/slides/src/m02.html -->

## 03 · SaMam: Mamba for style transfer (Speaker 1 · 0:33 · 78 words)

**EN** SaMam replaces attention with Mamba, a state-space model, inside an encoder–decoder for style transfer. [click] [点击] This overview is redrawn from the paper and the official code. Content and style images are patch-embedded, pass through stacks of Mamba blocks, and the style is injected into the decoder. The red marks are the five points we ablate later: scan order, the LoE module, the style-aware normalisation SAIN, patch size, and the identity loss. Slides 12 to 15 come back to them. [next] [下一页]

**中** SaMam 在一个用于风格迁移的编码器–解码器里，用状态空间模型 Mamba 取代了注意力。[click] [点击] 这张总览图按论文和官方代码重绘。内容图和风格图先做 patch 嵌入，经过多层 Mamba 块，风格再注入解码器。红色标记是我们之后要消融的五个点：扫描顺序、LoE 模块、风格感知归一化 SAIN、patch 大小，以及 identity 损失。第 12 到 15 页会回到它们。[next] [下一页]

<!-- src: paper/paper_facts.md · paper/slides/assets/method_overview.svg -->

## 04 · Linear cost, global receptive field (Speaker 1 · 0:30 · 71 words)

**EN** Why Mamba? [click] [点击] Its cost grows linearly with the number of tokens, where attention grows quadratically, and each token still sees the whole image. [click] [点击] Images are serialised by a zigzag scan in four directions, so the sequence order is a design choice — that is ablation (a). [click] [点击] Style enters through three style-aware modules: S7, SAIN and SConv. One warning: the paper's hyper-parameters are not the official code's defaults; slide 10 shows the difference. [next] [下一页]

**中** 为什么用 Mamba？[click] [点击] 它的开销随 token 数线性增长，而注意力是平方增长，同时每个 token 仍然看到整张图。[click] [点击] 图像按四个方向的 zigzag 扫描序列化，所以序列顺序是一个设计选择——这就是消融 (a)。[click] [点击] 风格通过三个风格感知模块注入：S7、SAIN 和 SConv。一个警示：论文的超参数不是官方代码的默认值；第 10 页会给出差异。[next] [下一页]

<!-- src: paper/paper_facts.md -->

## 05 · Protocol: criteria fixed before results (Speaker 1 · 0:33 · 78 words)

**EN** Before any number existed we fixed the protocol. [click] [点击] Forty-four training and evaluation jobs ran on a single T4 GPU, about forty GPU-hours in total. [click] [点击] The image set is twenty content by forty style images, eight hundred pairs at 512 squared, scored with LPIPS, FID, ArtFID and CFSD. [click] [点击] The tolerances — 0.02 on LPIPS, 2.0 on FID, 3.0 on ArtFID — were committed in advance, so we could not move the goalposts afterwards. Speaker 2 takes over with the reproduction results. [next] [下一页]

**中** 在任何数字出现之前，我们先定下了协议。[click] [点击] 四十四个训练和评测作业跑在单张 T4 GPU 上，总计约四十 GPU 小时。[click] [点击] 图像集是二十张内容图乘四十张风格图，八百对，512 平方，用 LPIPS、FID、ArtFID 和 CFSD 打分。[click] [点击] 容差——LPIPS 0.02、FID 2.0、ArtFID 3.0——提前提交，事后不能再挪球门。第二位讲者接手复现结果。[next] [下一页]

<!-- src: orch/state.json · tools/gpu_hours.py · results/r1/gap_attribution.md -->

## 06 · 512²: official x8 does not reproduce (Speaker 2 · 0:32 · 74 words)

**EN** At 512 squared the official x8 weights do not reproduce Table 1. [click] [点击] LPIPS is 0.08 higher than the paper, four times our tolerance. [click] [点击] FID is 6 higher, three times the tolerance. [click] [点击] ArtFID is 10 higher, again more than three times. All three land outside the pre-registered band. The parameter count, 18.57 million, matches the paper's 18.50 million, so we are running a model of the right size; the gap must come from somewhere else. [next] [下一页]

**中** 在 512 平方下，官方 x8 权重复现不出 Table 1。[click] [点击] LPIPS 比论文高 0.08，是容差的四倍。[click] [点击] FID 高 6，是容差的三倍。[click] [点击] ArtFID 高 10，同样超过三倍。三项全部落在预注册的区间之外。参数量 1857 万与论文的 1850 万吻合，所以我们跑的是一个尺寸正确的模型；差距一定来自别处。[next] [下一页]

<!-- src: results/r1/metrics_table.md · paper/paper_facts.md · Appendix A1 -->

## 07 · At 256², all three within tolerance (Speaker 2 · 0:30 · 70 words)

**EN** Now the same weights with content, output and evaluation all at 256 squared. [click] [点击] LPIPS moves to within 0.001 of the paper. [click] [点击] FID within 1.25. [click] [点击] ArtFID within 1.76 — all three inside tolerance. But we are careful here. CFSD still does not match, and we found this setting after the fact, not before. So we call it a post-hoc protocol variant that needs the authors' confirmation — not the cause of the gap. [next] [下一页]

**中** 现在用同样的权重，内容、输出和评测全部在 256 平方。[click] [点击] LPIPS 与论文只差 0.001。[click] [点击] FID 差 1.25。[click] [点击] ArtFID 差 1.76——三项都在容差之内。但我们在这里很谨慎。CFSD 仍然不符，而且这个设置是事后找到的，不是事前。所以我们称它为需要作者确认的事后协议变体——而不是差距的原因。[next] [下一页]

<!-- src: results/r1/protocol_set_512.md · results/r1/variant_set_256.md · Appendix A3 -->

## 08 · Four candidates, ruled out one by one (Speaker 2 · 0:53 · 123 words)

**EN** Where could the gap come from? Four candidates, each tested. [video plays] [视频起播] The clip strikes them out in order. Candidate two, the FID reference pool: from forty to a thousand images, x8 kept the highest FID every time — ruled out. Candidate four, that the paper copied its baseline rows from StyleID: digit by digit, zero of eight cells match — ruled out. Candidate three, image set and protocol: at 512 squared it is out; only the 256 variant fits. Candidate one, that the released weights are not the paper's model: undecided, and under the 256 variant not even required. The yellow bar adds a clue: our ArtFID is above the paper for SaMam but below it for StyTR-squared — opposite signs, so no single offset explains both. [next] [下一页]

**中** 差距可能来自哪里？四个候选，逐个检验。[video plays] [视频起播] 短片按顺序把它们划掉。候选二，FID 参考池：从四十张到一千张，x8 每次都保持最高的 FID——排除。候选四，论文的基线行是否抄自 StyleID：逐位比对，八个单元格零个相同——排除。候选三，图像集与协议：512 平方下出局；只有 256 变体吻合。候选一，发布的权重不是论文的模型：未判定，而且在 256 变体下甚至不是必需的。黄条里的一条线索：我们的 ArtFID 在 SaMam 上高于论文，在 StyTR 平方上却低于论文——符号相反，所以没有任何单一偏移能同时解释两者。[next] [下一页]

<!-- src: results/r1/gap_attribution.md · paper/paper_facts.md · Appendix A2 -->

## 09 · Same protocol: wins LPIPS, not FID (Speaker 2 · 0:41 · 96 words)

**EN** Is the gap specific to SaMam? Three networks, same protocol, same GPU, same eight hundred images. [click ×3] [点击 ×3] On LPIPS SaMam is best: 0.468 against 0.534 for StyTR-squared and 0.615 for AdaIN. [click ×3] [点击 ×3] On FID it is not: 23.99 against 21.13 and 19.74. The paired LPIPS difference is minus 0.066, consistent across the eight hundred pairs. Our settled wording: SaMam wins LPIPS and is not better on FID and ArtFID — 'not better', not 'worse', because the differences are small and the FID reference set has only forty images. [click] [点击] The grid on the right: the three outputs side by side. [next] [下一页]

**中** 这个差距是 SaMam 特有的吗？三个网络，同一协议、同一 GPU、同样八百张图。[click ×3] [点击 ×3] 在 LPIPS 上 SaMam 最好：0.468，对 StyTR 平方的 0.534 和 AdaIN 的 0.615。[click ×3] [点击 ×3] 在 FID 上则不是：23.99，对 21.13 和 19.74。成对 LPIPS 差为负 0.066，在八百对上一致。我们定下的措辞：SaMam 赢 LPIPS，在 FID 和 ArtFID 上不占优——说“不占优”而不说“更差”，因为差别很小，而且 FID 参考集只有四十张图。[click] [点击] 右边的网格：三个网络的输出并排。[next] [下一页]

<!-- src: results/r1/baselines_512.md · results/r1/gap_attribution.md · Appendix A5 -->

## 10 · Released weights ≠ paper hyper-parameters (Speaker 2 · 0:28 · 66 words)

**EN** The checkpoints describe themselves. [click ×4] [点击 ×4] The paper trains for one million iterations; the x8 checkpoint stopped at two hundred thousand, x4 at four hundred thousand. Batch size, loss weights and patch size differ as well. [click] [点击] Of eight fields, two agree and six differ. The configuration difference is a fact; whether it explains the metric gap, we cannot decide. Speaker 3 continues with what happens inside the model. [next] [下一页]

**中** 检查点会自我描述。[click ×4] [点击 ×4] 论文训练一百万步；x8 检查点停在二十万步，x4 停在四十万步。批大小、损失权重和 patch 大小也不同。[click] [点击] 八个字段里，两个一致，六个不同。配置差异是事实；它是否解释了指标差距，我们无法判定。下面由第三位讲者继续讲模型内部发生了什么。[next] [下一页]

<!-- src: results/r3/REPORT_LAB.md · paper/paper_facts.md · Appendix A4 -->

## 11 · Effective receptive field: three shapes (Speaker 3 · 0:35 · 81 words)

**EN** The effective receptive field: the square around the output centre holding 99 percent of the input-gradient energy. [click] [点击] Three shapes appear. VGG, behind AdaIN, is a compact blob of 57 pixels at any input size. SaMam is a sharp peak with cross-shaped streaks along the four scan directions, reaching 491 to 505 pixels at 512 squared — global but sparse. StyTR-squared is a near-uniform floor, 507 to 509 pixels. We describe shape and scale only; we make no claim that shape causes quality. [next] [下一页]

**中** 有效感受野：以输出中心为中心、容纳 99% 输入梯度能量的正方形。[click] [点击] 出现三种形状。AdaIN 背后的 VGG 是一个 57 像素的紧凑团块，任何输入尺寸都一样。SaMam 是一个尖峰加沿四个扫描方向的十字形条纹，在 512 平方下达到 491 到 505 像素——全局但稀疏。StyTR 平方是接近均匀的底噪，507 到 509 像素。我们只描述形状和尺度；不主张形状决定质量。[next] [下一页]

<!-- src: mech/results.md · mech/figs/erf_cdf.svg · Appendix A6 -->

## 12 · (c) SAIN→IN: plain IN better on some metrics (Speaker 3 · 0:42 · 98 words)

**EN** Ablation (c) replaces the style-aware normalisation SAIN with plain instance norm: two thousand steps from scratch, three seeds. [click] [点击] Plain IN is better on LPIPS, SSIM and the VGG losses in all three seeds. [click] [点击] On FID and ArtFID we draw no conclusion; forty reference images are too noisy. [click] [点击] The pre-registered criterion asked for seven of eight metrics moving the same way; we got five of eight at 512 squared, six at 256. [click] [点击] So we report exactly that: plain IN is better on some metrics — not 'SAIN is harmful'. And two thousand steps is one percent of the official schedule. [next] [下一页]

**中** 消融 (c) 把风格感知归一化 SAIN 换成普通的 instance norm：从头两千步，三个 seed。[click] [点击] 普通 IN 在 LPIPS、SSIM 和 VGG 损失上三个 seed 全部更好。[click] [点击] 在 FID 和 ArtFID 上我们不下结论；四十张参考图噪声太大。[click] [点击] 预注册的判据要求八个指标里有七个同向变化；实际在 512 平方得到八中五，在 256 得到六。[click] [点击] 所以我们如实报告：普通 IN 在部分指标上更好——而不是“SAIN 有害”。而且两千步只是官方训练计划的百分之一。[next] [下一页]

<!-- src: results/r2/seed_pair3.md · Appendix A7 -->

## 13 · (e) No identity loss: training collapses (Speaker 3 · 0:42 · 98 words)

**EN** Ablation (e) removes the identity loss. [click] [点击] From scratch without it, the network collapses within a few hundred steps: output standard deviation ten to the minus four, a constant image, LPIPS 0.96. [click] [点击] Switched off after 500 or 1000 steps, it does not collapse back. [click] [点击] Fine-tuned from the official weights for five thousand steps without it: no collapse at any step, flat curves, output standard deviation 0.163 — one seed, one run, no extrapolation. [click] [点击] So the safe statement is: identity first breaks the symmetry and keeps training off the constant plateau. Why it collapses is an untested hypothesis, not a result. [next] [下一页]

**中** 消融 (e) 去掉 identity 损失。[click] [点击] 从头训练没有它，网络在几百步内塌缩：输出标准差十的负四次方，一张常数图，LPIPS 0.96。[click] [点击] 在 500 或 1000 步之后再关掉，它不会塌回去。[click] [点击] 从官方权重出发、不带它微调五千步：任一步都没有塌缩，曲线平坦，输出标准差 0.163——一个 seed、一次运行，不外推。[click] [点击] 所以稳妥的说法是：identity 首先打破对称，让训练离开常数平台。至于为什么会塌缩，是未经检验的假设，不是结果。[next] [下一页]

<!-- src: results/r2/abl_e_table.md · results/r2/abl_e3_table.md · results/r2/abl_e4_warm.md · Appendix A8 -->

## 14 · (a)(b): evaluation does not separate them (Speaker 3 · 0:34 · 79 words)

**EN** Ablations (a) and (b): raster scan instead of zigzag, and the LoE module removed. [click] [点击] The bars are the change against the same-seed baseline at 512 squared, in legend order; the grey band is the baseline's three-seed range. [click] [点击] For both ablations all three metric columns stay inside that band — the evaluation does not separate them from the baseline. This is a first read: one run each, two thousand steps. Within the seed range is not the same as 'no effect'. [next] [下一页]

**中** 消融 (a) 和 (b)：用 raster 扫描代替 zigzag，以及去掉 LoE 模块。[click] [点击] 条形是相对同 seed 基线在 512 平方下的变化，按图例顺序；灰带是基线的三 seed 极差。[click] [点击] 两个消融的三列指标都留在灰带之内——评测无法把它们和基线区分开。这是第一次读数：各一次运行，两千步。“在 seed 极差之内”不等于“没有影响”。[next] [下一页]

<!-- src: results/r2/abl_ab_eval.md · results/r2/abl_eval_bars.svg · Appendix A9 -->

## 15 · (b) LoE removed: training side differs (Speaker 3 · 0:34 · 79 words)

**EN** The training side tells a different story for (b). [click] [点击] Without LoE the content term ends thirteen percent lower than its same-seed baseline, 13.91 against 15.96, [click] [点击] and that difference is larger than the three-seed range of 1.20 — so the training side does differ. [click] [点击] The evaluation at 512 squared, however, stays within the seed range. [click] [点击] Ablation (d), patch size four instead of eight, keeps more content at three times the compute — a trend only. Speaker 4 moves to video and speed. [next] [下一页]

**中** 对 (b) 来说，训练侧讲的是另一个故事。[click] [点击] 去掉 LoE 后，内容项最终比同 seed 基线低百分之十三，13.91 对 15.96，[click] [点击] 而这个差值大于三 seed 极差 1.20——所以训练侧确实不同。[click] [点击] 然而 512 平方的评测仍在 seed 极差之内。[click] [点击] 消融 (d)，patch 大小从八改成四，保留更多内容、算力三倍——只作趋势。第四位讲者转到视频与速度。[next] [下一页]

<!-- src: results/r2/abl_b_train.md · results/r2/abl_d_table.md · Appendix A9 -->

## 16 · Video: lowest warping error (Speaker 4 · 0:49 · 114 words)

**EN** R3, transfer to video. Five DAVIS clips, thirty frames each, three styles, stylised frame by frame; we measured warping error — how much the stylised frames flicker relative to the motion. [click ×4] [点击 ×4] The input frames set the floor at 0.00086. SaMam reaches 0.0045, StyTR-squared 0.0067, AdaIN 0.0085. [click] [点击] SaMam has the lowest error in all fifteen cells. [click] [点击] Blending each frame with the flow-warped previous frame cuts the error about four times more, 4.3 to 4.7 on clip means. [click] [点击] SaMam's style loss is also the highest of the three, 1.12 against 0.83 and 0.93 — it stylises least, so the warping error has to be read with that. Styles also move the absolute values seven-fold: ranking and ratios only. [next] [下一页]

**中** R3，迁移到视频。五段 DAVIS 片段、每段三十帧、三种风格，逐帧风格化；我们测量 warping error——风格化帧相对运动的抖动程度。[click ×4] [点击 ×4] 输入帧把下限定在 0.00086。SaMam 是 0.0045，StyTR 平方 0.0067，AdaIN 0.0085。[click] [点击] SaMam 在全部十五个格子里误差最低。[click] [点击] 把每一帧与光流变形后的前一帧混合，可以让误差再降约四倍，按片段均值是 4.3 到 4.7 倍。[click] [点击] SaMam 的 style loss 也是三家里最高的，1.12 对 0.83 和 0.93——它风格化最弱，所以 warping error 要和这一点一起读。风格本身还会把绝对值改变七倍：只主张排序和比值。[next] [下一页]

<!-- src: results/r3/REPORT_LAB.md §1 · Appendix A10 -->

## 17 · Efficiency: near-linear in pixels (Speaker 4 · 0:31 · 72 words)

**EN** Speed against resolution: content branch on the T4, batch one. [click] [点击] On a log-log plot SaMam's latency grows with a slope of 0.89, then 0.73, against pixel count — below one, so near-linear; AdaIN sits at exactly 1.00. [click] [点击] StyTR-squared runs out of memory at 1024 squared; [click] [点击] SaMam still runs at 2048 squared. [click] [点击] The dashed line matters for anyone who reruns this: without the Mamba CUDA kernel, the pure PyTorch path is thirty-four times slower. [next] [下一页]

**中** 速度随分辨率：T4 上的内容分支，批大小一。[click] [点击] 在双对数图上，SaMam 的时延随像素数增长的斜率是 0.89、然后 0.73——小于一，所以接近线性；AdaIN 恰好是 1.00。[click] [点击] StyTR 平方在 1024 平方时显存溢出；[click] [点击] SaMam 在 2048 平方仍能跑。[click] [点击] 虚线对任何要复跑的人都重要：没有 Mamba 的 CUDA 内核，纯 PyTorch 路径慢三十四倍。[next] [下一页]

<!-- src: results/r3/REPORT.md · results/r3/REPORT_LAB.md §2 · Appendix A11 -->

## 18 · Latency ratio: ordering holds, ratio does not (Speaker 4 · 0:30 · 71 words)

**EN** Does the paper's speed claim hold? [click ×2] [点击 ×2] The ordering does: SaMam is faster than StyTR-squared. The ratio does not: 0.229 on our GPU against 0.088 in the paper. [click] [点击] The full pipeline at 512 squared takes 108 to 111 milliseconds, AdaIN-level. [click] [点击] Parameters match the paper; MACs do not, under any counting convention we tried. [click] [点击] At 4032 by 3024, SaMam takes 4.7 seconds; StyTR-squared does not fit in memory. Different hardware — same-GPU ratios only. [next] [下一页]

**中** 论文的速度主张成立吗？[click ×2] [点击 ×2] 排序成立：SaMam 比 StyTR 平方快。比值不成立：我们的 GPU 上是 0.229，论文是 0.088。[click] [点击] 512 平方的完整流水线耗时 108 到 111 毫秒，与 AdaIN 同级。[click] [点击] 参数量与论文吻合；MACs 在我们试过的任何计数口径下都不吻合。[click] [点击] 在 4032 乘 3024 下，SaMam 用 4.7 秒；StyTR 平方放不进显存。硬件不同——只比同一 GPU 上的比值。[next] [下一页]

<!-- src: results/r3/REPORT.md · results/r3/REPORT_LAB.md §2 · Appendix A11 -->

## 19 · Demo · typical clip (Speaker 4 · 0:29 · 68 words)

**EN** [video plays] [视频起播] A typical cell: the DAVIS dog clip in the Naive Art Primitivism style. Left to right: the input frames, SaMam, SaMam with flow blend, StyTR-squared and AdaIN, all looping over the same nine seconds; each tile carries its own warping error. Watch the texture on the dog: SaMam holds it between frames, AdaIN flickers. The numbers under the video: SaMam 0.0076, with blend 0.0017, StyTR-squared 0.0125, AdaIN 0.0205. [next] [下一页]

**中** [video plays] [视频起播] 一个典型格子：DAVIS 的 dog 片段，Naive Art Primitivism 风格。从左到右：输入帧、SaMam、SaMam 加光流混合、StyTR 平方和 AdaIN，都在同样的九秒里循环；每块瓦片带着自己的 warping error。看狗身上的纹理：SaMam 在帧间保持住，AdaIN 会抖动。视频下方的数字：SaMam 0.0076，加混合 0.0017，StyTR 平方 0.0125，AdaIN 0.0205。[next] [下一页]

<!-- src: results/r3/video_demo/README.md · results/r3/REPORT_LAB.md §1 -->

## 20 · Demo · exception clip (Speaker 4 · 0:38 · 89 words)

**EN** [video plays] [视频起播] The one exception among fifteen cells: cows in Rococo, the only cell where StyTR-squared flickers more than AdaIN, 0.0025 against 0.0015. Look at SaMam's two tiles: the photo's structure is kept, only the tone changes — its style loss is the worst of the three, 1.21 against 1.05 and 1.13. Top-left, a face fragment from the style portrait sits still in all thirty frames. So SaMam's 0.0004, below the input's 0.0006, is partly bought with less stylisation: ranking only, read with the style loss. The next page follows that face. [next] [下一页]

**中** [video plays] [视频起播] 十五个格子里唯一的例外：cows 片段、Rococo 风格，也是唯一一个 StyTR 平方比 AdaIN 抖得更厉害的格子，0.0025 对 0.0015。看 SaMam 的两块瓦片：照片的结构原样保留，只改了色调——它的 style loss 是三家里最差的，1.21 对 1.05 和 1.13。左上角有一块来自风格画的人脸碎片，三十帧里一动不动。所以 SaMam 的 0.0004 低于输入帧自身的 0.0006，有一部分是用更少的风格化换来的：我们只主张排序，并且要和 style loss 一起读。下一页追踪这张脸。[next] [下一页]

<!-- src: results/r3/video_demo/README.md · results/r3/REPORT_LAB.md §1 · results/r3/video_leakage.md §1 §3 §8 -->

## 21 · The static face is a scan-start artefact (Speaker 4 · 0:40 · 97 words)

**EN** [click] [点击] Same clip and style, on CPU. Where does the face come from? Not from the painting: the decoder sees only a 576-number style code. SaMam scans along four snake paths; one starts at the bottom-left and climbs the left column with no history. Pad the left side by 64 pixels and the face sits in the padding, nine of nine. Move that scan's start to the right column or to the middle, and the face moves with it: six and seven of nine. Faces over flat sand or grass remain. Speaker 5 closes with process and conclusions. [next] [下一页]

**中** [click] [点击] 同一段片段、同一种风格，在 CPU 上。这张脸从哪来？不是从画里：解码器只看到一个 576 个数的风格码。SaMam 沿四条蛇形路径扫描，其中一条从左下角出发、沿左列向上，起点没有任何历史。给左侧补 64 像素，人脸就落在补边里，九例全中。把这条扫描的起点挪到右列或挪到中间，人脸跟着挪：九例中六例和七例。铺在平坦沙地或草地上的人脸仍在。最后由第五位讲者讲流程与结论。[next] [下一页]

<!-- src: paper/slides/src/m21.html · research/cpu_leakage/RESULTS_scan_boundary.md @ce7ff99 (style code 64x3x3 = 576 from upstream GlobalStyleEncoder; o4 start bottom-left up the left column; P2 9/9; addendum 6/9 for swap34 / rev4; s05 / s06 region-wide faces) · research/cpu_leakage/RESULTS_scan_layer.md @751599d (roll4: face at the middle column in 7/9) -->

## 22 · Pre-registered criteria, audit trail, root causes (Speaker 5 · 0:42 · 98 words)

**EN** How we worked. [click] [点击] About forty GPU-hours on one T4, forty-four jobs. [click] [点击] Every criterion was committed before the results; when ablation (c) missed its seven-of-eight bar, we downgraded the claim instead of re-cutting the criterion. [click] [点击] A job scheduler with a single writer and idempotent write-back queued the jobs; every raw summary went into git. [click] [点击] Two jobs failed for one root cause: an upstream import sets CUDA_VISIBLE_DEVICES at import time, so the newer PyTorch saw zero GPUs; the fix is a hard GPU assertion before loading. Every number traces from slide to results file to raw summary to job log. [next] [下一页]

**中** 我们是怎么做的。[click] [点击] 单张 T4 上约四十 GPU 小时，四十四个作业。[click] [点击] 每条判据都在结果之前提交；当消融 (c) 没达到八中七的门槛时，我们降级了主张，而不是重切判据。[click] [点击] 一个单写者、幂等回写的作业调度器排队运行作业；每个原始 summary 都进了 git。[click] [点击] 两个作业因同一个根因失败：一个上游 import 在导入时设置了 CUDA_VISIBLE_DEVICES，较新的 PyTorch 因此看到零张 GPU；修法是在加载前硬性断言 GPU。每个数字都能从页面追到结果文件、原始 summary、作业日志。[next] [下一页]

<!-- src: orch/state.json · tools/gpu_hours.py · results/*/raw/ · Appendix A12–A13 -->

## 23 · Limitations (Speaker 5 · 0:39 · 91 words)

**EN** Our limitations, honestly. [click] [点击] All ablations ran two thousand steps, one percent of the official schedule, three seeds for (c) and one for the rest. [click] [点击] The 256 variant was found post hoc, and candidate one stays undecided. [click] [点击] FID uses forty reference images, and every timing comes from one T4. The grid shows what one percent looks like: the official x8 output next to our 6675-step and 2000-step models at 512 squared, [click] [点击] at 256, [click] [点击] and at 1024. The short retraining shows the pipeline runs end to end; it is not a reproduction attempt. [next] [下一页]

**中** 坦白说我们的局限。[click] [点击] 所有消融都只跑两千步，官方计划的百分之一，(c) 三个 seed，其余一个。[click] [点击] 256 变体是事后找到的，候选一仍未判定。[click] [点击] FID 只用四十张参考图，所有时间都来自一张 T4。网格展示“百分之一”长什么样：官方 x8 的输出，旁边是我们 6675 步和 2000 步的模型，在 512 平方，[click] [点击] 在 256，[click] [点击] 在 1024。短程重训只说明流水线能端到端跑通；它不是一次复现尝试。[next] [下一页]

<!-- src: results/r2/seed_pair3.md · results/r3/REPORT_LAB.md §3 · Appendix A14 -->

## 24 · Three answers (Speaker 5 · 0:46 · 108 words)

**EN** Three answers. [click] [点击] Reproducible? Not at 512 squared: all three metrics fall outside tolerance with the official weights. At 256 squared they fit, as a post-hoc variant awaiting the authors' confirmation. Under the same protocol SaMam wins LPIPS only. [click] [点击] What matters inside? Partly. Plain instance norm is partly better than SAIN at one percent of training; the identity loss prevents the collapse we observed. [click] [点击] Does it transfer? Ranking only. SaMam has the lowest warping error on video while stylising least, and the speed ordering holds, but the latency ratio is 0.23 on our GPU, not 0.088. Thank you — questions are welcome; the appendix holds every table behind these numbers.

**中** 三个回答。[click] [点击] 可复现吗？在 512 平方不行：用官方权重，三项指标全部落在容差之外。在 256 平方吻合，作为一个等待作者确认的事后变体。同一协议下 SaMam 只赢 LPIPS。[click] [点击] 内部什么起作用？部分成立。在百分之一的训练量下，普通 instance norm 部分优于 SAIN；identity 损失防止了我们观察到的塌缩。[click] [点击] 可迁移吗？只有排序。SaMam 在视频上 warping error 最低，但风格化也最弱；速度排序成立，但时延比值在我们的 GPU 上是 0.23，不是 0.088。谢谢——欢迎提问；附录里有这些数字背后的每一张表。

<!-- src: results/r1/*.md · results/r2/seed_pair3.md · results/r3/REPORT_LAB.md · paper Table 1 -->
