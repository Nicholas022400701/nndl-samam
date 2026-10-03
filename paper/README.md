# paper/ · 论文与文献（agent D 产出，2026-09-27；2026-09-28 填入 GitHub 上已有的数字）

## 状态：**本机 Tectonic（XeTeX）已编译**——progress 11 页（Overfull 0、错误 0、缺图 0；协调者对 progress.pdf 的三点已修）；final 12 页、第 12 页约 96%（AF3，2026-09-30 合并 2c258fe 后；Overfull 0、错误 0、缺图 0、孤行未复扫；fig:attrib 已换 A 的 0.75 宽紧凑版）；PDF 在 `build/`（不进仓）；数字已按 GitHub main 填入；去平台化完成（两份 tex 与本 README 的平台名计数 = 0，含注释；`refs.bib` 保留 Painter by Numbers 竞赛页 URL，协调者已确认）

- 2026-09-28：`progress/main.tex`（Week 9 进度报告）与 `final/main.tex` 里凡是 GitHub 上已有的数字都已填入。**每个数字旁有 `% src:` 注释**，写明仓库文件路径与读取时的 commit（`@2deadc3` = `2deadc3e27fbdfa8a35d735ae854b6468ae27c70`，2026-09-28T16:17:45Z；`app/NOTES.md` 用 `@ba54c85`）。没跑出的数仍是 `\todo{}`，占位文字写明将产出它的 run（`lab-*`，预计 09-29）。
- 新宏 `\caveat{}`（橙色无衬线）：从作战室 §8 / results 文件**原句照搬**的限定语（"效率/视频全是 x8、必须标版本"、参数量/MACs 口径差的固定措辞（协调者 09-28 修正：不再写"Table 1 = x4"）、图源不同、FID 800 vs 40 张、seed 成对结论降级措辞、identity 项措辞、"2000 步 = 官方 1%"）。写正文时翻译成英文即可，不得删、不得软化。
- 2026-09-30（天才，区梓灏"检查其他所有页的排版"）：新增 `slides/tools/audit_layout.js`（41 页逐页量几何：越界、被裁文字、图框溢出、文字框重叠、正文底与 NOTE/来源行的间距、缺图、标题行数）+ 全页 shot.js 复看。结果：越界 0、被裁 0；真问题 3 处并已修（`tools/fix_layout_20260930.py`）：第 16 页两块 KPI 距 NOTE 线仅 8 px、风格损失行贴线（KPI 间距 40→24、内边距 30→24）；A11 左栏（表 + Ratio 框）压进 NOTE 页脚 26 px（表行高 1.12、框上距 16→12、行高 1.3，现留约 30 px）；第 23 页贴纸下说明文字折行错位（说明文字单独一行）。顺带修正 A15 页脚残留的 "1914 words = 13:40" → "2007 words = 14:20"（第 21 页那一步漏改）。未动：正文顶置、NOTE 在底的页面中间留白 230–400 px（主页 2、5、6、7、10、12、13、15、22、24；附录 A3–A6、A12–A14）——区梓灏 09-30 定："不用动"，留白保留；第 1、4 页的视频后备图各被裁 40 / 10 px（只在视频加载失败时可见，未动）；A8 的曲线图 `height:auto` 与视频页需真机资产才能量。
- 2026-10-03（天才，区梓灏"对 / 改 / 合"）：**研究分支并入 main（PR #2，merge ce7ff99）**——`research/cpu_leakage/RESULTS_scan_boundary.md`（预注册 7fb77bb 在前）：只补左侧 64 px，9/9 人脸例的碎片整体进补边；风格图翻转不动它；AdaIN 同 29 例无边缘偏好（带/内 0.95 vs 1.90）；补记：把 SSM 第 4 条蛇形扫描（左下起、沿左列向上）的起点挪到右列，人脸 6/9 例挪到右缘，对照扫描不挪；10-03 以 2× 复看后把 RESULTS 补记里"清空左缘"改为"锐利人脸离开左缘，cows / rhino 留淡影"。**第 21 页改写为机制页**（`slides/src/m21.html`，"The static face is a scan-start artefact"，图 `slides/assets/scan_start_face.svg`：四条扫描示意 + cows × Rococo 原图 / 补左 / 起点右移后左右边缘；NOTE "Pad left: 9/9 move · scan start moved: 6/9 follow · s05, s06 region faces stay"；脚本 `tools/rewrite_slide21_20261003.py`）；SCRIPT.md §21 93 词（0:40），全稿 2006 词 ≈ 14:20；A16、final、progress 未动。环境与预注册的偏差（torch 2.14.1+cu130、wikiart 重取风格图、HF 来源 AdaIN 解码器、两处设错的阈值）写在 RESULTS 末节。
- 2026-09-30（天才，区梓灏"合并"+"动"）：**PR #1 已合并到 main（merge 2c258fe）**——`final/main.tex` = AF3（一段式边界语境补记：摘要 / RQ3 / §3.5 / §4.3 / 结论 / future work / 贡献 todo；每个数字带 `% src: research/cpu_leakage/… @f37b0ec`），`refs.bib` 加 `lim2017edsr`（EDSR §4.3 几何自集成 = 先例），脚本 `tools/add_boundary_paragraph_20260930.py`；本机 Tectonic：12 页、第 12 页 96.4%、Overfull 0、错误 0（PDF sha256 e35050d1…，仍不进仓，`paper/build/` 复核包未重做）。**答辩 deck 加第 21 页**（`slides/src/m21.html`，Speaker 4，R3，"The static face follows the image boundary"：2×3 面板图 `slides/assets/boundary_transfer_failure.svg`，取自 CPU 研究复核包的 views-raw / transfer-and-failure 两图，黄框手绘；NOTE 行 = 预注册规则 · 风格代价中位数 +1.29%（24 新风格）· s05/s06 失败；页面文字压到 25 词）+ 附录 A16（配对变化表 + 4 个失败样例的 2×4 条带 `slides/assets/boundary_failures.svg`（复核包 heldout-gallery-2：s05 rhino / soccerball、s06 horsejump-high / lady-running，上排原输出、下排修补后，黄框手绘）+ 一行 NOTE，诊断 / 范围说明进 notes）；旧 21–23 顺延为 22–24，页码引用（m02、m20 备注、99-tail、a12–a15、README）已改；`script/SCRIPT.md` 加 §21（94 词），全稿 2007 词 ≈ 14:20（140 wpm），deck 计划时长 14:20（Speaker 4 = 16–21 = 3:40），仍在 12–15 分钟窗内；脚本 `tools/add_boundary_slide_20260930.py`（可从 2c258fe 状态复现；`--bundle` 指向复核包时重建 SVG）；本机 build.py / check_cjk.py（0 CJK）/ shot.js（第 21 页 25 词、A16 表 6×5）通过。研究记录仍在分支 `research/cpu-leakage-20260930`（`research/cpu_leakage/REPORT.md @f37b0ec`，未并入 main）。未做：贡献表填写、幻灯片演练、`paper/build/` 复核包。
- 2026-09-29（区梓灏经协调者 02:1xZ）：**AI 率要求解除，正文由 D 写**（降 AI 率由区梓灏自行处理）；每段的数字仍带 `% src`；只写作战室 §7/§8 已定的结论，`\caveat{}` 限定语原句带入、不弱化；只引 `refs.bib` 已核文献。顺序：先 `progress/main.tex`（Week 9），再 `final/main.tex`（9–12 页）。方法图由 A 自绘 SVG、消融总览图由 B 画（图清单 2026-09-29 直发 A/B）；答辩幻灯片由 agent F 做（`paper/slides/`，读本目录的 tex）。
- 2026-09-29（D，压缩 + 去平台化，区梓灏经协调者 03:4xZ–04:0xZ）：**算力/预算一律不提平台名**——两份 tex 的正文、图注、表注、附录、README 里不再出现平台名 / "kernel"（指作业时）/ 账号 / 配额 / 周时限；作业称 run / job，调度器称 job scheduler；算力句统一为 "All experiments ran on a single NVIDIA T4 (16 GB): 44 GPU jobs (40 completed, 2 time-boxed, 2 failed), ≈40 GPU-hours in total."（`orch/state.json` @0b699e3 全部 gpu:true 作业 wallH 之和 40.147 h，脚本 `tools/gpu_hours.py`；% src 里保留 slug，不写账号名）。参考文献键（原名含平台名）改名 `painterbynumbers`（条目内容不变，数据集出处仍是 Painter by Numbers 竞赛页）。**progress 压缩到 ≈9 页**（估算器）：tab:pool / tab:styleid / tab:protocol / tab:e3 / tab:size 及对应段落移出（数字归入一句话并指向 `results/` 文件与期末报告），四张消融曲线图换成 B 的总览图 `fig:ablall`（`r2_loss_curves.pdf`），fig:curves / fig:erf / fig:eff 移出，消融表只留 512² 行；限定语原句一字未动，被合并段落的 `% src` / `% caveat verbatim` 注释全部留在吸收它的段落之后（脚本 `tools/condense_progress*.py`）。
- 2026-09-29（D，阶段 4：版面 + 页数 + 本机编译，协调者 05:2xZ）：Actions 阻塞（账号级）→ **以共享机 Tectonic 编译为准**，PDF 落 `build/`；两份 tex 改单栏紧凑版（`tools/layout_compact.py`、`layout_compact2.py`、`fix_titleblock.py`：10 pt / 2 cm / 图注 small / 表 footnotesize / 参文 footnotesize；作者块两条 \todo 合并进 `\date` 的 parbox，消掉 464 pt Overfull）。progress 11 页（`tools/condense_progress5.py`：三表 resizebox、图宽）。final 12 页、末页约 45%（`tools/condense_final5.py`+`_texts.py`、`condense_final6.py`、`condense_final7.py`、`condense_final8.py`：3.7 并入 3.2、附录 A 移出、4.5 改段落、fig:video / fig:curves / fig:speed / fig:qual 删除并留指针、fig:attrib 0.6、fig:erf / fig:videoframes 0.5、消融表短列名去 resizebox、tab:size 图注英文化、2.3+2.4 合并）。两份 Overfull 0、错误 0、缺图 0、平台名 0；每处删改在 tex 注释里有记录与回滚点（git 14456b5 / 18df9cd）。后续同日：progress 第 6 页 Table 3 下孤行修好（前段缩短 ≈40 字符，6532548）；`tools/paper_build_report.py` 加孤行启发式扫描列（短于 60 字符、以 . 结尾、前一行空、无双空格），每次编译后固定跑；final fig:attrib 换紧凑版 0.75 宽（`tools/swap_attrib_compact.py`），并加 `\bibpreamble{\interlinepenalty=10000}` 禁止参考条目跨页断行（扫描曾报 [27] 1+1 行跨 11/12 页）——final 仍 12 页、末页约 55%、孤行 0。 08:5xZ final 解冻一处（协调者，区梓灏看演示视频发现）：视频段加一句 cows×Rococo 单元 SaMam 帧左上角固定位置的风格画人脸碎片（C 核实 `results/r3/video_leakage.md` @028f10f：cows 30/30 帧、另四个 Rococo 序列 7 帧抽样 6/3/4/0、StyTR²/AdaIN 无；不写机制），Threats 加半句“warping error rewards weak stylisation”；`tools/add_video_leak.py`；仍 12 页、Overfull 0、孤行 0（首版多一行曾把效率段末行挤到第 9 页浮动体下，缩短一行后消失）。
- 2026-09-29（D，final 压缩，协调者 03:5xZ 页数决定 + 04:1xZ 两点）：`final/main.tex` Intro / Related / 结论 / 视频 / ERF 段压缩（33 条引用全保留）；`tab:ablation-config`（映射并入 RQ2 设计段；paper_facts §8：(d)–(e″) 均不在论文 Table 2）与 `fig:eff` 移出；附录 B/C 删除，正文改指 `results/r2/*.md`、`results/r3/REPORT_LAB.md`，其 % src / % caveat 注释接在正文短版段后（(d)(e) 段补回 "downgrade, reported as such" 句）；附录 A 压缩（归因链图 0.85，Candidate 1 改指正文）；fig:curves / fig:erf 0.7；tab:size 图注的 4 条 \caveat 全保留（progress 已指向此处）。注释里的平台痕迹同扫（"GPU quota"→"GPU hours"、"kernel 时间戳"→"run"、"新号/墙钟" 删；JSON 真键 evalInKernel / sameAccount 不改）；两份 tex 作者行加 `\todo`（五人拼音与姓名顺序交区梓灏确认）。估算器 `tools/estimate_pages.py`（偏密）：正文+参文+贡献表 ≈10.8 页、附录 A ≈2.3 页——须实际 XeLaTeX 编译核对；若超，下一刀候选见 final 文件头。脚本 `tools/condense_final.py`、`condense_final2/3/4.py`、`condense_final_texts.py`。可回滚项（git 2fe455e 有旧版）：tab:ablation-config、fig:eff、附录 B/C。
- 2026-09-29（D，阶段 2 完成）：`final/main.tex` **全文正文已写**（a–h 八节段落化，约 7.8k 词正文 + 1.2k 词附录；估算器 `tools/estimate_pages.py`（HTML 近似排版，偏密）给正文 ≈13 页、附录 ≈6 页，真实 XeLaTeX 可能再多 5–10%——超出 9–12 页预算，可砍清单见文件头，由区梓灏定）。R1 归因四候选的详细证据、R2 (a)(b) 与 (d)–(e″) 的全部数字、R4 效率四点的细节移入附录 A/B/C，正文留短版结论且限定语一字不少；附录 A 放 A 的归因链图 `fig:attrib`；新增 `fig:videoframes`（C 的 `poster_typical_dog_grid.svg`，五流真帧 + warping error）；消融结果表改为 512² 行：基线三 seed + (a)(b)(c) 评测行（Δ 参照 = 同 seed 基线 s0，与 B 的 `abl_ab_eval.md` @594c340 和重画的 `abl_eval_bars.svg` @1286835 同定义）+ (d)(e) + (e′)(e″) 仅曲线行；`tab:repro` 的 x4 用时改为 lab-lynx-01 的 full\_512 400.8 ms（‡ 注）。剩余 `\todo` 7 处全部是区梓灏要定的事项（标题、学号/单位、日期、仓库 URL、贡献表分工）。`check_tex.py` ALL OK。
- 2026-09-29（D，阶段 1 完成）：`progress/main.tex` **全文正文已写**（六节全部段落化；消融表新增 (a) 光栅 / (b) 去 LoE 两行 ×2 分辩率 + (e″) 行，来源 `results/r2/abl_ab_eval.md` @594c340、`abl_a_train.md` / `abl_e4_warm.md` @e0ead90；RQ1 归因段并入 lab-quartz-06 三问读数 `results/r1/variant_set_256.md` @cca2148；图源改用 B 的英文重导 `*_en.svg` @42b86b4，新增 `fig:abla`）。`\todo` 11 处（作者信息 / 日期 / 标题 / 计划表 owner；方法图 todo 已随 A 的 `method_overview.svg` @25d759a 去掉）。下一步：`final/main.tex` 正文（阶段 2）。

**参考编译 = 共享机上的 Tectonic 0.17（XeTeX 引擎，`/data/tools_bin/tectonic`，D 2026-09-29 安装；宏包已缓存）**：`cd paper/final && tectonic -X compile --keep-logs main.tex`（progress 同理，15–40 s），编译后把 PDF 拷到 `build/{progress,final}.pdf` 并用 `python3 tools/paper_build_report.py --docs progress final --build paper/build --limit 12 --engine "Tectonic 0.17 (XeTeX)"` 重写 `build/BUILD.md`（PDF 与 BUILD.md 不进仓：MCP 推不了二进制；协调者 05:2xZ 决定以本机编译为准）。本目录的 `.tex` 另有程序检查（`verify/check_tex.py`：括号配对、`\begin/\end` 配对、`\cite` 键全在 `refs.bib`、`\ref` 标签全有定义、bib 字段齐全、无制表符等控制字符）。**GitHub Actions 版编译目前阻塞**（run 36524278597 与只 echo 的诊断 workflow 均 2–4 s 失败、runner\_id 0、日志 404 → 账号级问题，区梓灏处理；workflow 保留不动，修好后 `actions_run_trigger` 重跑）：`.github/workflows/paper.yml`（push 到 `paper/**` 自动触发，或 Actions 页手动触发；短作业约 10 min）在 `texlive/texlive` 容器里装 `librsvg2-bin` + `fonts-noto-cjk`，跑 `figs/convert_svgs.sh`（rsvg-convert 矢量转换）、`verify/check_tex.py`、`tools/check_fig_cjk.py`（MAP 里每个图源的 CJK 字符数必须为 0），再用 XeLaTeX 编译两份报告，`tools/paper_build_report.py` 把页数 / Overfull / LaTeX 错误 / `\todo` 数 / 缺图数写进 `build/BUILD.md` 与作业摘要；两份 PDF 由 bot（paper-build-bot）提交到 `build/progress.pdf`、`build/final.pdf`（提交信息带 `[skip ci]`，不会再触发自己）并作为 artifact `paper-pdfs` 上传（含 `main.log`）。任一文档超过 12 页、有 LaTeX 错误、PDF 里有红色缺图框、图源含中文或静态检查报错，作业标红。本地/Overleaf 也可用 **XeLaTeX** 编译（作者名是中文，靠 `xeCJK`；pdfLaTeX 会报错）：

```bash
cd paper/final   # 或 paper/progress
latexmk -xelatex -bibtex main.tex
# 或手动四步
xelatex main && bibtex main && xelatex main && xelatex main
```

Overleaf：Compiler 选 XeLaTeX；`refs.bib` 在上一级目录，要么整个 `paper/` 上传保持相对路径，要么把 `\bibliography{../refs}` 改成 `\bibliography{refs}` 并把文件拷进同一目录。CJK 字体默认 `Noto Serif CJK SC`，没有就改成 `FandolSong-Regular.otf`（TeX Live 自带）或 Windows 的 `SimSun`。

## 文件

| 文件 | 内容 |
| --- | --- |
| `paper_facts.md` | SaMam 论文事实表，每条带页码：数据集与测试协议、指标定义、Table 1 全部 15 列、Table 2 组件消融、补充材料 Table III 容量消融、效率条件、训练细节、组件定义、**论文 vs 代码 5 处不一致**。A/B/C 对齐协议的依据。 |
| `refs.bib` | 33 条参考文献，每条上方注释写明 2026-09-27 用什么一手记录核实（arXiv 摘要页 / Crossref DOI / PMLR / NeurIPS / CVF 页 / 数据集竞赛页）。核不到的没写。 |
| `lit_notes.md` | 每篇一句话「对本文有什么用」+ 核法 + 链接；末尾列出未收录与有保留的条目（含 CVF/IEEE 页码差）。 |
| `progress/main.tex` | Week 9 进度报告（**正文已写并压缩，Tectonic 真页数 11、Overfull 0**，D 2026-09-29；05:2xZ 三点已修：fig:video 删、tab:abl 去 resizebox 用自然宽 footnotesize、Risks and fall-backs 改 \paragraph 且 tab:plan [H] 紧随其后；fig:ablall 整宽；详细表 tab:pool / styleid / protocol / e3 / size 与四张曲线图已移出、数字见段落与 `results/`；(a)(b) 评测句的 Δ 参照 = 同 seed 基线 s0，与 B 的 `abl_ab_eval.md` @594c340 / 重画 `abl_eval_bars.svg` @1286835 一致；a–f 六节全部为段落，原条目式提示已并入正文；限定语译成英文带入正文、中文原句留在各段末的 `% caveat verbatim:` 注释里；正文约 8.4k 词 + 13 表 9 图，页数偏长——如需精简由 区梓灏 定）：课程要求的 a–f 六节；复现表（论文 vs 官方 x8/x4 @256²/512²；StyTR²/AdaIN 两行 + 同 session 的 x8 锚行已由 lab-quartz-02 填，512² only；FID 排序 vs 参考池规模表 `tab:pool` 已由 lab-quartz-03 填：四网 × N_r 40/200/1000 首/未用参考 + 参数 + 前向时间；FID 样本量敏感性数字已由 lab-quartz-01 填；StyleID 公开 20×40 图源上的四网表 `tab:styleid`（含论文两行、StyleID 自表 StyTR² 行、图源效应 Δ 行）已由 lab-quartz-04 填；表 `tab:protocol`（发布权重 × 上游默认协议 A / 256² 变体 B，两种 FID 参考，预注册读数 protocol_detail_holds）已由 lab-quartz-05 填）、短程训练 vs 官方表、消融表（基线/(c) 三 seed 含 seed 2、(d)、(e)、(e′)）、(e′) 三运行表 `tab:e3`、ERF 表、视频表（已换成 lab-tern-03 的 7 流 + 输入帧，含 CFSD/FID/ArtFID；首轮 run st-r3-video-01 只作排序稳定性核对）、效率表（x4/x8 lab-lynx-01 行已填）+ 新表 `tab:size`（参数量/MACs/延迟 vs 论文行，lab-lynx-01）、演示要点（lab-tern-02，官方 vs 短程 ckpt）；"与论文协议的差异"小节；7 个图占位；Week 10–14 计划表（含第二账号 job id）。 |
| `final/main.tex` | Week 14 期末报告（**正文已写并压缩到 12 页（末页约 55%，≈11.5）**，D 2026-09-29 阶段 4：附录 A 整体移出（证据 = `results/r1/gap_attribution.md`，归因链图 fig:attrib 进 4.1——自 05:5xZ 起为 A 的紧凑版 `r1_attribution_chain_compact.svg` 0.75 宽（全版 0.6 宽约 5 pt 不可读，图注点名全版），五候选各一句读数+状态）；原 3.7 并入 3.2、4.5 改为段落 Threats to validity；图只留方法图 0.8 / 归因链（紧凑版）0.75 / ERF 0.5 / 视频帧 0.5——fig:video 与 fig:curves 因缩到不可读而删、fig:speed 与 fig:qual 因页数而删，均留图源指针与注释记录；消融表短列名、不用 resizebox；tab:size 图注英文化、C 的中文 \caveat 原句进注释；2.3+2.4 合并；四句必有的 R2 限定句原样。此前：a–h 八节段落化；R2 消融细节 / R4 效率细节不再设附录、正文改指 `results/r2/*.md`、`results/r3/REPORT_LAB.md`，其 `% src` / `% caveat verbatim` 注释接在正文短版段后；消融配置表并入 RQ2 设计段（论文 Table 2 字母映射），`fig:eff` 移出（数字在 tab:eff、曲线见 fig:speed）；正文留短版；限定语译成英文带入正文、中文原句留在各段末的 `% caveat verbatim` 注释；论文数字只出现在 `\pv{}`）。原骨架说明保留如下——骨架（结构未动，同一批数字已填）：课程要求的 a–h 八节；方法图占位、复现表、消融结果表（A/G/P/I 已填，C 只有训练曲线（lab-maple-02，评测待 lab-maple-03），B 待 lab-maple-01）、视频时序一致性表（lab-tern-03）、效率表（x4/x8 lab-lynx-01 行已填）+ `tab:size`（表注含 lab-lynx-02 两份官方 ckpt 的训练计数器读数）、演示图 `fig:qual` 指向 lab-tern-02 网格、"与原论文协议差异"小节（lab-quartz-03 / quartz-01 只写一句数字 + 限定语，四网参考池表只放在 progress；lab-quartz-04 一句判据读数 + 归因原句 caveat；lab-quartz-05 一句结果 + A 的读法与八条限定语原句 caveat、候选 (1) 改“未判定、非必需”、(3b) 改“按预注册成立（限 256² 变体与三列）”，表只放 progress）、数据集与代码节、成员贡献表（人数未定，未动）。 |
| `presentation_outline.md` | 12–15 分钟讲稿线，5 块每块 ≥2 分钟，每张幻灯一句话，附提问预案。 |
| `verify/fetch_meta.py` | 文献核实脚本；`arxiv_meta.json`、`crossref_meta.json`、`fetch_meta.log` 是抓下来的一手记录。 |
| `verify/check_tex.py` | `.tex`/`.bib` 静态检查脚本。 |
| `upstream/`（不入 git） | CVF 正文与补充材料 PDF、pdftotext 文本、上游代码 6 个文件的快照。版权与体积原因只留本机。 |
| `figs/convert_svgs.sh` | 把仓库里的 SVG 图转成 `.tex` 引用的 PDF（见下节）。本地生成的 PDF 被 `paper/.gitignore` 忽略；编译产物只由 workflow 的 bot 提交到 `build/`。 |
| `build/` | `progress.pdf`、`final.pdf`、`BUILD.md`（页数 / Overfull / 错误 / `\todo` / 图源 CJK 计数表、源提交 sha）。**目前由 D 在共享机上用 Tectonic 编译后落盘、不进仓**（`paper/.gitignore`）；Actions 修好后改由 bot 提交。每次编译覆盖，不要手改。 |
| `figs/` | 只放脚本；PDF 在本地生成。文件不存在时编译出红色占位框，不报错。 |
| `course_project.txt` | 课程要求原文（PDF 转文本）。 |

## 数字与颜色约定

- `\todo{}`（红）：还没有的数字。占位文字写明预期来源（job id / 文件），例如 `\todo{lab-maple-01, 预计 09-29}`。已填的数字旁边一律有 `% src: <仓库路径> @<commit>` 注释；改数字必须同时改注释。
- `\caveat{}`（橙）：必须带进正文的限定语，原句照搬，见上。
- `\pv{}`（灰）：从 SaMam 论文抄录的数字，全部出自 `paper_facts.md`（带页码，2026-09-27 对着 CVF PDF 核过）。不要改；正文引用时写"论文报告"。
- 论文没报的（AdaIN 任何定量数字、CFSD 公式、训练硬件/时长）在骨架里就是 `\todo{}` 或 `--`，不要补脑。

## 图：SVG → PDF（`\figfile` 引用的路径，相对 `figs/`）

仓库里**只有 SVG**（GitHub MCP 只能推文本，位图与 PDF 不进仓库）。编译前在仓库根目录跑一次：

```bash
bash paper/figs/convert_svgs.sh
# 等价的单条命令（三选一，按可用性）：
rsvg-convert -f pdf -o paper/figs/r1_erf.pdf mech/figs/erf_r512.svg          # librsvg，矢量
inkscape mech/figs/erf_r512.svg --export-type=pdf --export-filename=paper/figs/r1_erf.pdf   # 矢量
magick -density 300 mech/figs/erf_r512.svg paper/figs/r1_erf.pdf              # ImageMagick，栅格化（共享机器上只有这个，已测通）
```

| `.tex` 里的文件 | 仓库里的 SVG 来源 | 用在 |
| --- | --- | --- |
| `r1_erf.pdf` | `mech/figs/erf_r512.svg`（A；`r1_erf_r256.pdf` ← `erf_r256.svg`，`r1_erf_cdf.pdf` ← `erf_cdf.svg`） | final（fig:erf，0.5 宽；progress 09-29 压缩后移出，数字在 tab:erf） |
| `r2_pilot_curves.pdf` | `results/r2/train01_losses.svg`（B） | 备用（progress 09-29 压缩后移出） |
| `r2_seed_pair_curves.pdf` | `results/r2/seed_pair_curves.svg`（B，两 seed） | 备用（progress 已改用下一行） |
| `r2_seed_pair3_curves.pdf` | `results/r2/seed_pair3_curves_en.svg`（B，三 seed；英文图例重导 @42b86b4，数据同 `seed_pair3_curves.svg`） | 备用（progress 09-29 压缩后改用 `r2_loss_curves.pdf`） |
| `r2_abl_b_curves.pdf` | `results/r2/abl_b_train_curves_en.svg`（B，lab-maple-02 去 LoE vs 基线三 seed / heron-02 / (c)；英文重导 @42b86b4） | 备用（同上） |
| `r2_abl_a_curves.pdf` | `results/r2/abl_a_train_curves_en.svg`（B，lab-maple-01 光栅扫描序 vs 基线三 seed / heron-02 / (c)；@42b86b4） | 备用（同上） |
| `r2_abl_eval_bars.pdf` | `results/r2/abl_eval_bars.svg`（B，消融评测 Δ% 柱图，柱 = 相对同 seed 基线 s0 的 Δ%（与 `abl_ab_eval.md` 同定义，重画 @1286835），灰带 = 基线三 seed 极差；可选，尚未接入 tex） | （final 备用） |
| `r2_abl_e3_curves.pdf` | `results/r2/abl_e3_curves.svg`（B，(e′) 三运行） | 备用 |
| `r2_abl_e2_curves.pdf` | `results/r2/abl_e2_curves.svg`（B） | 备用（同上） |
| `r2_abl_{c,d,e}_curves.pdf` | `results/r2/abl_{c,d,e}_curves.svg`（B） | 备用 |
| `r3_efficiency.pdf` | `results/r3/fig_bench_scaling.svg`（C） | —（progress 与 final 09-29 压缩后均移出；数字在 tab:eff，曲线见 r3_speed.pdf；MAP 保留以便回滚） |
| `r3_video_stability.pdf` | `results/r3/fig_video_stability.svg`（C，首轮 run st-r3-video-01；progress 已改用下一行） | — |
| `r3_video_quality.pdf` | `results/r3/fig_lab_video_quality.svg`（C，lab-tern-03） | —（两份的 fig:video 均已删：0.7 宽不可读，按「宁删不缩」；数字在 tab:video，图注留 SVG 指针；MAP 保留可回滚） |
| `r3_speed.pdf` | `results/r3/fig_lab_speed.svg`（C，lab-lynx-01：x4/x8/AdaIN/StyTR² 延迟与峰值显存 vs 像素） | —（final 的 fig:speed 09-29 阶段 4 因页数移出；数字在 tab:size / tab:eff，正文留 SVG 指针；MAP 保留可回滚） |
| `r3_demo_grid.jpg` | `results/r3/raw/lab-tern-02/artifacts/grids/overview_512.jpg`（C，lab-tern-02；脚本直接复制） | —（final 的 fig:qual 09-29 阶段 4 移出：0.5 宽下格子 ≈0.85 cm 看不出调色/笔触，正文改指该 JPG；MAP 保留可回滚） |
| `method_overview.pdf` | `mech/figs/method_overview.svg`（A 自绘，不复制论文图；1600×770 px 英文矢量，块名/数量/连接带上游 b0911ac file:line；消融标记 (a)–(e)；已落地 @25d759a blob 58d2432。**转换须走 Chromium 步**：A 同批加了 `paper/figs/svg2pdf_chromium.py`，ImageMagick 的 MSVG 会丢虚线/箭头/tspan） | progress/final 方法节 |
| `r2_loss_curves.pdf` | `results/r2/abl_overview.svg`（B，消融总览 2×2：content×7 / style×7 / id1×70 / id2×1 vs step 0–2000，基线三 seed + (a)(b)(c)(d)(e)(e′)(e″)，英文图例；已落地 @19c029f） | progress（fig:ablall，**整宽 1.0**，协调者 05:5xZ：整宽仍 ≤11 页则留，已核 11 页）；final 的 fig:curves 09-29 阶段 4 删除（0.7 宽下图例不可读，整宽放不下；正文指向 SVG） |
| `r1_attribution_chain.pdf` | `mech/figs/r1_attribution_chain.svg`（A，1600×1566 px 英文归因链：512² 观察 → (2) 排除 → (4) 排除 → (3a) 未判定 → (3b) 成立（有限）→ (1) 未判定 → 主结论不变；措辞照 `results/r1/gap_attribution.md` §3/§6；@a02614a blob 0b7cfac；转 PDF 走 Chromium 步） | deck；final 4.1 的 fig:attrib 自 09-29 05:5xZ 起改用下一行的紧凑版（全版 0.6 宽约 5 pt 不可读） |
| `r1_attribution_chain_compact.pdf` | `mech/figs/r1_attribution_chain_compact.svg`（A，紧凑版 ≤70 词，按 0.75 宽、最小字 ≥7 pt 设计；全版数字见上一行；转 PDF 走 Chromium 步） | final（fig:attrib，0.75 宽） |
| `r3_video_frames.pdf` | `results/r3/video_demo/poster_typical_dog_grid.svg`（C，typical 格 dog × Naive\_Art\_Primitivism 帧 15，五流 input / SaMam / SaMam+blend / StyTR² / AdaIN 真帧内嵌 JPEG 573 KB；图注 warping error 数字来源 `app/lab/demo_video_frames.json`；@70dbb58；转 PDF 走 Chromium 步） | final（fig:videoframes，0.5 宽） |
| `r1_qualitative.pdf`、`r3_highres.pdf` | 已弃用：位图只在作业输出里，不进仓库；final 改用 `r3_demo_grid.jpg` / `r3_speed.pdf` | — |

## 写作规矩（来自 BRIEF 与课程要求）

- **正文由 D 写，每段的数字仍带 `% src`**（2026-09-29 区梓灏指示：AI 率要求已解除，降 AI 率由区梓灏自行处理；相似度 ≤ 20% 仍在——不抄论文原句，论文数字只出现在 `\pv{}` 里）。写作约束：只写作战室 §7/§8 已定的结论；`\caveat{}` 限定语原句带入、不弱化；只引 `refs.bib` 已核文献；方法图由 A 自绘 SVG（不复制论文图），消融总览图由 B 画，其余图是 A/B/C 的结果 SVG。
- 页数（协调者 05:2xZ）：两份都以 11 页为目标（final 11±0.5，progress 11），**硬限 12 页含参考文献与贡献表**；课程范围 9–12 页。版面：单栏紧凑版（10 pt / 2 cm 边距 / 图注 small / 表 footnotesize / 参文 footnotesize），不双栏。**缩到不可读的图宁删不缩**（图源指针留在正文与注释里）。`final/main.tex` 文件头记录了阶段 4 的删改与回滚点。
- 引文献只引 `refs.bib` 里有的；要加新文献先核实 arXiv 号或 DOI，再照现有格式加注释（可把 id 加进 `verify/fetch_meta.py` 复跑）。
- **匿名规则只在公开算力平台内**：作业/数据集标题、slug、上传代码、输出里不得出现真实姓名、代码托管/算力平台用户名、邮箱、学号、学校，作业前缀 `st-` / `lab-`。`paper/`、GitHub 私有仓库、Notion 不受此限。作者栏已于 2026-09-29 按区梓灏定的名单填入两份 tex（组长 区梓灏 第一位，其后 庞一诺、姚堰水、陈梓涵、王思皓；英文正文用“拼音 (中文)”，拼音拼写与顺序格式待区梓灏确认，见 `\author` 旁的 `% TODO`）；区梓灏为通讯作者（`\thanks` 脚注，邮箱已填；邮箱只进 paper/，不进公开平台——含禁词 bnbu；不要从邮箱推学号）；学号 / 单位仍是 `\todo{}`（未提供，不编；区梓灏说“再说”，不再问）；`final/main.tex` 末尾的贡献表只有五行姓名 + 空栏，分工由区梓灏分配（表下 `\todo{}` 列出四条工作流），agent 不代填。姓名只进 paper/ 与 Notion，不进任何 run 输出。
