# paper/ · 报告构建与资料索引

## 编译

需要 XeLaTeX、BibTeX、中文字体（默认 Noto Serif CJK SC）和图形转换依赖。从仓库根目录运行：

```bash
python3 paper/verify/check_tex.py
python3 tools/check_fig_cjk.py
bash paper/figs/convert_svgs.sh
(cd paper/progress && latexmk -xelatex -bibtex main.tex)
(cd paper/final && latexmk -xelatex -bibtex main.tex)
```

没有 `latexmk` 时，可在各报告目录依次运行 `xelatex main && bibtex main && xelatex main && xelatex main`。也可使用 Tectonic 0.17：`tectonic -X compile --keep-logs main.tex`。

Overleaf：上传整个 `paper/` 以保留 `../refs` 和图源相对路径，选择 XeLaTeX，且需先生成 `figs/` 下的编译用图。

GitHub Actions 的 `paper.yml` 执行源码、图源和 PDF 检查。构建报告由 `tools/paper_build_report.py` 生成，记录页数、Overfull、错误、占位数和源提交。课程页数上限 12（含引用和贡献表）。维护性清理不必重建提交版 PDF。

## 文件

| 路径 | 用途 |
| --- | --- |
| `progress/main.tex`、`final/main.tex` | 进度与期末报告源稿 |
| `refs.bib`、`lit_notes.md` | 已核对的正式出版文献、对应 DOI 或论文集记录 |
| `paper_facts.md` | SaMam 原文与代码的事实核对，附页码 |
| `verify/fetch_meta.py` | 获取 Crossref 记录；核对记录在 `verify/` |
| `verify/check_tex.py` | 检查 TeX 结构、引用键及标签 |
| `figs/convert_svgs.sh` | 生成编译用图；按下面的映射和脚本中的 `MAP` |
| `build/` | 报告 PDF 与构建摘要 |
| `slides/`、`presentation_outline.md` | 演示资料与讲稿提纲 |
| `course_project.txt` | 课程要求 |

## 数字与颜色约定

- `\todo{}`（红）：还没有的数字。占位文字写明预期来源（job id / 文件），例如 `\todo{lab-maple-01, 预计 09-29}`。已填的数字旁边一律有 `% src: <仓库路径> @<commit>` 注释；改数字必须同时改注释。
- `\caveat{}`（橙）：用于注明指标定义、适用范围和结论限制。
- `\pv{}`（灰）：从 SaMam 论文抄录的数字，全部出自 `paper_facts.md`（带页码，2026-09-27 对着 CVF PDF 核过）。不要改；正文引用时写"论文报告"。
- 论文没报的（AdaIN 任何定量数字、CFSD 公式、训练硬件/时长）在骨架里就是 `\todo{}` 或 `--`，不要补脑。

## 图：SVG → PDF（`\figfile` 引用的路径，相对 `figs/`）

按 `figs/convert_svgs.sh` 的映射，从原始图源生成编译用图。在仓库根目录运行：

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
| `r2_loss_curves.pdf` | `results/r2/abl_overview.svg`（B，消融总览 2×2：content×7 / style×7 / id1×70 / id2×1 vs step 0–2000，基线三 seed + (a)(b)(c)(d)(e)(e′)(e″)，英文图例；已落地 @19c029f） | progress（fig:ablall，**整宽 1.0**，历史版核对为 11 页）；final 的 fig:curves 09-29 阶段 4 删除（0.7 宽下图例不可读，整宽放不下；正文指向 SVG） |
| `r1_attribution_chain.pdf` | `mech/figs/r1_attribution_chain.svg`（A，1600×1566 px 英文归因链：512² 观察 → (2) 排除 → (4) 排除 → (3a) 未判定 → (3b) 成立（有限）→ (1) 未判定 → 主结论不变；措辞照 `results/r1/gap_attribution.md` §3/§6；@a02614a blob 0b7cfac；转 PDF 走 Chromium 步） | deck；final 4.1 的 fig:attrib 自 09-29 05:5xZ 起改用下一行的紧凑版（全版 0.6 宽约 5 pt 不可读） |
| `r1_attribution_chain_compact.pdf` | `mech/figs/r1_attribution_chain_compact.svg`（A，紧凑版 ≤70 词，按 0.75 宽、最小字 ≥7 pt 设计；全版数字见上一行；转 PDF 走 Chromium 步） | final（fig:attrib，0.75 宽） |
| `r3_video_frames.pdf` | `results/r3/video_demo/poster_typical_dog_grid.svg`（C，typical 格 dog × Naive\_Art\_Primitivism 帧 15，五流 input / SaMam / SaMam+blend / StyTR² / AdaIN 真帧内嵌 JPEG 573 KB；图注 warping error 数字来源 `app/lab/demo_video_frames.json`；@70dbb58；转 PDF 走 Chromium 步） | final（fig:videoframes，0.5 宽） |
| `r1_qualitative.pdf`、`r3_highres.pdf` | 已弃用：位图只在作业输出里，不进仓库；final 改用 `r3_demo_grid.jpg` / `r3_speed.pdf` | — |

原始实验数字及其限定条件见 `results/r1/`、`results/r2/`、`results/r3/` 和 `research/`；追溯时以源稿 `% src` 注释、原始结果及锁定的提交为准。历史改稿记录保留在 Git 提交历史中。
