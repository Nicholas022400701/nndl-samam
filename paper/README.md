# paper/ · 论文与文献（agent D 产出，2026-09-27）

## 状态：未编译

共享机器上没有 TeX 发行版，本目录的 `.tex` 没有编译过，只做了程序检查（`verify/check_tex.py`：括号配对、`\begin/\end` 配对、`\cite` 键全在 `refs.bib`、`\ref` 标签全有定义、bib 字段齐全）。写完后请在本地或 Overleaf 用 **XeLaTeX** 编译（作者名是中文，靠 `xeCJK`；pdfLaTeX 会报错）。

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
| `refs.bib` | 33 条参考文献，每条上方注释写明 2026-09-27 用什么一手记录核实（arXiv 摘要页 / Crossref DOI / PMLR / NeurIPS / CVF 页 / Kaggle 页）。核不到的没写。 |
| `lit_notes.md` | 每篇一句话「对本文有什么用」+ 核法 + 链接；末尾列出未收录与有保留的条目（含 CVF/IEEE 页码差）。 |
| `progress/main.tex` | Week 9 进度报告骨架：课程要求的 a–f 六节；复现表、方法图与 ERF/曲线占位、Week 10–14 计划表。 |
| `final/main.tex` | Week 14 期末报告骨架：课程要求的 a–h 八节；方法图占位、复现表（论文 vs 官方权重 vs 短程训练）、消融配置表与结果表、视频时序一致性表、效率图与表占位、"与原论文协议差异"小节、数据集与代码节、成员贡献表。 |
| `presentation_outline.md` | 12–15 分钟讲稿线，5 块每块 ≥2 分钟，每张幻灯一句话，附提问预案。 |
| `verify/fetch_meta.py` | 文献核实脚本；`arxiv_meta.json`、`crossref_meta.json`、`fetch_meta.log` 是抓下来的一手记录。 |
| `verify/check_tex.py` | `.tex`/`.bib` 静态检查脚本。 |
| `upstream/`（不入 git） | CVF 正文与补充材料 PDF、pdftotext 文本、上游代码 6 个文件的快照。版权与体积原因只留本机。 |
| `figs/` | 空目录。图由 A/B/C 产出后拷进来，文件名见下表；文件不存在时编译出红色占位框，不报错。 |
| `course_project.txt` | 课程要求原文（PDF 转文本）。 |

## 数字与颜色约定

- `\todo{}`（红）：我们自己实验的数字，一个都没填；填之前到 `results/r1–r3` 的 JSON 和作战室第 8 节核对。
- `\pv{}`（灰）：从 SaMam 论文抄录的数字，全部出自 `paper_facts.md`（带页码，2026-09-27 对着 CVF PDF 核过）。不要改；正文引用时写"论文报告"。
- 论文没报的（AdaIN 任何定量数字、CFSD 公式、训练硬件/时长）在骨架里就是 `\todo{}` 或 `--`，不要补脑。

## 图文件名约定（`\figfile` 引用的路径，相对 `figs/`）

| 文件 | 来源 | 用在 |
| --- | --- | --- |
| `method_overview.pdf` | 团队自绘（不能复制论文图） | progress/final 方法节 |
| `r1_erf.pdf` | agent A，ERF 对比 | progress/final |
| `r1_qualitative.pdf` | agent A（+B 短程模型一列） | final |
| `r2_pilot_curves.pdf` | agent B，短程 pilot 曲线 | progress |
| `r2_loss_curves.pdf` | agent B，全模型 + 消融曲线 | final |
| `r3_video_frames.pdf` | agent C，连续帧与 warp 差 | final |
| `r3_efficiency.pdf` | agent C，log–log 延迟/显存 | final |
| `r3_highres.pdf` | agent C，高分辩率样例 | final |

## 写作规矩（来自 BRIEF 与课程要求）

- 期末报告 AI 生成内容 ≤ 30%，相似度 ≤ 20%。`.tex` 里只有骨架：节标题、要点条目、表格模板、图占位、论文抄录的公式与数字、参考文献。正文段落由组员自己写，不要把条目直接改写成段落；方法图必须自己画。
- 页数 9–12 页（期末）。`final/main.tex` 文件头有建议的分页预算。
- 引文献只引 `refs.bib` 里有的；要加新文献先核实 arXiv 号或 DOI，再照现有格式加注释（可把 id 加进 `verify/fetch_meta.py` 复跑）。
- **匿名规则只在 Kaggle 内**：kernel/dataset 标题、slug、上传代码、输出里不得出现真实姓名、GitHub/Kaggle 账号、邮箱、学号、学校，kernel 前缀 `st-`。`paper/`、GitHub 私有仓库、Notion 不受此限；作者栏 `\todo{}` 由人在提交前填。
