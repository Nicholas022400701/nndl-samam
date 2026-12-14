# R1 结果恢复与重算

先从仓库检出目标提交，保留 `common/`、`mech/` 与 `results/r1/` 的相对路径。已完成的远端作业不会随本地环境重启而丢失，不需要重推。远端作业登记与状态见 [orch/README.md](../orch/README.md)；凭证只在本地配置，不写入日志或提交。

- 已归档的 R1 结果位于 `results/r1/raw/`；从仓库检出可用输出后运行 `python3 common/post_eval.py` 重算汇总。缺失的 `st-r1-eval-01` 文件可从原 Kaggle 作业输出恢复到本机，勿向调度器的 `raw/` 目录提交派生物。
- `results/r1/raw/st-r1-eval-01/samples/` 含已有的二进制样例；x8@512 的完整网格及逐对图需从该作业取回。保留原始二进制，不把 Base64 文本当成 PNG/JPG 文件提交。
- 墙钟分开记核内时间和排队/安装时间。`st-r1-eval-01` 清单中的核内时间为 `08:12:28Z`–`08:48:30Z`，共 2162 秒。

## 09-28 StyTR-2 ERF 补跑（st-r1-erf-stytr2-01）
- kernel：common/kernels/st-r1-erf-stytr2-01/（单文件 main.py，自限 500 s；数据集 st-baselines + coco-2017 + wikiart；clone StyTR-2 @c11ea32）。登记：orch/plan/A.json（needH 0.15，timeoutSec 1800，priority 1，adopt false，fetchSkip ["StyTR-2/**"]），提交 2b140ad / b9404c9。调度器 11:31Z 推出，11:31:13→11:31:59Z，日志墙钟 53.9 s = 0.015 h。禁止手推。
- 调度器取回后结果在 results/r1/raw/st-r1-erf-stytr2-01/mech/out/erf_stytr2_{256,512}.json（数字）+ erf_stytr2_*_gn16.png（16-bit 归一化梯度图；.npy 被全局 fetchSkip 留在 Kaggle）。
- 本机重画：先把 `KAGGLE_USER` 设为该作业的所有者，再取旧梯度图 `kaggle kernels output "${KAGGLE_USER}/st-r1-eval-01" -p results/r1/raw/st-r1-eval-01`（34 MB，含 mech/out/*.npy），再从仓库取 results/r1/raw/st-r1-erf-stytr2-01/mech/out/* 到同路径，`python3 mech/erf_redraw.py` → mech/figs/erf_r256.svg、erf_r512.svg、erf_cdf.svg（+ 本机预览 png，不推）+ 打印 results.md 表行；然后改 mech/results.md，仅提交派生 .svg/.md/.json。

## 派生结果与图形

- quartz-06：raw `results/r1/raw/lab-quartz-06/artifacts/{summary.json,table.md,report.md,pairs_*.json,comparison_grid.jpg}` → `python3 common/post_quartz06.py` → `results/r1/variant_set_256.md/.json` + 幂等追加 `results/r1/protocol_set_512.md` §6（重跑 post_quartz05.py 后要再跑一次 post_quartz06.py）。三问读数 kept_both / x8_middle / not_close；措辞见 gap_attribution §1F / §3 (3b) / §6。提交 cca2148。
- 方法图：`python3 common/figs/make_method_overview.py mech/figs/method_overview.svg`（0 告警才算过）；预览 `chromium --headless --no-sandbox --screenshot=tmp/fig1.png --window-size=1600,770 file:///data/samam/mech/figs/method_overview.svg`；PDF `python3 paper/figs/svg2pdf_chromium.py mech/figs/method_overview.svg tmp/method_overview.pdf`（convert_svgs.sh 已在 ImageMagick 前调它）。提交 25d759a。D 的图清单（02:3xZ）只此一张；此步只生成方法图。
- 归因链图：`python3 common/figs/make_attribution_chain.py mech/figs/r1_attribution_chain.svg`（两遍布局：先量文字高度再画，必须 0 告警；数字与措辞的 src 在脚本 SRC 注释，改数字先改 results/r1 的 md/json 再改图）；预览 `chromium --headless --no-sandbox --disable-gpu --screenshot=tmp/fig2.png --window-size=1600,1566 file:///data/samam/mech/figs/r1_attribution_chain.svg`；PDF `python3 paper/figs/svg2pdf_chromium.py mech/figs/r1_attribution_chain.svg tmp/r1_attribution_chain.pdf`（1200 × 1175 pt）。GitHub a02614a（svg blob 0b7cfac、脚本 1087874）。Arial 无 U+1D63 下标 r，图内写 “40 / 200 / 1000 references” 不写 N_r。
