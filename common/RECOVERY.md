# A（common/ mech/ results/r1）沙箱重启恢复手册（09-27 12:50Z 初版，实测于 12:17Z 重启后；09-28 12:1xZ 修订）
前提：Kaggle 侧不受重启影响；GitHub nndl-samam main 上有 A 的全部代码与文本结果；token 现在 /data/optbugs/secrets/kaggle_token（chmod 600，协调者重建；不 echo、不进日志/GitHub/Notion）。
```bash
cd /data/samam && mkdir -p common/state results/r1/raw mech/out mech/figs
pip3 install -q kaggle                       # 系统 python3；本机不装 torch（聚合只用 numpy/matplotlib/PIL）
export KAGGLE_API_TOKEN=$(cat /data/optbugs/secrets/kaggle_token)
# 1) 用 GitHub MCP get_file_contents 取回：common/kag.py common/post_eval.py common/gh_push.py（其余按需）
# 2) 重建 kernel state（原 state 随盘丢；只需 slug/user 即可 fetch）
python3 - <<'PY'
import json
for slug in ('st-r1-eval-01',):
    json.dump({'slug': slug, 'user': 'oppenheimersith', 'url': f'https://www.kaggle.com/code/oppenheimersith/{slug}', 'pushedAt': '2026-09-27T08:05:00Z'}, open(f'/data/samam/common/state/{slug}.json', 'w'), indent=1)
PY
python3 common/kag.py status st-r1-eval-01          # 每次 ≤2 次 API 调用；429 → 等 3 min
python3 common/kag.py fetch st-r1-eval-01           # → results/r1/raw/st-r1-eval-01/（34 MB，含 mech/out/*.npy 与 samples/ 全部 4 组 jpg）
python3 common/post_eval.py                          # → results/r1/metrics_table.md、metrics_summary.json、samples/、mech/figs/erf_*.png、mech/results.md
python3 common/gh_push.py --message "A: ..." && # 然后 mcp_run_tool(Github, push_files, arguments_file_path=/tmp/push_args.json)；>980 KB 用 --files 分批
```
- 墙钟记账：kernel 内 manifest 的 startedAt/finishedAt（st-r1-eval-01：08:12:28→08:48:30Z，2162 s）+ push→启动的排队/安装时间；push 时刻若丢失取链日志或 Kaggle 页面版本时间。
- 不需要再 push GPU kernel 就能重做全部 R1 聚合。重跑评测：`python3 common/gen_eval.py --slug st-r1-eval-02 --mamba 1` 生成 kernel 目录后**只登记 orch/plan/A.json，由 kag-sched 推**（`kag.py push` 已因"禁止手推"铁律废止；gen_eval.py 需本机有 upstream clone 与 common/{samam_io,metrics,stylize_r1,complexity}.py、mech/erf.py、vendor/inception_artfid.py、results/r1/eval_list.json）。
- 09-28 起的两条边界：results/*/raw/<slug>/ 归调度器，owner 不往里提交；gh_push.py/push_files 只能推文本，post_eval.py 产出的 samples/*.jpg 与 mech/figs/*.png 一律不推（见下）。

## 09-28 StyTR-2 ERF 补跑（st-r1-erf-stytr2-01）
- kernel：common/kernels/st-r1-erf-stytr2-01/（单文件 main.py，自限 500 s；数据集 st-baselines + coco-2017 + wikiart；clone StyTR-2 @c11ea32）。登记：orch/plan/A.json（needH 0.15，timeoutSec 1800，priority 1，adopt false，fetchSkip ["StyTR-2/**"]），提交 2b140ad / b9404c9。调度器 11:31Z 推出，11:31:13→11:31:59Z，日志墙钟 53.9 s = 0.015 h。禁止手推。
- 调度器取回后结果在 results/r1/raw/st-r1-erf-stytr2-01/mech/out/erf_stytr2_{256,512}.json（数字）+ erf_stytr2_*_gn16.png（16-bit 归一化梯度图；.npy 被全局 fetchSkip 留在 Kaggle）。
- 本机重画：先取旧梯度图 `kaggle kernels output oppenheimersith/st-r1-eval-01 -p results/r1/raw/st-r1-eval-01`（34 MB，含 mech/out/*.npy），再 GitHub MCP 取 results/r1/raw/st-r1-erf-stytr2-01/mech/out/* 到同路径，`python3 mech/erf_redraw.py` → mech/figs/erf_r256.svg、erf_r512.svg、erf_cdf.svg（+ 本机预览 png，不推）+ 打印 results.md 表行；然后改 mech/results.md、作战室 §8 R1 ERF 段，gh_push 只推 .svg/.md/.json。

## 09-28 11:5xZ 发现：MCP push_files 推的图片全是 base64 文本（已处置）
- GitHub MCP 的 push_files/create_or_update_file 只接受文本 content；早先 gh_push.py 把 PNG/JPG base64 后当文本推，仓库里那些"图片"是 ASCII（`file` 可验）。
- 处置（协调者 12:00Z 定）：假文件全部 delete_file 删除——mech/figs/*.png（9db83d5/6a575d8/2237049），results/r1/samples_teaser_r512.jpg（67e73dc），results/r1/samples/grid_x8_r512_mamba.jpg（dc97e63），results/r1/official_samples_grid_x8_mamba.jpg（74afcdc），results/r1/official_samples_sel/*.jpg 8 张（bde842c…58de9ea）。
- 真二进制在哪：调度器用 git 取回的 results/r1/raw/st-r1-eval-01/samples/（grid_x4_r256 / grid_x4_r512 / grid_x8_r256 与对应逐对目录，字节数与 Kaggle 输出一致）。**grid_x8_r512_mamba.jpg 与 x8_r512_mamba/ 逐对图未被取回**（撞上每 kernel ≤20 MB 上限，按字母序排在最后），需要时请调度器补取，或用 kaggle CLI 从 oppenheimersith 账号的 st-r1-eval-01 输出直接下载（本机 /data/samam/results/r1/raw/st-r1-eval-01/samples/ 有完整一份，随沙箱重启丢失）。
- 规矩：以后图只推 SVG（matplotlib savefig .svg，rcParams svg.fonttype=none；imshow 以内嵌 PNG 存在，SVG 体积要控制 <900 KB/文件，超了分批）；位图只能靠调度器从 Kaggle 取回；推完用 get_file_contents 看 size/开头验一次。common/fix_b64_images.py 留档，不再依赖。
- 另一处事故：56340e0（09-28 08:31Z）沙箱重启后本机没有 RECOVERY.md，"追加"变成了整文件覆盖，表头恢复手册丢了半天；12:1xZ 从 f9f2cb3 取回并合并成本文件。教训：push 前先 get_file_contents 取当前版本再改。

## 09-29 02:xxZ lab-quartz-06 落地 + 方法图（机器重启后本机全部从 GitHub 重建）
- 真源 GitHub main；本机 /data/samam 重启后丢文件，重建法：GitHub MCP `get_file_contents` 目录 + fields [name,size,download_url] → `curl -sfL` 逐个取（token 数分钟过期），不要对单文件 get_file_contents（整文件进上下文）。
- quartz-06：raw `results/r1/raw/lab-quartz-06/artifacts/{summary.json,table.md,report.md,pairs_*.json,comparison_grid.jpg}` → `python3 common/post_quartz06.py` → `results/r1/variant_set_256.md/.json` + 幂等追加 `results/r1/protocol_set_512.md` §6（重跑 post_quartz05.py 后要再跑一次 post_quartz06.py）。三问读数 kept_both / x8_middle / not_close；措辞见 gap_attribution §1F / §3 (3b) / §6（协调者 02:4xZ 口径）。提交 cca2148。
- 方法图：`python3 common/figs/make_method_overview.py mech/figs/method_overview.svg`（0 告警才算过）；预览 `chromium --headless --no-sandbox --screenshot=tmp/fig1.png --window-size=1600,770 file:///data/samam/mech/figs/method_overview.svg`；PDF `python3 paper/figs/svg2pdf_chromium.py mech/figs/method_overview.svg tmp/method_overview.pdf`（convert_svgs.sh 已在 ImageMagick 前调它）。提交 25d759a。D 的图清单（02:3xZ）只此一张；协调者原令的归因链图未画。
- GPU：新号 A 2.919 / 4 h（quartz-06 wallH 0.254）；不再登记新作业除非先问协调者。
- 归因链图（协调者 03:0xZ 令）：`python3 common/figs/make_attribution_chain.py mech/figs/r1_attribution_chain.svg`（两遍布局：先量文字高度再画，必须 0 告警；数字与措辞的 src 在脚本 SRC 注释，改数字先改 results/r1 的 md/json 再改图）；预览 `chromium --headless --no-sandbox --disable-gpu --screenshot=tmp/fig2.png --window-size=1600,1566 file:///data/samam/mech/figs/r1_attribution_chain.svg`；PDF `python3 paper/figs/svg2pdf_chromium.py mech/figs/r1_attribution_chain.svg tmp/r1_attribution_chain.pdf`（1200 × 1175 pt）。GitHub a02614a（svg blob 0b7cfac、脚本 1087874）。Arial 无 U+1D63 下标 r，图内写 “40 / 200 / 1000 references” 不写 N_r。
