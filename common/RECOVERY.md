
## 09-28 StyTR-2 ERF 补跑（st-r1-erf-stytr2-01）
- kernel：common/kernels/st-r1-erf-stytr2-01/（单文件 main.py，自限 500 s；数据集 st-baselines + coco-2017 + wikiart；clone StyTR-2 @c11ea32）。登记：orch/plan/A.json（needH 0.15，timeoutSec 1800，priority 1，adopt false），提交 2b140ad。禁止手推。
- 调度器取回后结果在 results/r1/raw/st-r1-erf-stytr2-01/mech/out/erf_stytr2_{256,512}.json（数字）+ erf_stytr2_*_gn16.png（16-bit 归一化梯度图；.npy 被全局 fetchSkip 留在 Kaggle）。
- 本机重画：先取旧梯度图 `export KAGGLE_API_TOKEN=$(cat /data/optbugs/secrets/kaggle_token); kaggle kernels output oppenheimersith/st-r1-eval-01 -p results/r1/raw/st-r1-eval-01`（34 MB，含 mech/out/*.npy），再 GitHub MCP 取 results/r1/raw/st-r1-erf-stytr2-01/mech/out/* 到同路径，`python3 mech/erf_redraw.py` → mech/figs/erf_r256.png、erf_r512.png、erf_cdf.png + 打印 results.md 表行；然后改 mech/results.md、作战室 §8 R1 ERF 段，gh_push 推 mech/。

## 09-28 11:5xZ 发现：MCP push_files 推的图片全是 base64 文本
- GitHub MCP 的 push_files/create_or_update_file 只接受文本 content；早先 gh_push.py 把 PNG/JPG base64 后当文本推，仓库里那些"图片"是 ASCII（`file` 可验）。受影响：results/r1/samples_teaser_r512.jpg、results/r1/samples/grid_x8_r512_mamba.jpg、results/r1/official_samples_grid_x8_mamba.jpg、results/r1/official_samples_sel/*.jpg；mech/figs/*.png 已删。
- 规矩：以后图只推 SVG（matplotlib savefig .svg，rcParams svg.fonttype=none；imshow 以内嵌 PNG 存在，SVG 体积要控制 <900 KB/文件，超了分批）。照片类 JPG 不推仓库，留 Kaggle 输出（调度器用 git 取回的是真二进制）。
- 修复旧文件：有 git 写权限的人在检出里 `python3 common/fix_b64_images.py --apply` 后 commit。
