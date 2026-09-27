# A（common/ mech/ results/r1）沙箱重启恢复手册（12:50Z，实测于 12:17Z 重启后）
前提：Kaggle 侧不受重启影响；GitHub nndl-samam main 上有 A 的全部代码与文本结果；token 在 /data/samam/secrets/kaggle_token（协调者重建）。
```bash
cd /data/samam && mkdir -p common/state results/r1/raw mech/out mech/figs
pip3 install -q kaggle                       # 系统 python3；本机不装 torch（聚合只用 numpy/matplotlib/PIL）
# 1) 用 GitHub MCP get_file_contents 取回：common/kag.py common/post_eval.py common/gh_push.py（其余按需）
# 2) 重建 kernel state（原 state 随盘丢；只需 slug/user 即可 fetch）
python3 - <<'PY'
import json
for slug in ('st-r1-eval-01',):
    json.dump({'slug': slug, 'user': 'oppenheimersith', 'url': f'https://www.kaggle.com/code/oppenheimersith/{slug}', 'pushedAt': '2026-09-27T08:05:00Z'}, open(f'/data/samam/common/state/{slug}.json', 'w'), indent=1)
PY
python3 common/kag.py status st-r1-eval-01          # 每次 ≤2 次 API 调用；429 → 等 3 min
python3 common/kag.py fetch st-r1-eval-01           # → results/r1/raw/st-r1-eval-01/（34 MB，含 mech/out/*.npy）
python3 common/post_eval.py                          # → results/r1/metrics_table.md、metrics_summary.json、samples/、mech/figs/erf_*.png、mech/results.md
python3 common/gh_push.py --message "A: ..." && # 然后 mcp_run_tool(Github, push_files, arguments_file_path=/tmp/push_args.json)；>980 KB 用 --files 分批
```
- 墙钟记账：kernel 内 manifest 的 startedAt/finishedAt（st-r1-eval-01：08:12:28→08:48:30Z，2162 s）+ push→启动的排队/安装时间；push 时刻若丢失取链日志或 Kaggle 页面版本时间。
- 不需要再 push GPU kernel 就能重做全部 R1 聚合；重跑评测只需 `python3 common/gen_eval.py --slug st-r1-eval-02 --mamba 1 && python3 common/kag.py push st-r1-eval-02 --timeout 7000 --needH 1.0`（gen_eval.py 在 GitHub，需本机有 upstream clone 与 common/{samam_io,metrics,stylize_r1,complexity}.py、mech/erf.py、vendor/inception_artfid.py、results/r1/eval_list.json）。
