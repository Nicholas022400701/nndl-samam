# train/RECOVER.md — 沙箱再重启时 agent B 的恢复命令（BRIEF v2 §5 重启韧性；13:02Z 起等/取/推下一个由 kag-sched 负责，见 orch/README.md）
**13:02Z 后的分工**：Kaggle 侧的等待、取输出、失败续跑（自动生成 `<slug>-r1`，main.py 用 `--auto-resume 1` 自己在 /kaggle/input 下找 last.ckpt）、消融 st-r2-abl-e-01 的推送全部由调度器按 `orch/plan.json` 执行；状态看 `orch/state.json`，输出落在 `results/r2/raw/<slug>/`。沙箱链 `autopilot.sh` 只在需要手推一个**新** slug 时用，push 后即退出。因此沙箱重启后通常**什么都不用起**，只需：取回代码（下面第 1 步）→ 看 orch/state.json → 有新结果就本机聚合/作图（aggregate.py）并推 GitHub。
**登记规则（E 13:30Z）**：新 job 一律写 `orch/plan/B.json`（JSON 数组，元素格式与 plan.json 的 jobs 相同：id/kernelDir/owner/needH/timeoutSec/deps/priority/resume），`orch/plan.json` 自 654a96d 起只剩 owners/上限/forbidden（jobs 为空），不再往里加条目；orch/jobs/ 是兼容旧路径，不用，同一 slug 不写两处；改任何 orch 文件前先 `list_commits` 确认 HEAD、取最新全文、只动 owner=B 的条目，push 后再 get 一次核对（13:12–13:15Z 三人连推 plan.json 互相覆盖的教训，13:19Z 1a8eab9 合并修复）。已结束的 kernel 登记为 adopt 时墙钟先按 needH 记、取到日志后改为日志时长；CPU kernel（data-01）不计 GPU 预算。
前提：GitHub `Nicholas022400701/nndl-samam` main 上 `train/` 是唯一代码源；Kaggle 上的 kernel/输出不受沙箱影响；本机只需 python3 + `pip3 install kaggle`（torch 不必须，CPU 冒烟才要）。
1. 取回代码（会话内，GitHub MCP）：`get_file_contents(path="train", fields=["name","download_url"])` → 用返回的带 token 的 download_url `curl -sfL -o` 到 `/data/samam/train/`（子目录 `ablate/`、`ext_a/`（A 的 metrics.py、vendor/inception_artfid.py、eval_list.json 的副本，原件在 common/ 与 results/r1/）、`state/` 同法）。`kernels/*/main.py` 不取，用 `bash mktrain.sh <slug> [...]` 重生成。
2. 重建 state：`export KAGGLE_API_TOKEN=$(cat /data/samam/secrets/kaggle_token)`；GitHub 上的 `train/state/*.json` 直接取回即可；缺的用 `python3 kag.py rebuild <slug> [--pushedAt 2026-09-27T12:33:40Z]`（status 来自 Kaggle，pushedAt 取 lastRunTime）。已知 pushedAt：st-r2-data-01 07:14:57Z（CPU，COMPLETE）、st-r2-speed-01 08:32:35Z（CANCEL_ACKNOWLEDGED，1800 s 超时，wall 计 0.5 h）、st-r2-train-01 12:33:40Z。
3. 标记：`touch state/TRAIN_READY state/ABL_READY`；`state/protocol.json` 从 GitHub 取回（或 `python3 protocol.py --trainH 7.2` 依据 `results/r2/raw/st-r2-speed-01/results/speed.json` 重算；该 speed.json 是从 kernel 日志重建的，也在 GitHub）。
4. （仅当需要手推新 kernel 时）起链：`cd /data/samam/train && (setsid nohup bash ./autopilot.sh >/dev/null 2>&1 & echo $! > state/autopilot.pid)`。链看到 state/st-r2-train-01.json 已存在就直接退出（不重推、不等待）。手工取某 kernel 输出：`python3 kag.py fetch <slug> --pattern "^results/|^samples/|^eval/"`（调度器也会取到 results/r2/raw/<slug>/，二者同目录、幂等）。
5. 每次 push/fetch 后（会话内）把 `train/state/*.json`、`train/PROTOCOL.md`、`results/r2/raw/*/results/*.json`、`results/r2/runs/*.json` 推 GitHub。

**09-28 00:50Z 补充**：`download_url` 里的 token 只有几分钟有效，必须"列一个目录 → 立刻 curl 该目录全部文件"，分目录进行（train/、train/ablate、train/state、train/kernels/<slug>、common/、common/vendor、results/r1/eval_list.json 直接 get_file_contents 取文本）。评测 kernel：`bash mkeval.sh <evalSlug> <trainSlug>` → `python3 kag.py push <evalSlug> --timeout 3600` → 在 orch/plan/B.json 登记为 adopt（needH 0.5）。训练 kernel：`bash mktrain.sh <slug> --identity 0 --no-eval --max-sec 5400` → 登记（timeout 7200，needH 2.0）由调度器推。协调者 00:35Z 手拉的 train-01 全量输出在本机 /tmp/t1/（含 ckpt，1.2 GB，不进 GitHub）。

**02:15Z 铁律（协调者）**：orch/plan/B.json 里的条目只由调度器推。确要手推：先把该条目 adopt:true 提交并 push 到 GitHub → 再 kaggle push，绝不反过来。`kag.py push` 现在推前先问 Kaggle 该 slug 是否已存在，存在一律拒绝（--force 也不放行）。02:07Z 事故：调度器 02:04:43Z 已推 st-r2-abl-e-01，我 02:07:44Z 又推一版 → 同一 kernel 两个会话并行（旧版幽灵占槽、配额 2×）。
**Kaggle 事实**：kernel_sources 指向的 kernel 若最新版本不是 COMPLETE（如 st-r2-train-01 CANCEL），其输出**不会挂载**到下游 kernel（st-r2-eval-01 因此 ERROR：ckpt not found，而 API 能下载到该文件）。要给下游用的 ckpt 做成 dataset（`kaggle datasets create -p dsets/<name> --dir-mode skip`，本例 st-r2-train01-ckpt：model_only.pt 79 MB + run.json + losses.json）。单文件拉取：`KaggleApi().kernels_output(kernel, path, file_pattern=r'ckpt/model_only\.pt$')`。

## 02:40Z 补充（E 879f95e 之后）
- 调度链 run 10/11（到 ≈13:10Z）跑的是旧代码 1c38a23：**没有 adopt 字段**，plan 里未 pushedAt 的条目一律当普通条目推；对账号上已存在的 slug 只 adopt 不推。所以 13:10Z（或链重启）前若必须手推：**先 kaggle push、再登记 plan**（与 02:15Z 铁律顺序相反）；run 12 起（879f95e：adopt 生效、每轮从 plan 重读 needH/timeoutSec、父作业 resume 改 false 时撤掉未推的 -r1）再按"先 adopt:true 提交、再手推"。目前 B 没有任何手推计划。
- 02:34:50Z 轮实证：eval-02 push 被 Kaggle 拒 "Maximum batch GPU session count of 2 reached."（abl-e-01 双会话占满 2 槽），调度器记 lastPushError 每轮重试；≈03:41Z 会话结束后的第一轮推得上。
- 后台 `watch.py`（state/watch.log）每 180 s 查 eval-02/abl-e-01；eval-02 终态自动 `post_eval.py`（→ results/r2/st-r2-eval-02_summary.json + _table.md + raw/st-r2-eval-02/），abl-e-01 终态自动拉 ckpt/model_only.pt + run/losses 到 dsets/st-r2-abl-e01-ckpt/；之后手动 `kaggle datasets version -p dsets/st-r2-abl-e01-ckpt -m "abl-e-01 ckpt" --dir-mode skip`，若 abl-e-01 非 COMPLETE 再把 plan/B.json 里 abl-e-ev-01 的 deps 清空。

## 04:55Z 补充（(c)(d) 链）
- 在跑：st-r2-abl-c-01 / st-r2-abl-d-01（04:46Z RUNNING，≈07:20–07:35Z 结束）→ 调度器自动推 st-r2-abl-c-ev-01 / st-r2-abl-d-ev-01 / st-r2-eval-03。后台 `watch2.py`（state/watch2.log）终态自动：训练 → kfetch 拉 results/*.json + samples/*.jpg + log 到 results/r2/raw/<slug>/ 并跑 `abl_compare.py --abl <slug> --name abl_c|abl_d`；评测 → `post_eval.py --slug <slug> --tag abl-c|abl-d|base2k`。
- 沙箱重启后重做：`export KAGGLE_API_TOKEN=$(cat /data/samam/secrets/kaggle_token); nohup python3 watch2.py > state/watch2.out 2>&1 &`；看实时日志 `python3 klog.py <slug> --seconds 30`；三份评测齐后 `python3 abl_cd_table.py`（→ results/r2/abl_cd_table.md）；(d) 曲线按样本数对齐 `python3 abl_compare.py --abl st-r2-abl-d-01 --name abl_d`（batch 从 run.json 自动读）。
- 若训练 kernel 非 COMPLETE：`kfetch.fetchMatching(api, 'oppenheimersith/<slug>', dsets/st-r2-abl-X01-ckpt, r'(ckpt/model_only\.pt|results/.*\.json)$')` → `kaggle datasets version -p dsets/st-r2-abl-X01-ckpt -m ... --dir-mode skip` → 把 plan 里对应 ev 条目的 deps 清空（list_commits 校 HEAD 后只改自己的 B.json）。

## 07:20Z 补充（第三次重启后实测可用的最快路径）
1. GitHub MCP `get_file_contents`（owner Nicholas022400701, repo nndl-samam, path train 或 results/r2 及子目录）→ `save_tool_result_to_file` 存 JSON。
2. `python3 train/gh_pull.py <saved.json> <dest_dir>`（先从任意目录拉到 gh_pull.py 本体；它逐条 curl download_url，token 有效期只有几分钟，列目录后立刻拉）。
3. 校验：`ls train | wc -l`（≥27）、`python3 -c "import train.ablate"`；`results/r2/raw/*/` 若缺，用 `kfetch.py` 从 Kaggle 输出重拉（COMPLETE 的 kernel 才能拉全）。
4. 重新起 `watch2.py <未终态 slug…>`；不要重推任何 kernel（铁律）。
5. **不要提交 `results/*/raw/<slug>/` 下任何文件**（调度器领地，08:45Z 规矩）；派生物放 `results/r2/` 或 `results/r2/local/`。推送用 `python3 mkpush.py <payload.json> <message> <paths…>`，它会拒绝 raw/ 路径并跑匿名正则。
