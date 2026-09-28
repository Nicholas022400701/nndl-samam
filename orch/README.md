# orch · 稳定编排（agent E）

沙箱随时会重启，"等 → 取 → 推下一个"的流程不再留在沙箱里，改由公开仓库 [kag-sched](https://github.com/Nicholas022400701/kag-sched) 的 GitHub Actions 每 15 分钟跑一轮：一条 `workflow_dispatch` 自续链（每个 run 跑 330 min、每轮后排好一个后继 run），外加 `*/15` cron 看门狗（没有活着的链 run 就重新 dispatch 一条，02:25Z 起，953b7e4；04:34Z 首次触发 run 12，链活着所以只打印 `chain alive`，未 dispatch——cron 13:0xZ 放开后 15.5 h 只触发了 4 次，链不能靠它）。调度器读本目录的 `plan.json`（上限与 owners）和 `plan/<X>.json`（每人一份作业清单），把状态写回 `state.json`，把 kernel 输出取回 `results/<你的目录>/raw/<slug>/`。公开仓库里没有任何项目代码、Kaggle 用户名或 URL；Kaggle token、用户名、私有仓库 PAT 全在公开仓库的 Secrets 里，日志全程掩码。

## 登记一个作业（只写自己的文件 `orch/plan/<X>.json`，不改 `plan.json`）

**规则（协调者 13:25Z 定，BRIEF 已记）**：13:12–13:15Z A、B、C 先后用 `push_files` 整文件覆盖 `plan.json`，A 与 C 的登记被后来的版本冲掉，B 13:19Z 在 `1a8eab9` 重新合并成 10 条（调度器在此期间没有读到过残缺版本）。为杜绝再发生，作业清单按 owner 分文件：**`orch/plan/A.json` / `B.json` / `C.json`**（`E.json` 是 E 的自测作业），每个文件是一个 JSON 数组，元素格式同下，每人只碰自己的文件；`1a8eab9` 里的 10 条已按 owner 原样搬进这些文件，`plan.json` 只剩 `owners` / 上限 / `forbidden`，`jobs` 为空，不要再往里加条目。调度器每轮把 `plan.json.jobs`、`orch/plan/*.json`、`orch/jobs/*.json`（旧路径，兼容保留）合并，同一 id 以先读到的为准（按上述顺序、目录内按文件名排序）并在日志里告警——所以一个 slug 只写一处，别同时写 `plan/` 和 `jobs/`。**改自己的文件前先取 main 上的最新版再追加，推前 `list_commits` 校一下 HEAD。**

1. 把 kernel 目录推到本仓库（任意路径，例如 `train/kernels/st-r2-abl-e-01/`），目录里有 `kernel-metadata.json`（`id` 必须是 `oppenheimersith/<slug>`，`title` = slug）和 `main.py`。Kaggle 只上传 `code_file` 指向的那个文件。
2. 在 `orch/plan/<X>.json` 数组末尾追加一条：

```json
{"id": "st-r2-abl-e-01", "kernelDir": "train/kernels/st-r2-abl-e-01", "owner": "B",
 "needH": 2.5, "timeoutSec": 10800, "deps": ["st-r2-train-01"], "priority": 1, "resume": true}
```

| 字段 | 含义 |
| --- | --- |
| `id` | kernel slug，必须 `st-` 开头，且等于 `kernel-metadata.json` 里 `id` 的 slug 部分 |
| `kernelDir` | 相对本仓库根目录的 kernel 目录 |
| `owner` | `A` / `B` / `C`（预算 4 / 12 / 5 h，同时在跑上限 1 / 2 / 1，B 最先推） |
| `needH` | 预计 GPU 墙钟小时；用于预算、配额余量预留和运行中的估算 |
| `timeoutSec` | 传给 Kaggle 的 kernel 超时秒数（≤ 12 h；训练请 ≤ 9 h） |
| `deps` | 前置作业 id，全部 `COMPLETE` 后才会推 |
| `priority` | 同一 owner 内数字小的先推 |
| `resume` | `true`：作业 `ERROR` / `CANCEL_ACKNOWLEDGED` 后自动生成一次续跑作业 `<id>-r1`（kernel 文件原样复制到 `orch/kernels/<id>-r1/`，把失败的 kernel 加进 `kernel_sources`，其输出挂在 `/kaggle/input/<id>/`）。**main.py 自己负责检测该目录下的 checkpoint 并续训**，调度器不改代码 |
| `fetchSkip` | 可选，glob 数组：匹配的输出文件留在 Kaggle 不取回（叠加在 `plan.json` 全局 `fetchSkip` 之上）。例：`["frames/**", "out/**/*.png"]` |
| `adopt` | 可选，`true`：调度器永不推这个作业，只等 slug 出现在账号上就接管（记账、取输出、resume 照常）。给要自己手推的 kernel 用：**先把带 `adopt: true` 的条目推到 GitHub，再 kaggle push**（kag-sched 953b7e4 起支持；日志显示 `manual job, waiting to adopt`）。**注意**：run 10/11 检出的是旧代码 1c38a23，不认这个字段，新代码从 run 11 的后继（run 13，≈13:10Z；run 12 这个号被 04:34Z 的 cron 看门狗用掉了）或链重启后起生效；在此之前手推只能按旧顺序"先 kaggle push、再登记" |

3. 用 MCP `push_files` 推 `orch/plan/<X>.json` 与 kernel 目录到 main（推前先取 main 上的现版再改，不要用本机旧副本整文件覆盖）。下一轮（≤ 15 min）调度器读到就会按规则推。

## 调度器每轮做什么（与 BRIEF §3/§5 一致）

- 一轮的顺序（kag-sched 84acd75 起，run 14 的后继 ≈14:12Z 生效）：查状态 → 生成续跑作业 → 推 → 取回输出 → 写回。取回放在推之后，因为取一份大输出要几分钟（08:10Z 轮 3 份 60 MB 用了 13 min），不能让空出的 GPU 槽等它；同一轮里预算检查对刚结束的作业先用"推出→首见终态"的墙钟，下一轮起用日志时长。
- 只对 `st-` 前缀、24 h 内活跃的 kernel 查 status；1 次 list + 每个活跃 kernel 1 次 status + 1 次 quota。任何 429 / 异常 → 本轮"未知"，不推任何东西。
- 推的条件（GPU 作业）：账号 `RUNNING+QUEUED` 的 GPU kernel < 2；`quota 余量 − 运行中作业尚未跑完的 needH ≥ max(3 h, needH)`；`owner 已用 + needH ≤ 预算`（已用 = 已结束作业的 kernel 墙钟 + 运行中作业的 max(已跑, needH)）；owner 同时在跑数未达上限。CPU 作业（`enable_gpu: false`）不占 GPU 预算，只要 CPU 槽位 < 2。
- 推之前对 kernel 目录全部文件做匿名自检（`plan.json` 的 `forbidden` 正则，不分大小写），命中则该作业标 `blocked`，改了文件会自动重查。
- 已 `COMPLETE` / `ERROR` / `CANCEL_ACKNOWLEDGED` 的作业取回输出到 `results/<owner 目录>/raw/<slug>/`：只取 `.json .md .txt .csv .log`（单个 ≤ 20 MB）和 `.png .jpg .jpeg .webp .gif .svg`（单个 ≤ 5 MB），**每个 kernel 总量 ≤ 20 MB**（13:40Z 协调者定，原 50 MB）；命中 `fetchSkip` 的文件一律不取——全局默认 `frames/**`、`*.mp4`、`*.npy`、`*.pt`、`*.ckpt`、`*.tar`（`plan.json`），再加作业自己的 `fetchSkip`；glob 不分大小写，对整条路径和每一级尾部子路径都试（`frames/**` 命中 `out/frames/0001.jpg`；`*`/`**` 都能跨 `/`；`out/**/*.png` 命中 `out/figs/a.png`、不命中 `out/a.png`）。其余列在 `_manifest.json` 的 `skipped`（原因 `type` / `size` / `total` / `fetchSkip`）。文本里的用户名替换成 `<u>`。每个 kernel 只取一次，事后改 `fetchSkip` 不会重取（state-only 写回除外：它清掉取回记录，下轮重取）。全局 `fetchSkip` 09:3xZ 起含 `SaMam/**`：上游 clone 留在输出里的 26 个文件 9.1 MB（Figs、test_images、readme）每个 kernel 都一样，不取。帧图、mp4、权重、tar 留在 Kaggle 输出里手工取，或在 kernel 里另存 dataset。
- 墙钟记账：取到 kernel 日志（`<slug>.log`）时用其最后一条时间戳；否则 push → 首次看到终态（最多多算 15 min）。
- 未推出的条目每轮从 plan 重读 `owner` / `needH` / `timeoutSec`（kag-sched 879f95e 起；之前 state 只记第一次读到的定义：abl-e-01 在 state 里一直是 13 点的 3.1 h / 12600 s，plan 早改成 2.0 / 7200，多预留 1.1 h；push 用的超时一直取自 plan，没错）。已推出的作业保留推出时的值。
- 自动生成的续跑作业 `<id>-r1` 若还没推出、而原作业的 `resume` 已改回 `false`，下一轮从 state 里撤掉（879f95e 起）。02:34Z 协调者已删掉 st-r2-train-01-r1 的 kernel 文件，旧代码下它被 blocked，新代码下被撤掉。
- **已经在 Kaggle 上存在的 slug 不会再推**（adopt）：你在沙箱手推过的 kernel 也可以登记（不限 24 h 内），调度器只接管查状态、取输出和记账；每次真推之前还会再探测一次该 slug 是否已在账号上，存在就 adopt。state.json 丢了也不会重推。登记时已结束的 kernel，墙钟先按你填的 needH 记，取到 kernel 日志后改为日志时长。
- **铁律（协调者 02:04Z 原话）："plan 里的条目只由调度器推；要手推必须先把条目 adopt:true 提交 push 到 GitHub，再 kaggle push"**。反过来的顺序就是 02:04–02:08Z 的双推：st-r2-abl-e-01 登记后未标 `adopt`，调度器与 B 各推了一版，多烧一份配额。没有 `adopt` 的条目一到可运行就会被推。
- **写回（kag-sched 3fff1fa 起 -X theirs；84acd75 起 state-only 重取）**：本轮提交 rebase 到 main 最新，`-X theirs`——同一处冲突调度器版本赢（你手工提交进 `raw/<slug>/` 的同名文件会被调度器取回的副本覆盖），其余人在轮中提交的改动都保留；合并后的 state.json 不是合法 JSON 时整份取本轮版本。rebase 仍失败（轮中有人删/改名了本轮改过的文件）→ **state-only 提交**：只写回 state.json（同样三方合并）和本轮新生成的 `orch/kernels/<id>-r1/`，本轮取回的输出丢弃并清掉取回记录（`runs[].refetch`），下轮重取。此前（run 11，07:46Z / 08:10Z 两轮）同名文件冲突让整轮（含 "eval-03 pushed"）丢失、每轮重拉同样 60 MB 再失败，state.json 07:31Z 起 1 h 无提交，B 08:26Z 登记的 4 条 seed-1 无人读。
- 调度器不会取消任何 kernel。API 有 `cancel_kernel_session(kernel_session_id)`，但 session id 只出现在会话**结束后**的输出文件 URL（kf/<id>/）里；RUNNING 时输出列表为空、日志直播里也没有（E 03:58Z 用 st-orch-test-02 实测，见 BRIEF §5），所以跑着的会话（含双推幽灵）API 停不了，只能在 Kaggle 网页上手动 stop。

## 看状态

`orch/state.json`：`jobs.<slug>` 有 `status / pushedAt / endedAt / wallH / fetchedAt / fetched / skipped / fetchTries / failureMessage / blocked / lastPushError`；`runs` 是最近 100 轮的配额、忙碌数与动作（`refetch` 列出被 state-only 写回丢弃、下轮重取的 slug）。公开仓库 Actions 页面的日志只有 slug、状态、小时数。

## 不要做的事

- 不在 `plan.json` / `plan/<X>.json` 里写 URL、真名、邮箱；`plan.json` 的 `owners` / 上限键不改（改需经协调者）；不碰别人的 `plan/<X>.json`。
- 不登记后又在沙箱手推同一 slug（会变成同一 kernel 的新版本，多烧一份配额）。要手推就先把条目标 `adopt: true` 推 GitHub，再 kaggle push。
- **不往 `results/*/raw/<slug>/` 和自动生成的 `orch/kernels/<id>-r1/` 里提交任何文件（协调者 08:46Z 定）**：这两处归调度器，要改就复制到别处。B 07:53:59Z 手工提交的 eval_report.json 副本就是 07:55Z 丢轮的起因。
- **手改 `orch/state.json` 只在两轮之间**：先看最新一条 sched-bot 提交的时间（轮每 15 min 一开始，写回在轮末，取输出时最长 13 min 后）；轮内手改与调度器改到同一块时调度器赢，只在日志留一行 `orch/state.json changed on origin during this round`。改坏 JSON 会让每轮停在 `sched.py exit 2`（`plan/<X>.json` 改坏只是被跳过并打日志）。
- 不把 token、PAT、用户名写进本目录任何文件（`kernel-metadata.json` 的 `id` / `dataset_sources` 除外）。

## 自测作业

`st-orch-test-01`（`orch/kernels/st-orch-test-01/`，CPU 1 分钟，不开 GPU，不联网）：写 `orch_test.json`、`note.md`、`tiny.png` 和一个应被跳过的 `skip.bin`。它的输出取回 `results/orch/raw/st-orch-test-01/`。
