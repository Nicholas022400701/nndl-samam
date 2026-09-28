# SaMam 复现+创新 · 团队简报（重建版 v2，2026-09-27 12:25Z）
> 原 BRIEF.md 随沙箱 12:17Z 重启丢失（/data 只恢复到 ≈03–05Z 的快照）。本版由协调者按作战室与各方汇报重建；细节以作战室为准：https://app.notion.com/p/f8c10a48ec0d47acb4a5f64baa15fece 。本文件同时推到 GitHub 根目录，以后每次改动都推。

## 0. 一句话
复现 CVPR 2025 论文 SaMam（Mamba 骨干任意风格迁移，作者 README 自称 Highlight，PDF 无此词），做两类创新：组件贡献分析（消融 + ERF/风格注入分析）；另一应用（视频风格迁移时序一致性）+ 线性复杂度主张的分辨率扩展基准。

## 1. 已核实事实（上游 github.com/Chernobyllight/SaMam @ b0911ac655c208e8bcedff8d5a5c4e335c0f6577）
- 论文：CVPR 2025 pp. 28468–28478，DOI 10.1109/CVPR52734.2025.02651，arXiv 2503.15934。协议/数字见 paper/paper_facts.md（GitHub 有）。Table 1：SaMam LPIPS 0.3884 / FID 17.946 / ArtFID 26.305 / CFSD 0.2703 / 77.1 GMACs / 0.034 s / 18.50 M（512²，RTX 3090）；StyTr² 0.4992 / 25.204 / 39.285 / 0.4226 / 1283.5 G / 0.385 s / 35.39 M；AdaIN 不在任何定量表。
- 代码：torch 2.3.0/lightning 2.3.0；训练默认 200k iters、batch 8、lr 1e-4、content/style 7、λ1 70、λ2 1、embed 256、patch 8、d_state 16；`--if-identity-loss` 从未被读取；`--checkpoint` 不恢复优化器。论文 vs 代码 5 处不一致（损失权重、迭代数、裁剪、patch 记号、硬件）→ 短程训练按代码默认，报告单开"协议差异"节。
- Kaggle 镜像 torch 2.10.0+cu128 / py3.12 / T4×2（15 GB each）。**mamba-ssm 2.3.2.post1 + causal-conv1d 1.7.0 官方 wheel（cu12torch2.10cxx11abiTRUE-cp312）32 s 装好**；selective_scan CUDA vs 纯 torch maxAbs 4.6e-5、80× 快；x4 纯 torch 640² OOM → 全队默认 mamba 路径。
- 资产 dataset：oppenheimersith/st-assets（x8/x4 权重、vgg_normalised、art_inception.pth；x4 ckpt 是 style_weight 10 / batch 4 / 400k / 2 GPU 训的）；oppenheimersith/st-baselines（AdaIN、StyTR²、RAFT-Large）。数据：steubk/wikiart、awsaf49/coco-2017-dataset、lennelenne/davis2017；B 的子集 st-r2-data-01 输出 data512.tar 2.18 GB（10k+10k，512²）。
- 评测集 results/r1/eval_list.json（GitHub 有）：COCO val2017 前 20 × WikiArt 40 = 800 对。
- （A，12:55Z）R1 官方权重 800 对指标（T4，mamba 路径，st-r1-eval-01）：x8@512 LPIPS 0.4695 / FID 24.11 / ArtFID 36.89 / CFSD 0.134 / 0.133 s/张 / 256 MB；x8@256 0.4353 / 21.64 / 32.50 / 0.068；x4@512 0.5327 / 21.28 / 34.15 / 0.183 / 0.412 s；x4@256 0.4984 / 22.45 / 35.14 / 0.089。论文 Table 1（图源不同不可直比）0.3884 / 17.946 / 26.305 / 0.2703 / 0.034 s。参数量 x8 19.772 M（论文 18.50）、thop 30.65 GMACs / flop_counter 36.05（论文 77.1，口径待查）。ERF：VGG relu4_1 99% 梯度质量在 57–59 px 窗内（不随分辨率变），SaMam 编码器/整模型 99% 窗 ≈ 整图（十字形长程响应），50% 窗 13–223 px。全部数字与图在 GitHub results/r1/metrics_table.md、mech/results.md、mech/figs/。

## 2. 实验设计
- R1（A）官方权重推理复现：800 对 × x8/x4 × 256/512，LPIPS/FID/ArtFID/CFSD + VGG 损失/SSIM，参数量/MACs 对照，ERF。
- R2（B）短程训练（可续训）+ 消融：本周 pilot 去 identity loss；下周 patch 4 vs 8、SAIN→IN。
- R3（C）视频时序一致性（DAVIS 5 段 × 30 帧，RAFT warping error，SaMam/AdaIN/StyTR² + +blend、SaMam +feat）+ 分辨率 256→2048 延迟/显存/MACs + 高分辨率样例。
- R4（D，已完成）论文核实、refs.bib、LaTeX 骨架、演示提纲。

## 3. 算力与 Kaggle
- 账号 oppenheimersith；token /data/samam/secrets/kaggle_token（chmod 600；`export KAGGLE_API_TOKEN=$(cat /data/samam/secrets/kaggle_token)`；`pip3 install kaggle` 后 CLI 2.2.4）。周配额 30 GPU h，2026-10-03 00:00 UTC 刷新；12:19Z 已用 6.73 h / 剩 23.27 h。
- 区梓灏 12:58Z 提供 GitHub fine-grained PAT → /data/samam/secrets/github_pat（chmod 600；能访问其全部仓库，当全号钥匙对待，只进环境变量）；Kaggle token 与原来同一枚。两枚都出现在过聊天记录里，编排流程验证通过后请区梓灏作废重发。
- 预算：A ≤4 h，B ≤12 h，C ≤5 h。push 前查 quota，余量 <3 h 停。记账用 kernel 墙钟。
- **并发：允许 2 个并发**（08:25Z 探针实证 2 个 batch GPU kernel 同跑）。账号 RUNNING+QUEUED <2 即可 push；B 训练优先；A/C 各自同时 ≤1 个。被 `Maximum batch GPU session count` 拒 → 5 min 后重试。
- **API 限流铁律**（08:25–08:28Z 曾被 429 全面限流）：busy 只对 st- 前缀且 24 h 内活跃的 kernel 查 status（先 1 次 list）；每链每 3 min 最多 1 轮；禁止 <60 s 内循环；429/异常视为"未知"→ 等 3 min，绝不当空闲去 push；会话内手工查状态每次 ≤2 次调用。
- 单 kernel ≤9 h（上限 12 h），训练必须能续训；kernel 开 GPU + internet。API 无 cancel：kernel 一旦 push 只能等跑完或网页手停，"推新版本"不是取消。
- 🚫 禁用 Kaggle MCP（另一账号）。
- **API 取消会话（E 03:45Z 实证，kaggle 2.2.4 / kagglesdk，只用 COMPLETE 的 st-orch-test-01 试）**：`KernelsApiClient.cancel_kernel_session(ApiCancelKernelSessionRequest(kernel_session_id))` 可用；session id 不在 push / list / status / 日志响应里，但 `list_kernel_session_output(user, slug, version_label='v1')` 返回的输出文件 URL 形如 `kaggleusercontent.com/kf/<id>/...`，这个 `<id>` 就是 kernel_session_id——对已 COMPLETE 的 st-orch-test-01 用 353294609 cancel → HTTP 200 空响应；乱 id 1 → 403。`version_label` 格式 `v<N>`（'1' / 'Version 1' → 404），可按版本定位双推的旧版本。`get_kernel_session_logs_stream` 也接受 (user, slug, version_label) 或 kernel_session_id，已结束的会话返回持久化 JSON 日志（无 id）。脚本 /data/samam/orch/probe/（沙箱，不入仓）。
- **RUNNING 会话不能从输出列表拿到 id（E 03:58Z 实证，st-orch-test-02：CPU、不开网、heartbeat 240 s，协调者放行）**：03:58:06Z `KaggleApi.kernels_push` → 03:58:21Z 状态 RUNNING → 同一秒 `list_kernel_session_output(user, slug, version_label='v1')` 与不带 version_label 各调一次：files=0、log 空，没有任何 URL。`get_kernel_session_logs_stream(user, slug, version_label='v1', wait_for_logs_url_seconds=5)` 在 RUNNING 时（04:00:10Z）返回 text/event-stream 直播（`data: {"stream_name","time","data"}` 事件；读 `.content` 会阻塞到会话结束，要用 `resp.raw.read`），事件里没有 session id。kernel 内 KAGGLE_* 环境变量键：KAGGLE_API_V1_TOKEN、KAGGLE_CONTAINER_NAME、KAGGLE_DATA_PROXY_PROJECT/TOKEN/URL、KAGGLE_DOCKER_IMAGE、KAGGLE_GCP_ZONE、KAGGLE_GRPC_DATA_PROXY_URL、KAGGLE_KERNEL_INTEGRATIONS、KAGGLE_KERNEL_RUN_TYPE=Batch、KAGGLE_URL_BASE，没有 session/version 类键（CONTAINER_NAME 与两枚 token 的值未打印，是否编码 session id 未验证）。04:02Z 左右 COMPLETE 后同一 `list_kernel_session_output` 立刻返回 result.json，URL 含 kf/353474748。结论：`cancel_kernel_session` 需要的 id 只在会话结束后才暴露，**API 取消不了一个还在跑的会话**（除非 kernel 自己报出 id，未验证）；因此 `sched.py cancel` 子命令与自动取消双推旧版本两项不做（代码已本机桩测，未推 kag-sched）。没有任何调度轮看到它 RUNNING（03:55:01Z 写回的那轮在推之前结束，下一轮 ≈04:10Z）。04:0xZ 已按旧顺序登记 orch/plan/E.json（adopt:true）。脚本 t2.py / t3.py / fin.py 同上目录。

## 4. 匿名铁律（区梓灏指令，范围仅 Kaggle 内）
kernel/dataset 标题与 slug、上传代码与注释、输出中不得出现真实姓名、拼音、GitHub 账号、Kaggle 账号 nicholasooo、邮箱、学号、学校。kernel 前缀 `st-`。GitHub 私有仓库、paper/、Notion 不受限。

## 5. 其它铁律
- **基础设施铁律（区梓灏 12:35Z 原话）："沙盒是不稳定的，稳定的只有 GitHub Action 和 Kaggle Notebook；如果要长时间跑 GitHub Action，必须使用公开仓库并加装一系列防泄露加密。"** 执行：① 本机沙箱只当草稿纸——写代码、生成 kernel、临时看结果；任何"等→取→推下一个"的长流程一律不留在沙箱；② 编排迁到 GitHub Actions（公开仓库 + Secrets + 日志掩码 + 只读权限 + 私有源仓库经 PAT 检出，方案由 agent E 负责，见 §9）；③ 能进 Kaggle kernel 里做的（评测、聚合、样例图）都进 kernel；④ 过渡期沙箱链只允许跑到"推出下一个 kernel"为止，且每次 push/fetch 后立即把 state 与结果推 GitHub。
- token 不 echo、不写日志、不进 GitHub/Notion/notebook 源码。
- 只在自己目录写：A common/ mech/ results/r1；B train/ results/r2；C app/ results/r3；D paper/。上游 clone 在 /data/samam/upstream/SaMam（已由协调者 12:22Z 重建 @ b0911ac），不改 upstream。
- 不在会话里长 wait；等待用 nohup 后台链，链起来就结束本轮汇报。
- **重启韧性（12:25Z 新增，因沙箱重启丢盘）**：① 每次 push/fetch 后把 state/*.json 与 results 文本一起推 GitHub（只推自己目录）；② 链必须可从"GitHub 代码 + Kaggle kernel list/status/output"完全重建，不依赖本机残留；③ 能放进 kernel 内做的（评测、聚合、样例图）都放进 kernel，本机链只负责 push/等/fetch；④ 每轮汇报写清"若沙箱再重启，恢复命令是什么"。
- GitHub 私有仓库 Nicholas022400701/nndl-samam，GitHub MCP push_files 推 main，只推自己目录，不推权重/大文件。
- 作战室唯一事实源；各 agent 只改 §6 自己任务板与 §8 自己小节。写事实不写愿望。代码无多余空行、变量短 lowerCamelCase、每个 run 输出 JSON。
- 最终消息写清产出路径、GitHub 提交、Kaggle 链接、关键数字、未完成、GPU 墙钟；结尾附【忏悔录】与【天才的傲气】。

## 6. 决策日志
- 06:45Z 区梓灏：全面转战 SaMam；方向一搁置。
- 完整 200k 训练不可行；复现主体 = 官方权重指标复现 + 短程训练曲线；消融同协议对比。
- 07:46–08:25Z 协调者伪取消事故（幽灵 GPU 会话，多烧 0.4–0.65 h）；08:30Z 允许 2 个并发 + 限流铁律。
- **12:17Z 沙箱重启**：/data/samam 全丢（含原 BRIEF、各 state/、.venv、Kaggle 输出本地副本），三条链全灭；Kaggle 侧不受影响：st-r1-eval-01 COMPLETE、st-r3-bench-01（08:56Z push）COMPLETE、st-r2-speed-01 CANCEL_ACKNOWLEDGED（08:32Z push，疑 1800 s 超时被停，输出可能未保存）、st-r2-train-01 / st-r3-video-01 从未 push。09:00–12:20Z GPU 空转 ≈3.3 h 墙钟（不耗配额）。恢复分工见 §8。

## 7. 链接
- 作战室 https://app.notion.com/p/f8c10a48ec0d47acb4a5f64baa15fece ；GitHub https://github.com/Nicholas022400701/nndl-samam （HEAD 0671712）；上游 https://github.com/Chernobyllight/SaMam ；方向一作战室 https://app.notion.com/p/d09eda25f06f42249220a58e69acc39d

## 8. 12:25Z 恢复分工（各 agent 本轮）
- 通用：`pip3 install kaggle`；从 GitHub 用 MCP 取回自己目录（只取继续推进必需的文件，生成物如 kernels/*/main.py 用脚本重生成）；.venv 若需要自建到自己目录下（共享 .venv 已丢，A 不再负责）。
- A：fetch st-r1-eval-01 输出 → post_eval 聚合 → 填 §8 R1（对照论文 Table 1）→ 推 GitHub（含 raw JSON）。
- B（最高优先，GPU 空着）：目标 13:00Z 前推出 st-r2-train-01。speed-01 输出若丢，不要再单独跑测速：把 ≤5 min 的路径自选测速并入训练 kernel 开头，或按已知事实（mamba wheel 可用、batched_mamba 需核对 maxAbs<0.02）直接定协议。
- C：fetch st-r3-bench-01 → 选扫描实现 → gen + push st-r3-video-01（与 B 训练并行，占第 2 槽位）。

## 9. 稳定编排（agent E，12:40Z 立项）
- 目标：用 GitHub Actions（公开仓库、cron 每 15 min、workflow_dispatch）替代沙箱里的 autopilot/chain：读私有仓库 orch/plan.json（各 agent 登记的作业：kernel 目录、needH、timeoutSec、依赖、所属预算），查 Kaggle 状态（只查 st- 前缀、每次运行 1 轮）、取回已完成 kernel 的文本/JSON 输出、在槽位 <2 且余量 ≥3 h 时推下一个可运行作业，把 orch/state.json 与结果写回私有仓库。
- 防泄露：token / Kaggle 用户名 / PAT 全在 GitHub Secrets 并 ::add-mask::；公开仓库只放通用调度代码，不放项目代码、不放任何 Kaggle 用户名或 URL；私有仓库经 PAT 检出到不打印的路径，跑完 rm -rf；permissions: contents: read；只 on: schedule/workflow_dispatch（不接 pull_request，杜绝 fork 拿 secrets）；不传 artifacts/cache；actions 按 SHA 钉住；提交前自查 secret 正则；缺任一 secret 直接失败。
- **13:12Z 上线**：公开仓库 https://github.com/Nicholas022400701/kag-sched （cron */15 已开，d538bc8）；三个 secret 区梓灏 13:0xZ 已加；首轮真跑 run 36321236067 9 步全绿，日志 296 行反查用户名/token/PAT/base64 变体 0 命中；写回 nndl-samam b677ad6（含二进制 tiny.png）。作业登记：私有仓库 orch/plan.json（格式见 orch/README.md）；已在 Kaggle 上的 slug 只 adopt 不重推。**新规矩：沙箱链只允许跑到"推出下一个 kernel"，之后等/取/推一律交 kag-sched。**
- **plan 修改协议（13:25Z，因 13:12–13:15Z A/B/C 连推 plan.json 互相覆盖）**：E 改为按 owner 分文件 orch/plan/{A,B,C}.json，调度器运行时合并；各 agent 只写自己的文件，写前先读最新内容；任何共享文件推前先 list_commits 校 HEAD。
- 窄 PAT：区梓灏自行在 kag-sched Secrets 页替换 SRC_REPO_PAT，新 PAT 只需 nndl-samam Contents 读写（dispatch 走 MCP）；然后作废现在这枚宽 PAT。
- **15:50Z 自续链（e0e2711）**：cron 13:12Z 开启后 2.5 h 一次都没自启 → 改为 `workflow_dispatch` 自续链：一个 run 跑 330 min（timeout 355），每 15 min 一轮，每轮后用自己的 GITHUB_TOKEN `gh workflow run` 排好一个后继（permissions actions: write）；验证 run 36331248081（loopMinutes 35 → 330，15:54–16:27Z，3 轮写回，341 行日志用户名/token 0 命中），后继 run 5（36331404013）16:27Z 自动开跑。
- **17:45Z 断链事故（02:04Z 协调者分析）**：首个 cron run 7（36338135465，17:45:42Z）与链共用 workflow 级 concurrency group `sched`，把 pending 的后继 run 6（36333304580）顶掉（同组只留一个 pending，新的替换旧的）；e0e2711 的 dispatch 把这个非 completed 的 cron run 当成已有后继不再补发；21:45Z run 5 跑完后链死。此后 cron 只在 21:06Z（run 8，先 pending 到 21:45Z 再单轮）、23:48Z（run 9 单轮）各触发一次——13 h 内 3 次，从未按 */15；至 02:04Z 协调者手动 dispatch run 10/11 重启链之前，4 h 20 min 只有这两轮。1c38a23（16:01Z）只修了"cron run 不算后继"，没堵住"cron 顶掉后继"。
- **02:25Z 看门狗上线（kag-sched 953b7e4）**：workflow 拆成两个 job——`round`（只在 workflow_dispatch 跑，job 级 concurrency group `sched`，原全部步骤）和 `watchdog`（只在 cron 跑，group `watchdog`，不检出私有仓、不碰任何 secret、不跑 sched.py；只 checkout 公开仓 + `bash chain.sh watchdog`）；删掉 workflow 级 concurrency，cron run 再也进不了 `sched` 组，顶不掉后继。`chain.sh watchdog`：`gh run list -e workflow_dispatch` 数非 completed 的 run，0 → `gh workflow run sched.yml -f loopMinutes=330`，>0 → 打印 `chain alive` 退出，列表失败 → 不发（宁漏一次不重一条链；链内 dispatch 仍是"列表失败照发"）。run 10/11 绑定 1c38a23，新 yml 从 run 11 的后继起生效（job 级组名 `sched` 与旧 workflow 级同名，仍互斥）。**时间差**：run 10（至 ≈07:40Z）与 run 11（≈07:40–13:10Z）检出的公开仓固定在 1c38a23，跑旧 sched.py，不认 adopt 字段；新代码从 run 11 的后继（run 13，≈13:10Z；run 12 这个号被 04:34Z 的 cron 看门狗用掉了）起生效，除非先取消 run 11 再取消 run 10 重启链（run 10 的 dispatch 步是 always()，取消时会用 main HEAD 拉起新链；没拉起则看门狗下一 tick 拉）。首次 watchdog 触发：**04:34:18Z run 12（36378282720，event schedule，3f13033）success，8 s**——`round` job skipped，`watchdog` job 04:34:23Z 打印 `chain alive (2 run(s) queued or in progress)`、未 dispatch；run 10 仍 in_progress、run 11 仍 pending，无任何 run 被 cancelled，链未受影响（协调者 04:3xZ 发现，E 07:2xZ 核对 run/job/日志）。cron 从 23:48Z 到 04:34Z 间隔 4 h 46 min；自 13:0xZ 放开到 04:34Z 的 ≈15.5 h 里 `*/15` 计划 ≈61 次、实际触发 4 次（≈17:45Z、21:06Z、23:48Z、04:34Z），实际触发率极低，链不能靠它。附带事实：该 job 日志有 GitHub warning “actions/checkout@11bd719… targets Node.js 20, forced to run on Node.js 24”——钉死的 checkout v4.2.2 是 Node 20 动作，GitHub 已宣布弃用并强制在 Node 24 上跑，目前无影响；将来若停止强制兼容需换成 v5 的 SHA。另一事实：run 10 的写回一直落在 :05/:20/:35/:50 +5 s 内，唯独 03:50 那轮写回 03:55:01Z（轮内慢了 ≈5 min，原因未查——in-progress job 日志 API 读不到），chain.sh 是每轮结束后 sleep 900 s，所以之后各轮顺延到 ≈:10/:25/:40/:55。
- **铁律（协调者 02:04Z 原话）："plan 里的条目只由调度器推；要手推必须先把条目 adopt:true 提交 push 到 GitHub，再 kaggle push"**。起因：02:04–02:08Z st-r2-abl-e-01 被调度器和 B 各推了一版（协调者同时下了两个指令）。sched.py 953b7e4 起支持 `"adopt": true`：永不推，slug 一出现在账号上就接管（日志 `manual job, waiting to adopt` → `adopted (already on the account)`）；字段说明在 orch/README.md 与公开 README。
- **02:36Z 调度器两处修正（kag-sched 879f95e，B 02:35Z 读 sched.py/state.json 发现）**：① 未推出条目每轮从 plan 重读 owner/needH/timeoutSec（原先 state 只记第一次定义：abl-e-01 在 state 里是 3.1 h / 12600 s 而 plan 是 2.0 / 7200，多预留 1.1 h，CANCEL 时墙钟会按 12600 s 记；push 用的超时取自 plan，是对的）；② 已生成但未推出的续跑作业在原作业 resume 改回 false 时撤掉（st-r2-train-01-r1 7.8 h 一直是活候选，只被 B 的预算挡着；协调者 02:34Z 已删其 kernel 文件，旧代码下 blocked）。同样从 run 13（run 11 的后继）或链重启起生效。协调者 02:4xZ 决定：不重启链，run 10/11 跑完、新 sched.py 从 run 11 的后继（run 13）生效；在此之前全队禁止手推，adopt 语义的时间差不构成风险。
- **02:34:50Z 事实（协调者/B）**：调度器推 st-r2-eval-02 被 Kaggle 拒 "Maximum batch GPU session count of 2 reached"——abl-e-01 双推的 v1 幽灵会话 + v2 占满 2 槽，list 只显示 1 个忙；state 记 lastPushError / pushTries 1，每轮重试，预计 ≈03:40Z 幽灵结束后才推得上；配额 02:19→02:34Z 消耗 0.50 h = 2.0× 墙钟。kag-sched 3fe27a4：GPU push 遇到这个错误串即把本轮 GPU 槽视为满（runs[].hiddenGpu: true，日志注明"a session the list does not show"），不再逐个硬推其余 GPU 作业；该作业下轮重试（这是发现幽灵结束的唯一办法）。
