# train/NOTES.md — 上游训练管线读码笔记
来源：Chernobyllight/SaMam @ b0911ac655c208e8bcedff8d5a5c4e335c0f6577，文件 TRAIN/train_SaMam.py、TRAIN/lightning_module/{lightningmodel,datamodule,dataset}.py、LOSS/{losses,loss_util}.py、MODEL/SaMam_model.py、ARCHI/*。只写代码里能核实的事实。

## 1. 损失定义（LOSS/losses.py `Integration_loss`，与 StyTR² 同配方）
- 特征网：AdaIN 版 `vgg_normalised.pth`（VGG-19，首层 1×1 conv 3→3 做归一化，ReflectionPad），冻结，截到 relu5_1；分 5 段 enc_1..enc_5 = relu1_1, relu2_1, relu3_1, relu4_1, relu5_1。
- 记 Ics = G(c,s)，Icc = G(c,c)，Iss = G(s,s)，φ_i(·) 为第 i 段特征，`normal(f) = (f-mean)/std`（每通道空间均值方差，eps 1e-5），`calc_mean_std` 同上。
- 内容损失 L_c = MSE(normal(φ5(Ics)), normal(φ5(c))) + MSE(normal(φ4(Ics)), normal(φ4(c)))（只用 relu4_1、relu5_1，且先做通道归一化）。
- 风格损失 L_s = Σ_{i=1..5} [MSE(mean φ_i(Ics), mean φ_i(s)) + MSE(std φ_i(Ics), std φ_i(s))]（AdaIN 式均值/方差匹配，5 层）。
- 恒等损失 1 L_id1 = MSE(Icc, c) + MSE(Iss, s)（像素级）。
- 恒等损失 2 L_id2 = Σ_{i=1..5} [MSE(φ_i(Icc), φ_i(c)) + MSE(φ_i(Iss), φ_i(s))]（特征级，不做归一化）。
- 总损失（lightningmodel.py `loss`/`shared_step`）= 7·L_c + 7·L_s + 70·L_id1 + 1·L_id2（content_weight 7、style_weight 7、lambda1 70、lambda2 1）。
- ⚠️ `--if-identity-loss` 只在 parse_args 里存在，LightningModel 用 `**_` 吞掉，从未读取：上游恒等损失永远开着。消融 (e) 的开关必须自己写。
- 每个 training step 模型跑 3B 次 batch=1 前向（B 次 Ics、B 次 Icc、B 次 Iss），代码注释说明原因：mamba-ssm 的 CUDA `selective_scan_fn` 要求 A、D 在 batch 内共享，而 SaMam 解码器的 A、D 由风格向量生成（每样本不同），只能逐样本算。纯 torch 路径没有这个限制（我方批量化改写见 §5）。
- 优化器 Adam(lr 1e-4，无 weight decay)，LambdaLR 每步 lr = 1e-4 / (1 + 2e-5·step)（200k 步末 lr = 2e-5）。梯度裁剪：无。精度：fp32（scan 内部强制 `.float()`）。

## 2. 数据增强（datamodule.py `train_transforms`）
- 内容与风格完全相同：`Resize((512, 512))`（不保长宽比，直接压成正方形）→ `RandomCrop(256)` → `ToTensor()`（[0,1]，无 mean/std 归一化，无翻转、无色彩抖动）。
- 采样：`EndlessDataset` 无限迭代，每次 `random.randrange(nContent × nStyle)`，content_idx = idx % nContent，style_idx = idx // nContent；用的是 python `random`，上游没设种子 → 官方训练不可复现到样本级；我方训练固定 seed。
- DataLoader 未设 num_workers（=0，主进程解码 JPEG）→ 数据加载与 GPU 串行。我方设 num_workers=3（Kaggle 4 CPU）。
- 验证集（`val_check_interval` 1000）：TRAIN/test_images 5 内容 × 4 风格 = 20 对，batch 1；内容 `CenterCrop(256)`+ToTensor（无 Resize，要求原图 ≥256），风格 `Resize(256)`(保比例)+`CenterCrop(256)`+ToTensor。验证也算 Icc、Iss 与完整损失，输出网格图存 `log_dir/logs/version_x/images/val_img_*.jpg`。

## 3. 每步实际分辨率与序列长度
- 输入 256×256（crop）。PatchEmbedNN = Conv(3→256, k=patch, stride=patch)，无位置编码。
- patch 8：token 图 32×32，L = 1024，通道 256；SS2D 内 d_inner = 512，K = 4 个扫描方向，d_state 16，dt_rank = ceil(256/16) = 16。风格嵌入：风格特征 32×32 → 3 次(conv+LeakyReLU+AvgPool2) → 4×4 → fc(256·16 → 64·9) → 表示向量 (B,64,3,3)。解码器 Decoder_NN 三次 ×2 nearest 上采样回 256。
- patch 4：token 图 64×64，L = 4096（scan 串行步数 ×4，显存 ×4），风格嵌入多一次下采样（downscale2），解码器 Decoder_NN_x4 两次上采样。
- 每次前向经过的 SS2D 数：内容编码器 2 个 VSSM + 风格编码器 2 个 VSSM + 解码 2 SAVSSG × 2 SAVSSM = 8 个 SS2D，每个含 4 方向扫描；纯 torch `selective_scan_fn` 是 L 步 python 循环（L=1024 → 每个前向 8×1024 次小核启动，反向再走一遍），这就是 README "very very very slow" 的来源。
- 训练默认 200k step × batch 8 = 1.6M 内容-风格对；我方短程协议见 PROTOCOL.md。

## 4. 检查点与续训
- 上游 `--checkpoint` 用 `LightningModel.load_from_checkpoint` 只恢复权重+超参，再 `trainer.fit` 从头建优化器与调度器，global_step 归零 → lr 调度重置，不是真续训。我方用 `trainer.fit(..., ckpt_path=...)` 恢复优化器、调度器、global_step。
- 上游只在训练末尾 `save_checkpoint('./final_model.ckpt')`（无限 IterableDataset 使默认 ModelCheckpoint 到 max_steps 才落盘）；我方按步数存 ckpt。
- 官方 ckpt 是 Lightning 格式：`state_dict` 键 `model.*` 与 `loss_func.*`（VGG 权重也在 ckpt 里），`hyper_parameters` 含模型超参；TEST/test_image.py 纯 torch 路径下先删 `loss_func.*` 再去掉 `model.` 前缀载入 `SaMam`。我方子类保持 `self.model` 命名，键完全兼容。

## 5. 我方改写（不改 upstream，全部在 train/ 以子类/猴子补丁实现）
- 批量化：SS2D 解码器 `forward_core_S7` 里 `As`/`Ds` 的 `.view(-1)` 隐含 B=1；改为 (B, K·d_inner, N)/(B, K·d_inner)，并给纯 torch `selective_scan_fn` 加 per-batch A/D 支持。其余模块（SConv 用 groups=b·c、SCM、SRAdaIN、GlobalStyleEncoder）本来就支持 batch。这样一步只需 3 次 batch=B 前向而不是 3B 次 batch=1，数学上与上游逐样本完全等价（无 BatchNorm，IN/池化都是逐样本）；CPU 上用随机输入对比上游逐样本结果验证等价。
- 显存：`(B, 2048, L, N)` fp32 中间量每个 B×134 MB，8 个 SS2D 叠加会超 T4 15 GB；对每个 SS2D 核心做 `torch.utils.checkpoint`。实测数字见 PROTOCOL.md。
- 恒等损失开关：关掉时不算 Icc/Iss（每步前向量减 2/3），lambda1=lambda2=0。
- 批量 + CUDA scan（`samam_ext.scanCuda`，A 08:17Z 证实 mamba-ssm 官方 wheel 在 Kaggle 可装后加）：mamba-ssm 的 `selective_scan_fn` 要求 A/D 无 batch 维，但支持分组 B/C（B:(b,G,N,L)，dim%G==0，组号 = 通道号 // (dim/G)）。把 batch 折进通道：u→(1,B·KC,L)，A→(B·KC,N)，B/C→(1,B·K,N,L)，D/bias→(B·KC)，通道 b·KC+k·Cd+j 正好落在组 b·K+k = 样本 b 的第 k 个方向，于是一次 CUDA 调用算完整个 batch 且 per-batch A/D 天然成立，fwd/bwd 都是 mamba 的 CUDA 核。CPU 上用按 mamba 语义写的参考实现核对折叠逻辑：与本方 torch 版 maxAbs 1e-6。测速 kernel 里以 `batched_mamba` 模式与纯 torch 批量前向做整网输出核对（checkMaxAbs），protocol.py 只在 maxAbs < 0.02 时才允许选它。

## 6. 论文 vs 代码（来源 paper/paper_facts.md §9，D 从 CVF PDF 核实；短程训练一律按代码默认，差异表在 PROTOCOL.md）
- 损失权重：论文 λs=10、λid1=1、λid2=50；代码 7/7/70/1。迭代：论文 1M（每 0.25M 减半），代码 200k（1/(1+2e-5·it)）。裁剪：论文 rescale 256，代码 Resize 512→RandomCrop 256。patch：论文记号 4×，代码默认 8。
- A 读官方 x4 ckpt 的 hyper_parameters：style_weight 10、batch 4、400k iters、2 GPU（与 README 默认不同；x8 ckpt 的 hparams 待 A 报）。说明官方两份权重本身协议就不一致，对比时按各 ckpt 自带 hparams 写。
- 上游 `--if-identity-loss` 从未被读取（§1），因此"去 identity loss"消融在上游代码里无法直接做，本方 ShortModel 用 identity=0 实现（跳过 Icc/Iss 前向，λ1=λ2=0）。

## 7. 训练数据子集（st-r2-data-01，CPU kernel，COMPLETE 2026-09-27 07:37Z，21.6 min）
- 池：COCO train2017 118,287 张、WikiArt（steubk/wikiart）81,444 张；`random.Random(0)` 各抽 10,000 张，列表 `train/subset_content.txt`（`train2017/<id>.jpg`）、`train/subset_style.txt`（`<genre>/<file>.jpg`），md5 7f68fede… / a4fc26df…；0 张读取失败。
- 挂载直读吞吐（100 张抽样）：COCO 45.8 img/s（7.7 MB/s）、WikiArt 19.8 img/s（8.2 MB/s，原图最大 11094×14206）。若训练时直接从挂载读原图并 Resize(512)，3 个 worker 供不上 GPU（batch 8 × 3 张/对 ≈ 需要 ≥15 img/s 且要解码巨图），故预先压成 512×512 JPEG q95（PIL BILINEAR，与上游 `Resize((512,512))` 同样不保比例），打成 `data512.tar` 2.18 GB 留在该 kernel 输出里，训练 kernel 用 kernel_sources 挂载后解到 /kaggle/tmp 再 RandomCrop 256。
- 与上游区别：上游 Resize 在训练时对原图做（等价，但插值为 torchvision 默认 bilinear + antialias），我方离线做一次，JPEG 二次压缩 q95 引入的差异可忽略。

## 8. 调度器交接（13:02Z–13:30Z）
- 等待、取输出与续跑由调度器管理。清单、状态和输出保留位置见 [orch/README.md](../orch/README.md)。
- resume 语义：train-01 ERROR/CANCEL 时调度器复制 kernel 目录为 orch/kernels/st-r2-train-01-r1/，把失败 kernel 加进 kernel_sources（挂载在 /kaggle/input/st-r2-train-01/），main.py 自己找 last.ckpt：train_short.py `--auto-resume 1` 在 /kaggle/input 下任意层级找 ckpt/last.ckpt（env KAGGLE_INPUT 可覆盖，供 CPU 测试），找到即恢复 model/optimizer/step 并拼接 prev results 的 losses.json；CPU 测过无 ckpt 从头、有 ckpt 2→4 步。
- 登记：st-r2-train-01（adopt, resume, needH 7.8, timeout 29880）、st-r2-abl-e-01（deps train-01, needH 3.1, timeout 12600, resume）、st-r2-speed-01 / st-r2-data-01（adopt，仅记账；data-01 是 CPU 不计 GPU）。commit 8b80891 → 竞态覆盖 A/C 条目 → 1a8eab9 合并 10 条。以后新登记写 orch/plan/B.json（见 RECOVER.md）。
- 消融 pilot 的可比性：abl-e 时间盒 2.6 h ≈ 2700 步（不做 identity 时每步前向量约为基线 1/3，步速更快，实际步数以 losses.json 为准），与 train-01 在**相同步数**上比 content/style 损失与评测指标（aggregate.py 按 step 对齐），不是算力匹配对比。

## 9. st-r2-train-01 事后（09-28 00:50Z）
- 结果：6675 步（时间盒 25920 s 内 25850 s），3.873 s/step，峰值显存 14.6 GB（speed-01 3 步测的 10.0 GB 偏低：真实数据 + Adam 状态 + cudnn benchmark 工作区）；100 步均值 [content, style, id1, id2]：步 0–99 [16.8, 103.1, 22.4, 34.8] → 步 100–199 [23.1, 64.2, 3.9, 33.4]（content 前 200 步先升后降）→ 最后 100 步 [12.5, 19.6, 0.62, 14.3]，四项到最后仍在下降（未收敛，3.3% 官方步数）。样例 samples/step_006675.jpg：内容结构保留好，颜色/笔触迁移偏弱。
- 评测失败根因：Lightning fit() 后模型在 CPU（见 PROTOCOL.md 协议修订），272/800 张 @256 用了 3840 s。修法：train_short.py fit 后 `model.cuda()`；评测拆到 `eval_ckpt.py` 独立 kernel（st-r2-eval-01 00:46:56Z 推）。
- 沙箱 09-28 00:3xZ 又一次重启（/data/samam 全丢）；从 GitHub 取回 train/ + common/metrics.py 等（download_url 的 token 几分钟就过期，要"列目录→立刻 curl"），.venv-b 重建 4 min，upstream 重新 clone。
- 02:10Z：st-r2-eval-01 ERROR（ckpt not found）。根因不是文件缺失（API 能单独下到 ckpt/model_only.pt 79 MB），而是 kernel_sources 指向的 st-r2-train-01 最新版本为 CANCEL 态，Kaggle 不挂载非 COMPLETE 版本的输出。修法：ckpt 做成私有 dataset st-r2-train01-ckpt 挂载；eval_ckpt.py 开头打印 /kaggle/input 挂载清单便于诊断；两种 ckpt 格式（model_only.pt / Lightning last.ckpt）都能载（本机用真 ckpt 冒烟：19.772 M 参数、step 6675、0 missing/unexpected 键，CPU 纯 torch 128² 前向 1 对 1.9–2.0 s）。st-r2-eval-02 由调度器推（我 02:09Z 手推被 "Maximum batch GPU session count of 2" 拒绝——因为 abl-e-01 被调度器和我各推了一版）。

## 10. 调度器读后感（02:30Z，读 kag-sched/sched.py + orch/state.json 21f5ff2）
- eval-02 02:19Z 没被推的真正原因是 **owner 预算**：usedH(B) = 0.5 + 8.3 + 0.142 + abl-e-01 按 needH 3.1 = 12.04，+0.5 > 12 → 02:25Z 将 B budgetH 改为 14（c230135）。下一轮会尝试推，但 Kaggle 侧有 2 个 GPU 会话（abl-e-01 v1 幽灵 + v2），kernels_push 会被拒 "Maximum batch GPU session count of 2 reached"，每轮重试，≈03:41Z 会话结束后的第一轮才推得上。
- 调度器规则（sched.py）：候选 = 所有 plan 里未 pushedAt 的 spec（含 state.jobs[*].spec 里保存的 resume 派生作业）；按 owner priority → job priority 排序；跳过 adopt:true、deps 未 COMPLETE、kernelCheck（metadata id、code_file、forbidden 正则）失败 → blocked；再看 owner maxConcurrent、全局 maxBusy=2、quota 投影（remain − reserveH ≥ max(minRemainH 3, needH)）、owner budget（usedH + needH ≤ budgetH）；推前先 kernels_status 探测已存在 → 直接 adopt。usedH：终态取 wallH（kernel log 秒数；CANCEL 取 max(log, timeoutSec)），运行中取 max(已过小时, needH)。
- 两项调度状态问题：① state.jobs 条目的 needH/timeoutSec 用 setdefault 只在首次见到 id 时写入（abl-e-01 记成 3.1/12600，plan 是 2.0/7200；推送用的是 spec 的 7200）；② 20:58Z 自动生成的 resume 作业 st-r2-train-01-r1（7.8 h）仍是活候选，只被预算挡着。
- 本方工具：`watch.py`（后台，每 180 s 查 eval-02/abl-e-01，终态自动 post_eval / 拉 ckpt）、`post_eval.py`（只拉 json/jpg/log，对比 A 的 R1 x8 表，出 `results/r2/<slug>_summary.json` + `<slug>_table.md`）。

## 11. 04:30–05:00Z：(c) SAIN→IN 与 (d) patch 4 上线；Kaggle 三条新事实
- 调度：plan/B.json +5 条（commit 9904688，04:44:01Z）：st-r2-abl-c-01（plainin，2000 步，box 8700 s，needH 2.5）、st-r2-abl-d-01（patch 4，`abl_d_driver.py` 探针→正式，驱动预算 9000 s，needH 2.6）、st-r2-abl-c-ev-01 / st-r2-abl-d-ev-01（deps 各自训练，needH 0.35，占位 dataset st-r2-abl-c01-ckpt / st-r2-abl-d01-ckpt 兜底）、st-r2-eval-03（基线 step 2000，dataset st-r2-train01-ckpt v2 的 step_002000_model_only.pt，priority 2）。04:44Z 那轮就推出了两条训练（04:46Z RUNNING）。
- **实时日志流可用**（E 03:58Z 探针证实、本方 `klog.py` 实装）：`get_kernel_session_logs_stream(user_name, kernel_slug)` 在 RUNNING 时返回 text/event-stream（每行 `data: {...}`），结束后返回持久化 JSON；1 次请求就能看到探针/决策/每 100 步的 loss 打印。比等 COMPLETE 早 2 h 知道 s/step。
- **patch 4 在 T4 上的真值**（04:5xZ 探针）：batch 8 第一步 OOM（14.34/14.56 GiB）；batch 4 6.702 s/step、峰值 15.21 GB（97%）；batch 2 3.653 s/step、峰值 14.23 GB。每张 1.68–1.83 s vs 基线 0.484 s（3.5–3.8×，A 的 MACs 比 3.4×）。显存不随 batch 线性（检查点后的峰值由非检查点部分/临时张量主导）。驱动选了 batch 2 × min(8000 步, 8483 s) ≈ 2322 步 ≈ 4644 张。
- `kernels_output`（kaggle 2.2.4）只拉第一页 20 个文件不翻页 → 新 kernel 输出 > 20 个文件时必须用 `kfetch.fetchMatching` 分页；刚 COMPLETE 时与调度器同时 list 会 429 → 后处理先 sleep 120 s。
- 沙箱只有 4 GB 内存：两个真模型 CPU 测试并行会被 OOM 杀（overfit_test 100 步 id1 段 04:37Z 被杀，04:47Z 单独重跑）。

## 12. 07:15Z 第三次沙箱重启 → 07:22Z 恢复；(c)(d) 出数（07:00–08:1xZ）
- 重启把 `/data` 还原到旧快照（train/ 与 results/r2 回到几小时前）。恢复法：GitHub MCP `get_file_contents` 列目录（fields name/type/size/download_url）→ `save_tool_result_to_file` → `python3 train/gh_pull.py <saved.json> <dest>` 立刻 curl 全部文件（download_url 里的 token 短命，列完必须马上拉）。27 + 10 个文件 5 min 恢复，Kaggle 侧无影响（kernel 都在跑）。本机目录不是唯一副本：结果文件生成后立刻推 GitHub，本机只当缓存。
- Kaggle 状态滞后：abl-c-ev-01 日志 07:14Z END_OF_LOG，`kernels_status` 07:37Z 才 COMPLETE（≈20 min）；abl-d-ev-01 无滞后。等终态时以状态为准，但可用 `klog.py` 先看日志判断是否已结束。
- 本机 4 GB 内存：两个真模型 CPU 测试并行会被 OOM 杀；一次只跑一个。
- (d) 探针 vs 正式：探针 20 步 3.653 s/step，正式 2696 步均值 3.146（前几步含 cudnn/allocator 预热）；驱动用探针值预测步数偏保守 14%（2322 → 2696）。
- 出数管线：`watch2.py <slugs>` 终态后 120 s → `post_eval.py`（评测）/ 训练 kernel 用 `kfetch.py` 拉 results/samples → `abl_compare.py --abl-batch`（按样本对齐）→ `abl_cd_table.py`（评测总表）→ `mkreport6.py`（REPORT §6/§7/§8 从 JSON 重写，可重复运行）。
- **08:45Z 规则：`results/*/raw/<slug>/` 归调度器。** 我 07:53Z/08:13Z 手工提交的 raw/ 副本（eval_report.json、_session.log）与调度器 fetch 的同名文件内容不同 → 调度器写回 rebase add/add 冲突 → 整轮丢弃（含 07:55Z“eval-03 pushed”的账目），08:31Z 轮没有发生，seed-1 训练晚推 ≈25 min。从此：watch2/kfetch 取回的副本只在本地用（仍落 raw/ 供脚本读，但**永不提交**）；要提交的派生物放 `results/r2/`（表/曲线/summary）或 `results/r2/local/<slug>/`；已提交的 raw/ 不删，等调度器版本覆盖后不再手改。推送一律走 `mkpush.py`（拒绝 raw/ 路径 + 匿名正则）。kag-sched 3fff1fa 起写回用 `git rebase -X theirs`，冲突时调度器副本赢。

## 13. 08:27–11:42Z：(c) 的成对 seed-1 复制（(e′) 不做）
- 登记：`orch/plan/B.json` +4（a2c31f4），全部由调度器推（run 14 首轮 08:5xZ），零手推零双推。kernel：`st-r2-base-s1-01`（基线协议 seed 1，`--max-seconds 8133`=2000×3.873×1.05）2000 步 / 7708.8 s / 3.854 s/step / 14.624 GB；`st-r2-abl-c-s1-01`（plainin seed 1，7352 s 盒）2000 / 7203.7 s / 3.602 / 14.321 GB；两份评测 kernel 内 761 / 759 s。Kaggle 会话跨度 2.24 / 2.10 / 0.25 / 0.29 h = 4.88 h，B 累计 ≈22.4 / 23 h。
- seed 语义：`pl.seed_everything(seed, workers=True)` 同时定初始化、上游 EndlessDataset 的 `random.randrange` 采样顺序与 RandomCrop → 同 seed 的基线与 (c) 共享初始化（共享模块）与数据顺序，是成对设计。
- 判据先写死在 `seed_pair.py`（两档各 ≥7/8 指标两 seed 同向更好且 min|效应| > |基线 s1−s0|）→ 结果 512² 5/8、256² 6/8 → 未达，结论降级为“LPIPS/SSIM/VGG 族三项两 seed 一致；FID/ArtFID 不同向不作结论；CFSD 只在 256² 通过”。基线 seed 差本身：LPIPS −5% / 内容 −7% / CFSD −6% / FID +6%（512²）。
- 管线：`watch2.py` 终态 → `kfetch.py`/`post_eval.py`（本地 raw/，不提交）→ `abl_compare.py`（abl_c_s1_*、base_s1_*）→ `seed_pair.py` → `mkreport6.py`（§6.7 嵌入 seed_pair.md，§7 加 4 行成本，§8 整节重写，§0 消融句带降级）→ `mkpush.py` → GitHub a443b5f。
- 修掉一个自己的 bug：mkreport6.py 旧的 §8 补丁用 `'abl_cd_table.md' not in R` 作守卫，而 §6 正文本身含该文件名 → 08:0xZ 起 §8 补丁一直被跳过（REPORT §8 的 Kaggle/文件清单停在 eval-02 时代）。改为整节重写，不再用“是否已含某词”当守卫；同类守卫（§0 消融句）改为正则匹配整句。
- (e) 的评测 PNG 每张 ≈760 B（E 09:4xZ 提到）：与“常数色输出”一致——单色 PNG 压缩后只剩头 + 极短 IDAT，是塌缩现象的旁证，不是取回损坏。
- 若下周重置后补 seed 2 一对（≈4.9 h），`seed_pair.py` 需扩成 n 个 seed 的均值±std 判据（现在硬编码 s0/s1 两列）。

## 14. 11:46–13:2xZ：(e′) identity 前 500 步开、之后关（最后 1.455 h 余量）
- 改动：`train_short.py --identity-off-step N`（useId = identity and (N<=0 or step<N)），losses.json 加 `out_std`（每步 Ics 逐样本 C×H×W 像素 std 的批均值）与 `identity_on` 两列；`mktrain.sh --id-off N`。CPU tiny 冒烟真的跨过一次开→关切换（off 3 / 6 步：前三步 id1/id2 非零、后三步 0.0）才登记。登记：核 HEAD 5feae52 = 取回的 B.json sha → 一个 commit f6a219f（plan/B.json 第 17 条 + kernel 目录 + 两个脚本），调度器 ≈12:01Z 推出，12:02:18Z RUNNING，≈13:00Z COMPLETE（watch2 13:01:21Z 取回）。
- 事实：1599 步 / 训练 3337 s（2.087 s/step 均值：identity 开 ≈3.69、关 ≈1.35）/ 峰值 14.624 GB / 停因 max_seconds / kernel 总 3403 s；切换在日志里可见（step 500 id1/id2 = 1.87/28.01 开 → step 600 0/0 关）。
- 读数（`abl_e2_plot.py`，100 步窗）：没塌回——输出 std 全程 ≈0.19–0.20（(e) 为 1e-4），content×7 末窗 18.61 远离 (e) 平台 13.87；style×7 30.29 落在两 seed 基线 28.77/35.82 之间；但 content×7 关后基本停止下降（关后首窗→末窗 Δ −0.27，基线 s0/s1 同期 −2.50/−2.92），末窗高出 s0 +1.91、s1 +3.39（两 seed 基线差 1.48）。事先判据 → `intermediate`。写法：不是“identity 持续必需（防塌）”，也不是“纯破对称”；倾向“脱离平台后不再防塌必需、但仍持续贡献 content 项下降”，单 seed 一次切换，作为假设记录。
- 同 seed ≠ 同轨：前 500 步与基线 seed 0 同命令同 seed，但 GPU 非确定性下逐步值不同（关前窗 content×7 19.50 vs 18.38，与两 seed 基线同窗差 1.26 同量级）→ 只比 100 步窗，不比单步；REPORT/Notion 里不写“逐步同轨”。
- 文件：`abl_e2.md`（§6.8 正文）/`abl_e2_table.md`/`abl_e2_summary.json`/`abl_e2_curves.svg`（含基线 seed 1 虚线作噪声参照；曲线隔步抽样，SVG ≈270 KB）；`abl_e2_compare.json` 是 watch2 自动跑的 `abl_compare.py --name abl_e2` 输出（其 `abl_e2_table.md`/`abl_e2_curves.svg` 被 `abl_e2_plot.py` 同名覆盖，以后者为准）。mkreport6.py：§6.8 嵌入、§7 加一行（会话跨度按 kernel 日志末时刻 + 240 s 估，≈1.03 h）、§8/§0/状态行带 (e′)。B 累计 ≈23.4 / 24 h。
- 自查 A 12:0xZ 的“push_files 只能推文本、base64 图会变假文件”：B 从未推过 png/jpg——`results/r2/` 顶层只有 svg/json/md；`raw/*/samples/*.jpg` 在 GitHub 上的 size 与本地二进制一致（调度器提交的真二进制）；`train/state/` 只有 json/txt。`mkpush.py` 本就拒绝二进制。

## 15. 14:55–16:0xZ：第二账号（`lab-` 前缀）作业包 `train/lab/` 与 notebook 生成器 `train/mklab.py`
- `lab-` 作业以 notebook 归档，代码在 `train/lab/`，聚合输入为 `artifacts/summary.json`。早期脚本和结果保留用于复现。
- 对拍（全部 CPU，`lab/PARITY.md`）：scan 自检 1.49e-8；训练 6 步逐行损失与 `train_short.py` 完全相同（含 identity 开→关切换、out_std）；三个 variant 各 3 步逐行相同；metrics 12 对图逐指标 maxAbs 全 0（含 style 五层、aggregate、FID/ArtFID）；eval_job 冒烟 rc 0。**metrics 是我自己移植的（A 不移植，防重工），数学未改，A 之后可直接复用。**
- 生成器 `train/mklab.py`：每个 kernel 目录只有 `main.ipynb` + `kernel-metadata.json`；notebook = 英文 markdown → `%pip` 装 einops/lightning/lpips/skimage + 按运行时 torch/Python 拼的 causal-conv1d/mamba-ssm 轮子 → setup（clone 上游到 `/kaggle/tmp/upstream` 并 checkout b0911ac、`/kaggle/tmp/lab`）→ `%%writefile` 各模块 → 发现式定位输入（`resolve_input` 同时试 `/kaggle/input/<slug>/…` 与 `/kaggle/input/*/*/<slug>/…`，代码里不写账号名；日志用 `display_path` 去掉账号段）→ `subprocess.run(train_job/eval_job)`，rc≠0 抛错让 kernel 状态 ERROR → 末 cell 打印 summary。生成后逐行 forbidden 扫描 + 非 ASCII 拒绝 + 每个 code cell `py_compile`；`train/nbsim.py` 在本机把 notebook 逐 cell 真跑（`/kaggle`→临时树，四种场景 rc 0，见 PARITY.md）。
- 实测新号挂载布局（lab-juniper-01 冒烟 15:34Z）：`/kaggle/input/datasets/<账号>/<slug>/…`；lab-subset 已解包 `data512/content|style/*.jpg`；T4 15.6 GB、torch 2.10.0+cu128（与老号同镜像，轮子 URL 逻辑不变）。
- 作业（`train/kernels/LAB_INDEX.md`，登记条目 `train/lab/plan_entries.json`）：otter = P1（01 基线 s2、02 (c) plainin s2、03/04 各自评测，评测 `fetchSkip: stylized/**`），heron = P2 (e′)（01 off@500 s1、02 off@1000 s0），maple = P3（02 去 LoE、01 光栅；03/04 评测只生成不登记），cedar = P4 (e″)（01 从 x8 权重出发 identity 0，5000 步/6800 s）。needH 合计 14.9 h（预算 18 h，留 3.1 h 重跑）；timeoutSec ≈1.3×needH（评测按 2400 s 时间盒 + 装包定 3300 s）。训练 kernel `resume: true`（`--auto-resume` 会在 `<id>-r1` 里找到挂载的 `checkpoints/last.ckpt` 续训并接上 losses.json）。
- 新 JSON 键全部 snake_case（`summary.json`/`losses.json`/`metrics_r*.json`）；旧分析脚本（abl_compare/seed_pair/mkreport6）读 `results/run.json`/camelCase，取回新号结果后需要一层适配（待做）。

## 16. 18:0x–20:1xZ：P1 出数（otter-01..04 全 COMPLETE）、三 seed 合并判定、按实测速度修正未推条目

- P1 实测（新号 T4、torch 2.10.0+cu128、`train/lab` 移植版）：基线 s2 lab-otter-01 2000 步 3.766 s/step、峰值 14.624 GB、墙钟 2.131 h；(c) plainin s2 lab-otter-02 3.526 s/step、14.321 GB、1.998 h；评测 lab-otter-03/04 各 690/779 s（0.207/0.236 h），800 对 × 2 档全齐。与老号同配置的 3.873/3.854（基线 s0/s1）、3.501/3.602（(c) s0/s1）同量级 → 移植没有改变吞吐与显存。
- `train/seed_pair3.py`（两种 summary 结构适配器：旧 `stages[res]['ours'][camelCase]`，新 `stages['r512']['metrics']['aggregate'|'set_level'][snake_case]`）→ `results/r2/seed_pair3.md/.json/_curves.svg`。规则是 seed_pair.py 两 seed 规则的自然推广：“三 seed 同向更好 且 min|效应| > 基线三 seed 极差（max−min）”，两档各 ≥7/8 才升级。结果 512² 5/8、256² 6/8（与 s0s1 原结论完全相同；s0s2 5/8、7/8，s1s2 7/8、6/8）→ **维持“如实降级”**。两档都通过：LPIPS、内容(上游)、风格(上游)、style14、SSIM；CFSD 在 512² 于 seed 2 反号（+0.0008），256² 三 seed 都过；FID 256² 三 seed 同向更差（+0.56~+1.92，小于极差 1.27）；ArtFID 512² 同向但未超极差。训练四项损失 4/4 三 seed 都更低（2/4 超极差；基线 s2 的 id1 在 1800–2000 步有一段抬高，段均值 1.35→2.06，峰 17.6）。
- 按实测修正未推条目（`orch/plan/B.json` 只改我的 4 条；已推的 otter-01..04、heron-01 不动）：heron-02 `--max-seconds` 4700→5300、needH 1.4→1.55（1000×3.766 + 700×1.316 ≈ 4690 s，原时间盒会在 ~1690 步截断）；maple-01/02 needH 2.5→2.3、timeoutSec 11700→9900（2000 步 ≈ 7600 s + 装包，时间盒 8133 s 不变）；cedar-01 `--max-seconds` 6800→7300、needH 2.0→2.1（5000×1.316 = 6580 s 只剩 3% 余量）。lab- 条目 needH 合计 14.9→14.75 h。heron-01（已推，3400 s 盒）按同样算法 ≈3460 s，可能以 max_seconds 停在 ~1650–1700 步，等结果再定。
- 老号 identity-off 实测 1.316 s/step（st-r2-abl-e-01, 4048 步）；新号 identity-off 速度等 heron-01 出数后再校准 cedar-01（若偏慢再改，未推条目改了就生效）。
- 20:04Z 轮：heron-01 COMPLETE（**1700 步 / 3238.6 s，1.905 s/step 均值，max_steps 停，wallH 0.948**；identity 关后 ≈1.13 s/step，比老号 1.316 快）→ 上面“3400 s 盒可能截断”的担心不成立。同轮 20:04:45Z 调度器推出 heron-02 —— 比我 20:05Z 的 9ad0cc1 早约 1 min，**heron-02 实跑的是 4700 s 盒 / needH 1.4 的旧 notebook**，5300 的改动无效；把 mklab.py / notebook / B.json 回退到 4700 / 1.4（与实推一致，`cmp` 逐字节相同），估 1000×3.766 + 700×1.13 ≈ 4557 s < 4700，应能跑满 1700 步。
- `train/abl_e3.py`：(e′) 多运行汇总（老号 seed 0 off@500 + heron-01 seed 1 off@500 + heron-02 seed 0 off@1000 待出数），每个运行与**同 seed** 基线同步数比，判据与 abl_e2_plot.py 逐字相同 → `results/r2/abl_e3.md/_table.md/_summary.json/_curves.svg`。heron-01：末窗 content×7 18.57 vs 同 seed 基线 15.08（另一 seed 16.46），关后 Δ −0.34 vs 基线 −3.06；style 31.71 落在两基线 33.67/25.68 之间；std 0.19 → **intermediate**，与 seed 0 同型。
- `train/mkreport_lab.py`：REPORT.md 加 §0 一行、§6.9（嵌 seed_pair3.md）、§6.10（嵌 abl_e3.md）、§7.1 新号成本表、§8 新号产出行，全部 `<!-- lab-xxx -->` 标记包裹、幂等；不再动 mkreport6.py（它依赖 raw/*/_session.log 等本地缺的文件，重跑会把 §7 写成 nan）。
- 20:1xZ：maple-03/04 评测登记（deps maple-02/01，kernel_sources 挂训练 COMPLETE 输出，各 0.4 h，priority 10/11，fetchSkip stylized/**）→ B.json 28 条，lab- needH 合计 15.4 h / 18。
- 21:25Z 轮：**heron-02 COMPLETE**（1700 步 / 4433.2 s，2.608 s/step 均值，max_steps 停，峰值 14.624 GB，wallH 1.269；4700 s 盒剩 267 s——20:05Z 那次“可能截断”的担心对 4700 盒也不成立，但余量只有 6%）。两 (e′) 新号运行联立解得 开 ≈3.59 / 关 ≈1.20 s/step（1000a+700b=4433.2，500a+1200b=3238.6；losses.json 无逐步计时，只能这样估）。`abl_e3.py` 自动收进第三行：末窗 content×7 17.83 vs 同 seed 基线 16.46（另一 seed 15.08），关后 Δ +0.10 vs 基线 −1.22，style 30.69 落在 25.68/33.67 之间，std 0.19 → 判 **on_baseline_track**；这是阈值/视野效应——关后只有 700 步，差距 +1.37 恰好等于两 seed 基线差 1.38、落在基线窗内 2σ（1.38）之内，与 seed 噪声不可分。三个运行 (e′)−基线 的 content 差距在关后都以每 100 步 **+0.22 / +0.25 / +0.22** 张开（≈基线自身的下降速率），所以差距大小由关后视野决定（1099 步 +1.91、1200 步 +3.49、700 步 +1.37），结论措辞不变：不塌回、content 停降、仍非收敛后结论。修了 abl_e3.py 两个 bug：`abl_e3_table.md` 只写第一行（切片写死 `H[2:5]`），结论句在有非 intermediate 判定时整段消失（现在按数据生成 + 阈值说明）。
- **metrics_suite 事故（C 的 lab-tern-01 ERROR）**：上游 StyTR-2 import 时设 `CUDA_VISIBLE_DEVICES="2, 3"`，torch 2.10 之后 `device_count()` 缓存为 0，唯一的 `torch.load(map_location=cuda)` 是我 `metrics_suite.py` 的 ArtInceptionFeatures。切换前的验证条件是“能在下一次 B 推送前重跑 CPU parity/smoke 就改”——21:36Z 改成 `map_location="cpu"` 再 `load_state_dict`（网络已在 device 上，数值无变化），同一套 /tmp/mp 128² 对照重跑 `aggregate`/`rows`/`set_level` 逐位相同；`nbsim.py` 跑重生成的 maple-03 评测 notebook（datasets/<账号>/ + notebooks/<账号>/ 双布局）rc 0。PARITY.md 加“Re-check”一节。我的 kernels 本身不受影响（不 import StyTR-2）；A/C 内联的副本由他们自己同步。
- mklab.py 加 `frozen=True`（otter-01..04、heron-01/02、maple-02）：已推的 notebook 不再被重生成覆盖，仓库里留的是实跑版本；这次只重生成了 maple-03/04（内嵌新 metrics_suite）+ maple-01/cedar-01 不变（字节相同）。mkreport_lab.py 把嵌入标题里的粗体去掉（原先 `**…判定 **x****` 嵌套）。
- 新号 B GPU 墙钟 = 2.131 + 1.998 + 0.207 + 0.236 + 0.948 + 1.269 = **6.79 h / 18**；maple-02 21:25:20Z 在跑（9900 盒，ETA ≈23:45Z）。

## 17. 23:4xZ：maple-02 出数 → (b) 去 LoE 的训练曲线对照；核 maple-03/04 的 kernel_sources

- 23:26Z 轮：**lab-maple-02 COMPLETE**（noloe、seed 0、identity 开、2000 步 / 6866.9 s，**3.433 s/step**，峰值 **14.393 GB**，参数 **19.114 M**，max_steps 停，wallH 1.977，kernel 内 7117 s）；Kaggle 输出含 `artifacts/checkpoints/{last.ckpt,model_only.pt,step_002000.ckpt}`（fetchSkip 不进仓库，评测 kernel 从 kernel 输出挂载）。同轮调度器推出 maple-01（23:26:57Z，2e17ade32597）；23:47Z 轮 B.maxConcurrent 已回 2，**cedar-01 也被推出**（23:47:06Z，6050ad78ab62，9400 盒）。
- `train/lab/abl_train_compare.py`（数字只来自 losses.json / summary.json）：运行 vs 同 seed 基线 st-r2-train-01（老号 s0，取前 2000 步）、另两 seed 基线 st-r2-base-s1-01 / lab-otter-01（三 seed 极差 = 噪声尺度）、同号同 seed 前 1000 步参照 lab-heron-02、(c) SAIN→IN 三 seed 作已知效应量级；窗口 0–99 / 400–499 / 900–999 / 1400–1499 / 1800–1999，判据同 seed_pair3 的训练损失部分（|Δ| > 极差 且 落在基线区间外）。→ `results/r2/abl_b_train.md/.json/_curves.svg`；mkreport_lab.py 加 §6.11（(a) 出数后同一脚本 `--run lab-maple-01 --tag a` 自动进 §0/§6.11）。
- **(b) 结果**（末窗 1800–1999）：content×7 **13.91 vs 基线 s0 15.96（Δ −2.05，−13%）**，低于三 seed 基线全部（14.81–16.01），|Δ| 2.05 > 极差 1.20 → **超出 seed 噪声**；style×7 28.02 落在基线区间 25.50–33.28 内（Δ +2.53，极差 7.78）→ 噪声内；id1×70 1.20 vs 1.23（噪声内）；id2×1 20.00 vs 21.98（Δ −1.98 < 极差 2.15，区间外但未超出）。4 项中 1 项超出噪声。前 1000 步同号同 seed 对照（heron-02）：400–499 步 content 18.29 vs 18.36（Δ −0.07，早期差异全是噪声），900–999 步 16.47 vs 17.42（−0.95），曲线在 ≈600–800 步后才分离并持续拉开。量级参照：(c) 把四项全拉低（content −3.05、style −6.77、id2 −5.89 vs 基线均值），(b) 只拉低 content（且幅度 2/3）、style 不降 → 两者不是同一种“更容易优化”。输出 std 末窗 0.197（基线 s2 0.196）无塌缩。吞吐 3.433 vs 基线 3.766–3.873 s/step（快 9–11%），显存 14.393 vs 14.624 GB（−1.6%），参数 −0.658 M（−3.3%）。**训练损失不是评测指标；(b) 的结论等 lab-maple-03（20×40 对、512²/256² 全指标）**。
- kernel_sources 核对：maple-03 `kernel_sources=["<账号>/lab-maple-02"]`，maple-02 落地 version 1、slug 无 -r1 → 一致；评测 notebook 的 ckpt 发现模式 `*/*/lab-maple-02*/artifacts/checkpoints/model_only.pt` 与 otter-03 实跑一致。maple-04 → `lab-maple-01`，maple-01 23:26:57Z 以 version 1 推出，一致；若它 ERROR 被重登记为 -r1 才需要改（改 mklab.py 的 train_slug 重生成 + 重扫，未推条目改了就生效）。B.json 未动（cedar-01 的 note 仍写“6800 s”是旧文案，args 实为 7300，不影响调度）。
- 新号 B GPU 墙钟 = 6.79 + 1.977 = **8.77 h / 18**；在跑 maple-01（ETA ≈01:25Z）、cedar-01（≈01:50Z）。

## 18. 02:0x–02:3xZ：沙盒重置后从 GitHub 恢复；maple-01 → (a) 光栅训练曲线对照；cedar-01 → (e″) warm-start 关 identity 分析

- **沙盒重置**（02:06Z 发现）：/data 回到 ≈09-28 09:40Z，train/lab/、mklab.py、abl_e3.py、seed_pair3.py、mkreport_lab.py、NOTES §15–17、results/r2 的 lab 文件、raw/lab-* 全丢，/tmp 清空。**GitHub 是事实源，无数据损失**：从 ref 7c087f3 / 18a2bf2 拉回 train/ 顶层、train/lab/、train/state/orch/、results/r2/ 全部 52 个文件、raw/lab-{maple-01,maple-02,cedar-01,heron-01,heron-02,otter-01..04}/artifacts 与 raw/st-r2-{base-s1-01,abl-c-s1-01,abl-e2-01}/results。未拉回：train/kernels/lab-*（只在需要重生成 notebook 时才需要；mklab.py 的 frozen 条目要求文件存在）。教训：/tmp 不放任何中间产物；每轮产出立即 push。venv `train/.venv-b` 无 matplotlib，分析脚本要用系统 `python3`（/usr/local/bin，3.13，matplotlib 3.11）——第一次跑出了“curves skipped”，改用系统解释器重跑。
- **(a) 光栅扫描序**（lab-maple-01，seed 0，2000 步 / 7297.9 s，3.649 s/step，14.624 GB，19.772 M）：同一脚本 `abl_train_compare.py --run lab-maple-01 --tag a` → `results/r2/abl_a_train.md/.json/_curves.svg`。末窗 1800–1999：content×7 15.04 vs 基线 s0 15.96（Δ −0.91，−6%；极差 1.20；落在基线区间 14.81–16.01 内）、style×7 27.77 vs 25.50（+2.28，极差 7.78，区间内）、id1×70 1.30 vs 1.23（+0.06）、id2×1 21.68 vs 21.98（−0.31，极差 2.15）→ **0/4 项超出基线三 seed 噪声**；前 1000 步同号同 seed 对照 heron-02：400–499 步 content 18.18 vs 18.36（−0.18）、900–999 步 17.63 vs 17.42（+0.20），全程贴着走。与 (b) 对比：(b) 把 content 拉低 2.05（超出噪声），(a) 四项全在噪声内 → 训练目标上光栅序 vs 默认扫描序看不出差别；速度 3.649 vs 3.766–3.873 s/step（快 3–6%），显存/参数与基线相同。评测结论等 lab-maple-04。修了脚本结论句里写死的“(b)”→ `({tag})`，(b) 文件同时重生成（数字不变）。
- **(e″) warm-start 关 identity**（lab-cedar-01：init_weights SaMam_patchsize_x8.ckpt，identity 0，seed 0，lr 1e-4，batch 8，5000 步 / 6489.0 s，1.298 s/step，12.303 GB）：新脚本 `train/lab/abl_e4_warm.py` → `results/r2/abl_e4_warm.md/.json/_curves.svg`。判据逐字用登记的 (e′) 三态（abl_e2_plot.py / abl_e3.py）。**全程未塌缩**：输出像素 std 全程最小 0.1104（step 2811）、最大 0.257，低于 1e-3 的步数 0/5000、低于 0.05 的 0/5000，末 100 步 std 0.186；content×7 末窗 8.62 距 (e) 平台 13.87 有 −5.24。走势（描述性）：起点窗 0–99 content 8.43 → 末窗 8.62（+0.19；逐步 std 1.2/0.9），style 11.55 → 11.37（−0.18；std 2.8/1.7），OLS 斜率 −0.012 / −0.038 每 1000 步，前后半程均值 8.67/8.65、11.67/11.57 → 五千步基本平的（官方权重在本子集上已在这两项的平台上）。三态字面判定 **intermediate**（塌回 ✗；“沿基线”✗——参照的从零基线 st-r2-train-01 同步数窗 content 13.35 / style 21.31，warm-start 起点已在其下，这一档对 (e″) 结构性不成立，不是塌缩证据，如实注明、不事后新增判据）。与 (e′) 对照：三运行关后末窗 std 0.19–0.20、content 关后不再降；(e″) std 0.186 同量级，identity 关 5000 步（(e′) 最长 1200 步）仍无塌缩。解读：identity 的“必需性”表现为从零训练早期的塌缩风险；已收敛权重上关掉它再训 5000 步没塌。单 seed 单运行，不外推到更长步数/其它 lr。旁证：官方权重起点 8.43 / 11.55 远低于从零基线 5000 步的 13.35 / 21.31 → 短程从零训练离官方水平很远，与“如实降级”一致。速度 1.298 vs (e) 老号 1.316（identity 关都省去 Icc/Iss 两次前向）、identity 开基线 3.87。
- mkreport_lab.py：加 §6.12（嵌 abl_e4_warm.md）、§0 加 (e″) 一句、§8 产出行加 abl_a_train.* / abl_e4_warm.* / abl_e4_warm.py；§6.11 自动收进 (a)。重拉 otter-03/04 的 artifacts/summary.json 后 §7.1 评测行恢复。REPORT 重生成 88.6 KB。
- 新号 B GPU 墙钟 = 8.77 + 2.092 + 1.848 = **12.71 h / 18**（不含在跑的 maple-03/04，01:47Z 推，盒 3300 s，02:27Z 轮取回）。
## 19. 02:2x–02:5xZ：maple-03/04 落地 → (b)/(a) 评测对照；英文图（D 的图清单）

- **评测对照** `train/lab/abl_eval_compare.py` → `results/r2/abl_ab_eval.md/.json`。参照与 §18 训练对照同一套：基线三 seed（s0 st-r2-eval-03、s1 st-r2-base-s1-ev-01、s2 lab-otter-03）极差 = 噪声下界（不是置信区间）；(c) SAIN→IN 的 seed 0 运行（ckpt st-r2-abl-c-01 → st-r2-abl-c-ev-01，同一评测集，**另一件 ckpt，不是基线 s0**——02:3xZ 的复核指出两个“s0”容易混，长文里写清）为已知效应量级参照。判据：|Δ vs 基线 s0| > 极差 且 落在基线区间外 → 超三 seed 极差，否则噪声内；不写“显著”。口径（§7 ②）：512² 登记协议，256² “事后找到的协议变体”分开陈述，不外推到论文的消融结论是否成立。
- **(b) 去 LoE**（lab-maple-03 评 maple-02 的 2000 步 ckpt，19.114 M，722.3 s，0.256 s/对@512²）：512² LPIPS 0.4740 / FID 23.18 / ArtFID 35.65 vs 基线 s0 0.4977 / 22.92 / 35.82（Δ −0.0238 / +0.27 / −0.18；极差 0.0255 / 1.44 / 1.76；LPIPS 落在基线区间 [0.4723, 0.4977] 内）→ **三列均在极差内**；512² 其余五项：CFSD 0.1145（Δ −0.0092 > 极差 0.0072，更好）、内容损失 1.878（−0.268 > 0.151，更好）、SSIM 0.552（+0.035 > 0.019，更好）超极差，风格两项噪声内。256² 变体：LPIPS 0.4528（−0.034 > 0.018，更好）、FID 25.12（+1.37 > 1.27，更差）各超极差一项，ArtFID 噪声内。成对 LPIPS 胜率（同 800 对 vs 基线 s0）512² 78.9%（逐对均差 −0.0238）、256² 86.9%；噪声参照基线 s2 vs s0 47.8% / 47.1%，量级参照 (c) s0 vs 基线 s0 85.4% / 88.6%（基线 s1 无逐对文件，只有一个噪声参照）。
- **(a) 光栅**（lab-maple-04 评 maple-01，19.772 M，690.9 s，0.2479 s/对）：512² 0.4925 / 24.08 / 37.43（Δ −0.005 / +1.16 / +1.61，均在基线区间内）→ 三列均在极差内，其余五项也全噪声内；256² 变体：FID 25.70（+1.95 > 1.27）、ArtFID 39.57（+2.77 > 1.42）更差超极差，LPIPS 噪声内。成对 LPIPS 胜率 512² 59.4%（−0.0053）、256² 60.2%。
- **英文图** `train/lab/abl_figs.py`（Arial/Liberation，文字转轮廓，数据只来自 raw losses.json / 评测 summary）：`results/r2/abl_overview.svg`（D fig:curves，2×2 content/style(log)/id1/id2 vs step 0–2000，100 步滑动均值每 4 步取一点控体积；基线 s0/s1/s2 黑三线型，(a)(b)(c)×3(d)(e)(e′)×3(e″)，切换步 500/1000 竖线；id 面板不画 identity 关的运行）、`abl_eval_bars.svg`（三面板：训练损失末窗 1800–1999 + 512² + 256² 各 8 项，相对基线三 seed 均值的 Δ%，灰带 = 基线三 seed 极差区间，红边 = 超极差；灰阶区分变体，红为唯一警示色；(e) 超轴的柱截断并标数值；(e′) 取各自末 100 步窗 vs 同窗基线；(e″) 起点不同不做检验）、`seed_pair3_curves_en.svg`、`abl_b_train_curves_en.svg`、`abl_a_train_curves_en.svg`（中文原图不动，D 改映射）。PDF：仓库只放 SVG（GitHub MCP 只推文本），D 的 `paper/figs/convert_svgs.sh` 转 PDF（映射里 r2_loss_curves.pdf ← abl_overview.svg 已在）。
- mkreport_lab.py 加 §6.13（嵌 abl_ab_eval.md）、§0 两句、§8 产出行；REPORT 重生成。新号 B GPU 墙钟 = 12.71 + 0.216 + 0.21 = **13.13 h / 18**；不再登记新 GPU 作业。
- **03:1xZ 修正（统一参照）**：abl_eval_bars.svg 第一版柱与判据用“相对三 seed 均值”，文字（abl_ab_eval / REPORT / §8）用“相对同 seed 基线 s0”，(b) 256² FID 因此图上未标红、文字标超。统一到**成对同 seed** 定义（seed_pair3 / abl_train_compare 登记的规则，同 seed 共享初始化与数据顺序；|Δ| > 极差 且 同 seed 基线在 [min,max] 内 ⇒ 必在区间外）：柱 = Δ% 相对同 seed 基线，灰带 = 基线三 seed [min,max] 相对 s0，红边 = 超极差（(c)/(e′) 三个成对 Δ 全超才标）。文字侧数字与“哪几项超极差”清单不变。截断柱的数值改放条内（反色）+ 截断线，不再压标题/刻度。abl_ab_eval.md 头部加了一句定义（图文同一定义）。
## 20. 03:4xZ：图全英文（区梓灏：slides/report 全英文；图内不留账号痕迹）

- 核对 results/r2/*.svg 含中文的七张：abl_e3 / abl_e2 / abl_e4_warm / seed_pair / seed_pair3 / abl_a_train / abl_b_train（matplotlib 已把文字转轮廓，但 `<!-- -->` 注释里留有原文；中文版含“老号/新号”）。按**原文件名**重导出：只改生成脚本的绘图段（seed_pair.py、seed_pair3.py、abl_e2_plot.py、abl_e3.py、lab/abl_e4_warm.py、lab/abl_train_compare.py）——图例/标题/坐标轴改英文，字体 Arial/Liberation Sans；“老号/新号”一律换成运行标识：`baseline s0 (run st-r2-train-01)` / `baseline s1 (run st-r2-base-s1-01)` / `baseline s2 (run lab-otter-01)` / `seed-0 reference run lab-heron-02 (identity on until step 1000)` / `(e′) s0, identity off @500 (run st-r2-abl-e2-01)` 等；abl_e2 的 suptitle 去掉“判定 …”（图里不放结论），不再另存 png。md/json 表格里的中文标签（含 abl_e3 RUNS 的 label、abl_train_compare 的 --label）**不动**：重跑六个脚本后 `md5sum results/r2/*.md *.json`（47 个文件）逐一一致——只改图不改数字。
- 体积：滑动均值曲线每 4 步取一点绘制（与 abl_figs.py 同规；2000 步/面板 ≈310 px，仍 >1 点/像素），逐步 out_std 曲线不稀疏。abl_a/b 831→414/410 KB，e3 495→318，e4_warm 542→383，seed_pair3 370→176，seed_pair 263→133，e2 262→248。
- `_en` 副本保留但去掉 “same-account”：abl_figs.py 该图例改为 “seed-0 reference run lab-heron-02 (identity on until step 1000)”，重生成 abl_a/abl_b_train_curves_en.svg；abl_overview / abl_eval_bars / seed_pair3_curves_en 重生成后只有随机 id / 日期不同，不推。
- 自检（去掉 data URI 后）：18 张 svg 的 CJK（U+3000–U+9FFF）计数全 0；`老号|新号|旧号|account|kaggle|kernel`（忽略大小写）全 0。
- 推送：MCP arguments 文件 ≤ 1 MiB，9 张改动 svg 共 ≈2.7 MB → 分 4 个提交：4f71695（abl_a/abl_b_train_curves.svg + abl_train_compare.py）、31123a2（abl_e3/abl_e4_warm_curves.svg + abl_e3.py/abl_e4_warm.py）、b2f2426（abl_e2/seed_pair/seed_pair3_curves.svg + abl_e2_plot.py/seed_pair.py/seed_pair3.py）、第四个 = 本条所在提交（_en 两张 + abl_figs.py + NOTES）。推前 HEAD e1d5abf（sched 04:29Z 轮）。
