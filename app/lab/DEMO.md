# 演示路径（app/lab/DEMO.md）

三条路径按需要的算力从零到 GPU 排列；现场只挑一条主线、留一条兜底。所有数字只引 `results/` 里的文件，演示材料里不出现账号与人名。

| 路径 | 需要什么 | 时长 | 演示的是什么 |
|---|---|---|---|
| A · 离线放映 | 一台能开 Chromium/Chrome 的机器，不联网、无 GPU | 幻灯片两页各 9 s 循环 | 视频风格迁移的时间稳定性（真帧 mp4）+ 图像风格迁移多分辨率对比图（静态） |
| B · 有网现场跑 | 组内 GPU notebook 环境（T4 级 GPU、有网） | ≈4–5 min 出全部结果 | 官方权重 + 两个短程 checkpoint 在 4 内容 × 3 风格 × 3 分辨率上的对比网格与时延表 |
| C · 本机 CPU 单图 | 只要 CPU + torch（CPU 版） | 512² 一张 ≈ 60 s（2 vCPU） | 一次真实推理：内容图 + 风格图 → 输出（含三联图） |

## A · 离线放映（幻灯片 + mp4，无 GPU 无网）

**材料**

- 幻灯片自包含包 `results/r3/slides_bundle.zip`（`paper/slides/` 全部 + `media/` 里的 mp4；zip 不入仓库，由组内传递；解压后直接开 `paper/slides/index.html`，不需要本地服务器）。
- 视频页有两页，用 `section.slide.slide-video` 标出（页号随幻灯片版本变，不要背页号）：
  1. **典型格** dog × Naive\_Art\_Primitivism —— `media/typical_dog_naive_art_primitivism_grid.mp4`：input / SaMam / SaMam+blend / StyTR² / AdaIN 五流并排，标签是各流的 warping error 均值与当前帧对的值；
  2. **例外格** cows × Rococo —— `media/exception_cows_rococo_grid.mp4`：唯一 StyTR² > AdaIN 的格。
- mp4 的字节数 / sha256 / 帧来源见 `results/r3/video_demo/README.md`；另有两支 "flicker"（单流帧差热图）版本不进幻灯片，只作备用直观图。
- 没有 mp4 时幻灯片自动显示海报（`media/*.svg`，与 mp4 同名），不会出现空框。

**操作**

- 打开 `index.html` → 全屏（F 或浏览器全屏）→ 方向键翻页。进入视频页即从第 0 帧起播、循环，离开即停，回来重新从 0 起；没有播放条、点不到视频。
- 浏览器拒绝自动播放时页面右下角会提示 "press any key to play"，按任意键即播（这一下不翻页）。
- 要完全不放视频（只放海报）：`index.html?novideo`。打印视图（P）自动换成海报。
- 抽帧审核结果（1920×1080 与 1280×720 两种分辨率，首帧 20 / 16 ms，循环边界无黑帧，离页暂停）在 `results/r3/slides_audit/deck_*/checks.json`。

**说数字（来自 `results/r3/raw/lab-tern-03/artifacts/summary.json` 的 `runs[]`，warping error 越低越稳）**

| 格 | Input | SaMam | SaMam + flow blend | StyTR² | AdaIN |
|---|---|---|---|---|---|
| dog × Naive\_Art\_Primitivism（典型） | 0.00080 | 0.00758 | 0.00170 | 0.01250 | 0.02052 |
| cows × Rococo（例外） | 0.00058 | 0.00043 | 0.00011 | 0.00246 | 0.00152 |

逐格（15 格 = 5 序列 × 3 风格）：SaMam 最低 15/15；StyTR² < AdaIN 14/15（例外即 cows × Rococo）；每种方法 +blend 都低于自身平面流 15/15。

**静态兜底（无视频也能讲的图，全部入仓库）**

- `results/r3/raw/lab-tern-02/artifacts/grids/overview_{256,512,1024}.jpg`：首行风格图，列 = content + 3 风格 × 3 模型（official / step 6675 / step 2000），每张 1920×1068；
- `results/r3/raw/lab-tern-02/artifacts/grids/full_1024_*.jpg`：官方权重 1024² 全分辨率样张（2 张）；
- 幻灯片里同一批图的内嵌版在 `paper/slides/assets/tern02_overview_{256,512,1024}.svg`。

## B · 有网现场跑（组内 GPU notebook 环境，≈4–5 分钟）

**跑什么**：`app/kernels/lab-tern-02/main.ipynb`（由 `python app/build_notebook.py lab-tern-02` 从 `app/lab/` 重新组装；notebook 自带 `lab/` 源码 cell，不需要 clone 本仓库；上游 SaMam 代码与选择性扫描 CUDA 轮子在运行时联网取得，钉在固定 commit）。它加载三个 checkpoint（官方 x8、短程 step 6675、step 2000），对 4 张内容 × 3 张风格在 256² / 512² / 1024² 各做一次风格化，输出：

- `artifacts/grids/overview_{256,512,1024}.jpg` 对比网格 + 2 张 `full_1024_*.jpg`；
- `artifacts/summary.json`：每格的 `full_ms` / `content_only_ms` / VGG content & style 距离，按模型 × 分辨率的均值表，checkpoint 的 `global_step` / 参数量 / 加载状态。

**需要挂载**：组内三个私有数据集——权重（官方 x8 checkpoint + VGG）、短程训练 checkpoint、图像子集（`data512/content`、`data512/style`）。路径由 `lab/environment.py` 扫描发现，不写死。

**时长与算力口径（上一次实跑，T4）**：notebook 内 225.6 s（其中选择性扫描 CUDA 轮子安装 75 s），会话墙钟 272.9 s；GPU 墙钟记 0.076 h。现场每跑一次都记入组内 GPU 预算，排练不是免费的。无 GPU 时自动退到纯 torch 扫描，能出图但慢 30–40×（CPU 干跑过），不适合现场。

**改参数**：最后一个 cell 的 `demo_job.main(demo_job.DemoConfig(content_count=4, style_count=3, resolutions=(256, 512, 1024), style_resolution=512, seed=7))`——改 `seed` 换图、改 `resolutions` 缩时长（去掉 1024 约省一半）、`CHECKPOINTS` 表换模型；形状不合的 checkpoint 记 `status: incompatible` 跳过，不会崩。

**上一次的数字（`results/r3/raw/lab-tern-02/artifacts/summary.json`，12 格均值，风格图固定 512²）**：官方 x8 时延 512² full 113.7–114.9 ms / content-only 85.0–85.8 ms，1024²（风格 512²）full 355 ms；VGG content / style 距离 256² 0.910 / 1.181、512² 0.923 / 0.877、1024² 1.083 / 0.804；step 6675 = 官方的 content ×1.58 / style ×1.80（512²），step 2000 = ×2.11 / ×2.85。

平台侧的具体步骤（推送、状态查询、取回输出）放在 `app/NOTES.md` 的"演示 notebook 平台步骤"一节，不写在这里。

## C · 本机 CPU 单图推理（≈60 s / 512²）

```
python app/lab/infer_cpu.py --checkpoint <官方 x8 checkpoint> --content <内容图> --style <风格图> \
       --out out.jpg --triptych out_triptych.jpg [--size 512] [--threads 2] [--upstream <上游代码目录>]
```

- 依赖：python3、torch（CPU 版即可）、torchvision、Pillow；上游代码缺省时自动 clone 到 `tmp/SaMam`（钉在与作业相同的 commit），`SamamModel(..., use_cuda_scan=False)` 走纯 torch 选择性扫描。
- checkpoint 严格加载：missing / unexpected 均为 0，参数 19,772,007，`global_step` 200000，patch 8（与 GPU 作业里读到的一致）。
- 实测（2 vCPU、torch 2.14.0+cpu、单线程、512²）：建模 0.62 s、`set_style` 17.24 s、`stylize` 41.65 s，**合计约 60 s**；stdout 打一段 JSON 报告（时间、加载报告、输出路径）。样张在 `results/r3/cpu_demo/`（不入仓库）。
- 现场建议：先在讲前跑好一张放着，讲到时再现场起一张，60 s 里正好讲两句原理；`--size 256` 约 15 s，可作应急。

## 三条路径的取舍

- 主线用 A：零风险、可反复、有真帧视频；数字都在 `results/` 里。
- B 只在网络与 GPU 都确认可用时做，且提前一小时预热一次（轮子安装、数据集挂载各有一次性开销）；出图后把 `artifacts/` 的网格投出来与 A 的静态图对照。
- C 是"证明模型真能跑"的最低成本方案，任何笔记本都行；不要用它讲速度——CPU 数字与论文的 GPU 时延不可比。
