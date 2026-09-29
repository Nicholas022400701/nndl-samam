# 答辩 deck · SaMam 复现 / 归因 / 消融 / 视频·效率（AI3003 NNDL）

粗野派（brutalist）HTML 幻灯片，**纯 HTML/CSS/JS，零外部依赖**（无 CDN、无网络字体），`file://` 直接放映。
20 页，计划 13:40，五位讲者（Speaker 1–5 占位，分配未定）。

## 1. 放映

1. `git clone` 本仓库（deck 用相对路径引用 `../../results/…`、`../../mech/…` 的图，**必须在 clone 里打开**）。
2. 用 Chrome / Edge / Chromium 打开 `paper/slides/index.html`（Safari/Firefox 可放，换页动效略有差异）。
3. 按 `F` 全屏。舞台固定 1920×1080，按窗口等比缩放；1280×720 不破版。
4. 讲者机建议：另开一个窗口按 `N` 看讲稿与计时（备注面板显示本页计划时长、累计计划、实际已用）。

### 键位

| 键 | 作用 |
|---|---|
| `→` `Space` `PageDown` `Enter` / 点击 | 下一步（先走完本页分步动效，再换页） |
| `←` `PageUp` `Backspace` / Shift+点击 | 上一步 |
| `Home` / `End` | 首页 / 末页 |
| `N` | 讲者备注面板（要点 + 计时 + 下一页标题） |
| `P` / `Esc` | 打印视图（每页一屏、无动效、全部分步展开）；浏览器打印时自动进入，`@page` 已设 1920×1080 |
| `A` | 自动播放（默认 3.5 s 一步，`?auto=2000` 改间隔）——用于录整套 deck 备份视频 |
| `F` | 全屏 |
| `?` / `H` | 键位帮助 |
| URL `#n` | 定位第 n 页（换页时自动更新） |
| URL `?novideo` | 禁用全部视频（只用 CSS/SVG 回退） |
| URL `?all` | 打开时展开首页全部分步 |

系统 `prefers-reduced-motion: reduce` 时，换页/分步/计数/描画全部退化为即时显示，视频不自动播放。

## 2. 视频（`media/`，mp4 一律不入仓，**成品 zip 自带**）

| 文件 | 用在 | 来源 / 归属 |
|---|---|---|
| `media/typical_dog_naive_art_primitivism_grid.mp4` + 同名 `.svg` 海报 | 第 16 页（视频页，典型格） | C 交付：DAVIS dog × Naive Art Primitivism，1920×1080 / 10 fps / 9.0 s |
| `media/exception_cows_rococo_grid.mp4` + 同名 `.svg` 海报 | 第 17 页（视频页，例外格） | C 交付：cows × Rococo |
| `media/01_title.mp4` · `03_scan.mp4` · `06_chain.mp4` | 第 1 / 3 / 6 页的嵌入片段 | Remotion 组合 `Title` / `Scan` / `Chain`（`motion/`，公开仓库 Actions 渲染） |

**视频页接口（第 16/17 页，播放逻辑归 C 的 `video.js` / `video.css`，本目录只放容器）**

```html
<section class="slide slide-video" data-video="media/<文件名>.mp4" data-poster="media/<文件名>.svg">
  <span class="tag">…</span>
  <div class="video-frame"></div>   <!-- 挂载点：1696×954（16:9）居中，left 112 / top 28，粗黑边框；<video> 用 object-fit:contain 不裁切 -->
  <p class="video-line">一行句子</p> <!-- 视频内已有标题与 Legend，页内不叠字 -->
</section>
```

- `index.html` 的 `<head>` 引 `<link rel="stylesheet" href="video.css">`，`<body>` 末引 `<script src="video.js"></script>`；这两个文件与 `media/` 归 C。
- 翻页脚本在**每次当前页变化时**派发 `document.dispatchEvent(new CustomEvent('slidechange', {detail: {index, el, prevEl}}))`（首屏也派发一次，`prevEl` 为 `null`），当前页在切页动效**开始时**即带 class `active`。`video.js` 靠这两样控制 play / pause（自动播放、隐藏控件、循环、缺文件时挂 `data-poster`）。
- 第 1/3/6 页的 Remotion 片段由 `assets/video/manifest.js` 管理：文件缺失时自动回退为 CSS/SVG 动画，`?novideo` 可整体禁用。

## 3. Remotion 动画（`motion/`）

见 `motion/README.md`：三段组合 `Title` / `Scan` / `Chain`（1920×1080、30 fps、H.264、每段 ≤ 20 s）与一段总组合 `Deck`（三段顺序拼接，供 GitHub Actions 公开仓库分片渲染后本地按时间切段）。
本地渲染示例：

```bash
cd paper/slides/motion && npm install
bash tools/subset_fonts.sh   # 生成 public/fonts/（Noto Sans SC Black 子集 + Liberation Mono Bold，OFL；二进制不入仓）
npx remotion render src/index.ts Title ../media/01_title.mp4 --codec=h264 --crf=18 --muted
npx remotion render src/index.ts Scan  ../media/03_scan.mp4  --codec=h264 --crf=18 --muted
npx remotion render src/index.ts Chain ../media/06_chain.mp4 --codec=h264 --crf=18 --muted
```

## 4. 每页主张 · 讲稿要点 · 计时

| # | 讲者 | 计划 | 主张（一句话标题） | 讲稿要点 |
|---|---|---|---|---|
| 1 | Speaker 1 | 0:20 | 标题页（唯一出现姓名的页） | 一句话开场；报分工顺序 |
| 2 | Speaker 1 | 0:45 | 512² 不复现、256² 落入容差、赢 LPIPS 不赢 FID/ArtFID | 先结论再三问→R1/R2/R3 |
| 3 | Speaker 1 | 0:55 | SaMam 是什么：线性复杂度的全局感受野，风格经 S7/SAIN/SConv 注入 | 指扫描动画；埋"论文 vs 代码超参不同"伏笔 |
| 4 | Speaker 1 | 0:40 | 44 个 kernel、两账号、调度器：可审计流水线 | 五步流水线；20×40=800 张、N_r=40 伏笔 |
| 5 | Speaker 2 | 0:45 | 官方 x8@512² 三列全在论文行外 | Δ 全出预注册容差；参数量对得上→差在别处 |
| 6 | Speaker 2 | 1:00 | 差幅不同量级：四条候选逐层排除 | (2)(4)(3@512²) 排除；(1) 未判定；管线锚 |
| 7 | Speaker 2 | 0:45 | 256² 变体三列落入容差、CFSD 不符 | 事后变体需作者确认；quartz-06：解释不了 StyTR² 行 |
| 8 | Speaker 2 | 0:30 | ckpt 自述 200k/400k 步 vs 论文 1M | 配置差是事实；是否解释差距不判定 |
| 9 | Speaker 3 | 0:50 | 同协议三图源：赢 LPIPS（40/40），不赢 FID/ArtFID | 成对差 800 对；"不占优"而非"最差" |
| 10 | Speaker 3 | 0:35 | ERF：VGG 团 / SaMam 十字 / StyTR² 底噪 | 只描述形状与尺度，不推因果 |
| 11 | Speaker 3 | 0:50 | (c) SAIN→IN 三 seed 部分指标更好，判据 5/8 如实降级 | 照抄报告措辞；2000 步 = 官方 1% |
| 12 | Speaker 3 | 0:45 | (e) 从头去 identity 塌缩；中途去掉不塌回 | 破对称措辞；(e″) B 正式判定待出 |
| 13 | Speaker 4 | 0:35 | (a)(b) 512² 评测三列在三 seed 极差内；(b) 训练 content −13% | 不写"无影响"；(d) 只作趋势 |
| 14 | Speaker 4 | 0:50 | 视频 warping error 15/15 段最低 | +blend 再降 4×；风格差 7×→只主张排序 |
| 15 | Speaker 4 | 0:50 | 效率：斜率成立、比值不成立 | 参数量对上、MACs 口径对不上；无 mamba-ssm 慢 34× |
| 16 | Speaker 4 | 0:25 | 演示 · 典型格 dog × Naive Art（视频页） | 视频自带标签与 Legend；讲排序 SaMam < StyTR² < AdaIN |
| 17 | Speaker 4 | 0:20 | 演示 · 例外格 cows × Rococo（视频页） | 唯一 StyTR² > AdaIN；SaMam 低于输入帧 |
| 18 | Speaker 5 | 0:50 | 方法学：判据先写死、双账号、隐藏会话、CUDA_VISIBLE_DEVICES | 每个数字可追溯；tern-01 根因讲 20 s |
| 19 | Speaker 5 | 0:30 | 局限 + 短程重训网格（"1%" 长什么样） | 诚实列出；按键翻分辨率 |
| 20 | Speaker 5 | 0:40 | 结论 + 分段表 | 三句结论各 15 s → Q&A |

讲者分段建议：Speaker 1 = p1–4（2:40）· Speaker 2 = p5–8（3:00）· Speaker 3 = p9–12（3:00）· Speaker 4 = p13–17（3:00）· Speaker 5 = p18–20（2:00），合计 13:40，每人 ≥ 2 分钟。每页 `data-time` 可改，备注面板自动重算累计。

## 5. 数字来源规则与"待填"

- HTML 中**每个数字旁**有 `<!-- src: 仓库路径 @commit -->` 注释；口径以作战室 §7「口径（定）」与 §8 为准，不加码。
- 姓名只在第 1 页；其余页 Speaker 1–5 占位；不含学号、邮箱、账号名。
- 图片全部自包含在 `assets/`（`method_overview.svg` / `erf_cdf.svg` / `abl_e3_curves.svg` / `abl_eval_bars.svg` 为 `mech/figs/`、`results/` 同名文件的拷贝；`q04_/q05_comparison_grid.svg`、`tern03_blackswan_cubism_f015.svg`、`tern02_overview_256/512/1024.svg` 为 C 交付的内嵌 JPEG SVG）。放映时零网络请求。
- 待替换块（页面上以虚线框"待填"标出）：第 13 页 (a)(b) 256² 明细（B 长文推后）；第 12 页 (e″) B 正式判定；第 18 页"双账号"条目措辞待组长定。

## 6. 自检

`node tools/shot.js [输出目录] [?novideo]` 用本机 Chromium（需 playwright 可解析）对 20 页逐页截图 1920×1080（分步全部展开）并打印控制台报错数；两轮自检截图 `s01.png … s19.png`（PNG 不进仓库）。最近一轮：20 页，控制台 JS 报错 0；`?novideo` 下资源 404 仅 `video.css` / `video.js`（C 推后消失）。
