# results/r3/slides_audit · 幻灯片视频页审核结果（agent C）

目录名 = `<kind>_<deck sha>_<viewport>_vs<n>`：`deck_*` = 五个视频页（1/4/8/19/20）在真实 deck 里的自动审核（`audit.json` 原始记录、`checks.json` 六项判据、`contact_sheet.png` 拼图）；`harness_*` = video.js 独立测试台；`load_*` = 页面加载期 CDP screencast（海报 → 首帧 → 回退层）；`endframe_*` = 片尾定格；`shots_<sha>/` = 39 页整页截图（tools/shot.js，含 console / pageerror / requestfailed 计数）。工具在 `app/lab/slides_audit/`。PNG 只留本机，仓库里是 json/log。

## 沿用说明：deck 443883c 的视频页审核 = 0e6feb3 的结果

- **443883c**（F 最后一次纯文本修：p18 kicker 0.233 → 0.229、A5 三个比值各带口径、A11 句、SCRIPT.md p18）相对 **0e6feb3** 只改了 `index.html`、`src/m18.html`、`src/a05.html`、`src/a11.html`、`script/SCRIPT.md`（git blob 逐文件比对，见 `applies_to_443883c.json`）。
- 视频页依赖的全部文件——`src/m01|m04|m08|m19|m20.html`、`src/00-head.html`（CSS）、`src/99-tail.html`（引擎 JS）、`video.js`、`video.css`、三张海报 SVG、`assets/video/manifest.js`、五支 mp4（sha256 见同一 json）——blob sha 与 0e6feb3 完全相同，所以 `deck_0e6feb3_*`（1080/720 × p1/p4/p8/p19/p20 = 10 跑，13/13 含 harness 全 all_pass）、`load_0e6feb3_*`、`endframe_30f3bd7_*` 的结论对 443883c 原样成立，**没有重跑**。
- 在 443883c 上重跑的只有 39 页整页截图 `shots_443883c/`：console 错误 0、页面错误 0、请求失败 0；p18 / p23 / p28 / p35 人工核数字：0.229 · 「0.23 vs 0.088」 · 「2.6× in this run (0.354 / 0.135 s) · 4.4× in the bench (472.9 / 108.4 ms) · 11.3× in the paper」 · 「0.229 here (108.4 / 472.9 ms, bench medians)」，无溢出。
- 交付包 `results/r3/slides_bundle_v2.zip` 以 443883c 打包（BUNDLE_README.md 的 Audit 节同此说明）。

## v3：deck 9a1f2d8 的视频页全部重跑（不沿用）

- **9a1f2d8**（F 的 v3 文案 + 修回 443883c 的三处比值）相对 0e6feb3 改了 16 个文件（清单见 `applies_to_9a1f2d8.json`）：`src/00-head.html`（p20 第二行说明 `.video-note` 的 CSS）、`src/99-tail.html`（引擎自检）、`src/m16|m18|m20|m23|a05|a10|a11|a15.html`、`index.html`（blob 261963a9）、`script/SCRIPT.md`、两张 grid 海报 svg、`media/README.md`、`README.md`；两支 grid mp4 也换成 v3（`8a8a1f44…` 20,984,835 B / `a0b5df74…` 9,767,594 B，帧、数字、分辨率、时长不变，图例卡多了风格图）。CSS、引擎和两支片子都变了，所以这次**什么都不沿用**：
  - `deck_9a1f2d8_{1920x1080,1280x720}_vs1..5`：p1/p4/p8/p19/p20 × 两种视口 = 10 跑，**10/10 all_pass**；`harness_9a1f2d8_*` 3/3 all_pass（合计 13/13，逐条见 `deck_9a1f2d8_run.log`）。p20 的第二行说明与视频框零重叠；p1/p4/p8 的 cover 裁切带与 0e6feb3 相同（124–761 / 7–1073 / 288–925）。
  - `load_9a1f2d8_{p1,p1_720,p8_deeplink,p1_novideo,p1_missing_clip}`：**5/5 pass**（`load_9a1f2d8_run.log`）；海报 → 首帧交接的均值差 0.66 / 0.87 / 0.72（0–255），有片子时回退层从不出现，`?novideo` 和缺文件时回退层出现并在动。
  - `shots_9a1f2d8/`：39 页整页截图（含片子，`?x`）：**errors 0**（console 错误/警告 + pageerror + requestfailed 合计），23 个主页面词数全部在限内（p23 恰好 30）；p16 / p18 / p20 / p23 / p28 / p34 / p35 人工核数字：1.12 / 0.83 / 0.93 · 0.229 · p20 两行说明完整可读 · 「ratio 0.23 vs 0.088」 · 2.6× / 4.4× / 11.3× 各带口径 · cows × Rococo 方框（1.2093 / 1.0536 / 1.1307，0.00043 / 0.00246 / 0.00152，input 0.00058） · 「0.229 here (108.4 / 472.9 ms, bench medians)」；无溢出、无裁切。
- 时间线备注：十跑 deck 审核是在 F 的提交落地前几分钟、用仓内 src/ 重建的 index.html 跑的（目录标签当时叫 v3pre，落地后确认 blob 与 9a1f2d8 的 index.html 完全相同 = 261963a9，目录随即改名为 9a1f2d8；`.log` 里残留的 `deck_v3pre_*` 路径即此）。
- `burst_report.py` 修正一处判据缺陷：deck 首次绘制的那一帧（空白文档 → 页面底色 → 落地页）此前只从「交接前」窗口里排除，没有从「交接 ±250 ms」窗口里排除；这次机器加载快，首绘落进了窗口，第一轮 p1 / p1_720 / p8_deeplink 报出 jump_at 227.66 / 227.69 / 12.39 的假失败（交接本身 0.66 / 0.87 / 0.72）。修正后两个窗口都跳过首绘及其之前的帧（`first_paint_frame_index` 记入 report.json），五个 load 检查全部重跑。0e6feb3 的旧结果不受影响（当时首绘在窗口之外）。
- 09-29 10:01Z 共享机回滚到 09-28 快照：本机 `results/r3/slides_audit` 下所有 PNG（0e6feb3 / 443883c 的拼图与截图）丢失，仓库里的 json / log 完好；`paper/slides`、`app/lab/slides_audit` 已按 51709d7 → 9a1f2d8 的 tree 逐 blob 恢复并核对（79 + 9 个文件全部一致），五支 mp4 由 sha256 核回。
- 交付包 `results/r3/slides_bundle_v3.zip` 以 9a1f2d8 打包：86 个文件（79 个 git blob 逐一核 sha1 + 五支 mp4 STORED + BUNDLE_README.md + SHA256SUMS），35,734,125 B，sha256 `fbc96c63f12ee59b86158a0644df301d67152204146f0668abd55d3b3730da2c`；解包后 `sha256sum -c SHA256SUMS` 85/85 OK，`check_cjk` 0；README 副本 `results/r3/slides_bundle_v3.README.md`。
