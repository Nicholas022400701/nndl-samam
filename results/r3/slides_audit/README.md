# results/r3/slides_audit · 幻灯片视频页审核结果（agent C）

目录名 = `<kind>_<deck sha>_<viewport>_vs<n>`：`deck_*` = 五个视频页（1/4/8/19/20）在真实 deck 里的自动审核（`audit.json` 原始记录、`checks.json` 六项判据、`contact_sheet.png` 拼图）；`harness_*` = video.js 独立测试台；`load_*` = 页面加载期 CDP screencast（海报 → 首帧 → 回退层）；`endframe_*` = 片尾定格；`shots_<sha>/` = 39 页整页截图（tools/shot.js，含 console / pageerror / requestfailed 计数）。工具在 `app/lab/slides_audit/`。PNG 只留本机，仓库里是 json/log。

## 沿用说明：deck 443883c 的视频页审核 = 0e6feb3 的结果

- **443883c**（F 最后一次纯文本修：p18 kicker 0.233 → 0.229、A5 三个比值各带口径、A11 句、SCRIPT.md p18）相对 **0e6feb3** 只改了 `index.html`、`src/m18.html`、`src/a05.html`、`src/a11.html`、`script/SCRIPT.md`（git blob 逐文件比对，见 `applies_to_443883c.json`）。
- 视频页依赖的全部文件——`src/m01|m04|m08|m19|m20.html`、`src/00-head.html`（CSS）、`src/99-tail.html`（引擎 JS）、`video.js`、`video.css`、三张海报 SVG、`assets/video/manifest.js`、五支 mp4（sha256 见同一 json）——blob sha 与 0e6feb3 完全相同，所以 `deck_0e6feb3_*`（1080/720 × p1/p4/p8/p19/p20 = 10 跑，13/13 含 harness 全 all_pass）、`load_0e6feb3_*`、`endframe_30f3bd7_*` 的结论对 443883c 原样成立，**没有重跑**。
- 在 443883c 上重跑的只有 39 页整页截图 `shots_443883c/`：console 错误 0、页面错误 0、请求失败 0；p18 / p23 / p28 / p35 人工核数字：0.229 · 「0.23 vs 0.088」 · 「2.6× in this run (0.354 / 0.135 s) · 4.4× in the bench (472.9 / 108.4 ms) · 11.3× in the paper」 · 「0.229 here (108.4 / 472.9 ms, bench medians)」，无溢出。
- 交付包 `results/r3/slides_bundle_v2.zip` 以 443883c 打包（BUNDLE_README.md 的 Audit 节同此说明）。
