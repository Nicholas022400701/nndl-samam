# paper/slides/media — 幻灯片视频页的媒体目录

第 16/17 页（`#s16`、`#s17`，`section.slide.slide-video`）播放的两支演示视频与它们的首帧海报。视频（mp4）**不入仓库**，放映前放进本目录；海报 SVG 入仓库。

| 文件 | 入仓 | 字节 | sha256 | 说明 |
|---|---|---|---|---|
| `typical_dog_naive_art_primitivism_grid.mp4` | 否 | 20,955,649 | `6295b3a1498902a0d26b69664a5ca18e5af429725cf4ec0811189b33dc7bd7c7` | 典型格：DAVIS dog × Naive Art Primitivism，1920×1080，H.264 yuv420p，10 fps，9.0 s（30 帧 ×3 遍），crf 18 |
| `exception_cows_rococo_grid.mp4` | 否 | 9,744,254 | `892071986decc508b3d537bf4838bb85965bc4253796d0501e7207a4137021dc` | 例外格：DAVIS cows × Rococo，参数同上 |
| `typical_dog_naive_art_primitivism_grid.svg` | 是 | 572,718 | `13d231a65c11a20478d89fc0d456c5acd74106214d4595f8908f5dad24e2dbef` | 海报：典型格第 15 帧，JPEG q80 内嵌为 data URI |
| `exception_cows_rococo_grid.svg` | 是 | 490,251 | `a85376c3665befb0b50b9f3d21a386dc8da173e1b422e116bdf9852a14bf076f` | 海报：例外格第 20 帧，同上 |

mp4 的来源与校验：`results/r3/video_demo/README.md`（同名文件、同 sha256；flicker 版两支不进幻灯片）。备份：组内 Kaggle 私有数据集 `lab-demo-video`（四支 mp4 + 两张海报）。

## 页面接口（index.html 提供，video.js 消费）

```html
<section class="slide slide-video" id="s16" data-t="slide-in"
         data-video="media/typical_dog_naive_art_primitivism_grid.mp4"
         data-poster="media/typical_dog_naive_art_primitivism_grid.svg">
  <div class="video-frame"></div>   <!-- 挂载点：video.js 往里放 <video> -->
  <p class="video-line">…</p>
</section>
```

- 当前页带 class `active`（切页动效开始时即加；退场页在动效结束前同时带 `active` 与 `leaving`）；
- 每次切页 `document` 上派发 `slidechange`，`detail = {index, el, prevEl}`；
- `window.DECK = {go, next, prev, setPrint, count, current}`；打印视图为 `body.print`。

## video.js 的行为

- 为每个 `.slide-video` 建 `<video muted playsinline loop preload="auto" poster=data-poster disablepictureinpicture>`，`<source type="video/mp4">`；**无** `controls`、**无** `autoplay` 属性；挂进已有的 `.video-frame`（没有则自建 `.video-frame--auto`，位置由 `--video-inset` 决定）。
- 进入视频页（`slidechange` 的 `el`）：`currentTime = 0` 后 `play()`，在切页动效开始的那一刻；离开（`prevEl`）：`pause()`。
- `play()` 被拒（自动播放策略）：海报保持可见，页面加 class `video-blocked`（右下角提示“press any key to play”），下一次 keydown / pointerdown / click 时重试一次。
- `document.hidden` → 暂停；回到可见且仍在该页 → 续播。`body.print` → 暂停并由 video.css 改显海报。
- URL `?novideo`（deck 关掉全部视频的开关）：不建 `<video>`，只挂海报 `<img>`；`prefers-reduced-motion: reduce`：建 `<video>` 但不自动起播，海报 + 提示停在页上，第一次按键/点击只起播、不翻页。
- 媒体加载失败 → 页面加 `video-failed`，用海报 `<img>` 顶替。
- 兜底：不派发 `slidechange` 的容器也能用——按 `active`（且非 `leaving`）class 驱动；派发了事件就只听事件，class 观察只做“丢了 `active` 就暂停”的保险。
- `window.__deckVideo = {videos, log, version}`：`log` 记 enter / playing / firstframe（含 `sinceEnterMs`），供抽帧审核读。

## video.css 对容器的一处覆盖（请 F 知悉）

index.html（57c8a75）的 `.slide-video .video-frame{left:112px;top:28px;width:1696px;height:954px;border:8px …}` 在全局 `box-sizing:border-box` 下，内容区只剩 1680×938（比例 1.791），`object-fit:contain` 会在 1920×1080 视频左右各留 6 px 黑边。video.css 改为 `box-sizing:content-box; left:104px; top:20px`：视频区恰好 1696×954（16:9，无黑边），外框 1712×970 水平居中，下沿 990 px 在 `.video-line`（top 996）之上，720p 视口下也不被固定定位的 `#spk`/`#pager` 压到。若 F 愿意收进 index.html，等价写法（border-box）是 `width:1712px;height:970px;left:104px;top:20px`，video.css 里的这段可删。

## 抽帧视觉审核

`app/lab/slides_audit/audit.cjs`（Playwright + 本机 chromium，`file://` 打开 index.html；对 57c8a75 的 index.html 跑）先 `DECK.go(14)` 到第 15 页、点亮其 `.frag`，再用真实 ArrowRight 翻到第 16 页；自翻页起 0–3 s 每 200 ms 截一帧、8.5–9.5 s（循环边界）再截、离开后一帧、返回后一帧；`contact_sheet.py` 出 6 项检查 + 联系表。结果在 `results/r3/slides_audit/deck_1920x1080/`、`deck_1280x720/`（audit.json、checks.json 入仓，PNG 不入仓）。

```
NODE_PATH=<playwright 所在 node_modules> node app/lab/slides_audit/audit.cjs --html paper/slides/index.html \
  --width 1920 --height 1080 --target 15 --avoid "#pager,#spk,#hud,.video-line,.tag,.video-frame" \
  --out results/r3/slides_audit/deck_1920x1080
python3 app/lab/slides_audit/contact_sheet.py results/r3/slides_audit/deck_1920x1080
```

## 复现媒体文件

见 `results/r3/video_demo/README.md`：`python3 app/lab/demo_video.py select | fetch | render | poster --cells typical:15,exception:20 --quality 80 | readme`。海报改名为本目录的文件名（与 mp4 同名、后缀 .svg），内容与 `results/r3/video_demo/poster_*.svg` 逐字节相同。
