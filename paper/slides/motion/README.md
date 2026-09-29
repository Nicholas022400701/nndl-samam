# motion/ · 答辩 deck 的 Remotion 片段

三段独立组合 + 一段总组合（1920×1080 · 30 fps · H.264 · 无声），成片放到 `../media/`，由 `../assets/video/manifest.js` 挂到第 1 / 3 / 6 页；文件缺失时页面自动回退为 CSS/SVG 动画，所以 **mp4 不入仓**（成品 zip 自带）。

| 组合 | 帧 | 时长 | 用途 | 页 |
|---|---|---|---|---|
| `Title` | 0–239 | 8 s | 字母砸入 + 副标题 + 三枚贴纸 | p1 |
| `Scan` | 0–299 | 10 s | 6×6 patch 网格四方向 zigzag 扫描 | p3 |
| `Chain` | 0–359 | 12 s | 归因链：事实条 → 四条候选逐条划除 → 管线锚 | p6 |
| `Deck` | 0–899 | 30 s | `Series`：Title → Scan → Chain，供公开仓库分片渲染后本地切段 | — |

数字全部与 `../index.html` 同源（`results/r1/gap_attribution.md`、`paper/paper_facts.md`、作战室 §7 口径（定））；改数字先改 index.html 再同步这里。

## 本机渲染

```bash
cd paper/slides/motion
npm install                       # 本机若已有同版本 node_modules，可 ln -s 过来
bash tools/subset_fonts.sh        # 生成 public/fonts/DeckSans.otf（Noto Sans SC Black 子集）与 DeckMono.ttf（Liberation Mono Bold），二进制不入仓
npx remotion compositions src/index.ts
npx remotion render src/index.ts Title ../media/01_title.mp4 --codec=h264 --crf=18 --muted
npx remotion render src/index.ts Scan  ../media/03_scan.mp4  --codec=h264 --crf=18 --muted
npx remotion render src/index.ts Chain ../media/06_chain.mp4 --codec=h264 --crf=18 --muted
```

- 沙箱/无 GPU 机器加 `--gl=swangle`；没有 Remotion 自带浏览器时加 `--browser-executable=/usr/local/bin/chromium`。
- `remotion.config.ts` 里把 tsconfig 直接交给 esbuild（`tsconfigRaw`），绕开 bundler 去 `require('typescript')`（TypeScript 7 预览版没有 `sys` API 会崩）；TS 5 环境下无副作用。
- 字体：两款均 OFL 许可，可随源码包再分发；Impact / Arial Black 属微软字体不可再分发，所以视频里标题用 Noto Sans SC Black，与 deck 的 Impact 风格接近但不相同——这是有意为之。

## 公开仓库渲染（免费算力）

私有仓库的 Actions 分钟已用尽，渲染走公开的 render-farm 仓库（示例工作流 `render.yml` 不动，另加 `slides.yml`）：

1. 打包源码（不含 node_modules / out）：`tar --exclude=node_modules --exclude=out -czf /tmp/deck.tgz motion`
2. 用只存在本机与该仓库 Secrets 里的密钥 `RENDER_KEY` 加密：`openssl enc -aes-256-cbc -pbkdf2 -iter 100000 -salt -pass env:RENDER_KEY -in /tmp/deck.tgz -out /tmp/deck.enc`
3. `base64 -w0 | split -b 700000` 切成 `slides/bundle/NN.b64`，两条指纹写进 `slides/bundle/sha256.txt`（`<sha256 enc>  enc` / `<sha256 tgz>  tgz`），逐块推到 render-farm。
4. 手动触发 `slides.yml`（输入 `release_tag`，如 `deck-1`）：check（解包 + `remotion compositions` 能列出 `Deck`）→ render（2 台机器各渲 450 帧）→ assemble（concat、核 900 帧 / 1920×1080 / 30 fps、加密后发 Release、删临时分段 Release）。
5. 本机取回 `<tag>.mp4.enc` → 解密 → 核 `sha256.txt` 第一行 → 按帧切三段：`0–239 → 01_title.mp4`、`240–539 → 03_scan.mp4`、`540–899 → 06_chain.mp4`（`-c:v libx264 -crf 18` 重编码保证帧精确）。

日志只打印帧数、分辨率、指纹；密钥从不出现在仓库文件、命令行、Release notes 或任何汇报里。
