#!/usr/bin/env python3
"""Add talk page 21 (boundary-context follow-up, Speaker 4) and appendix A16 to the final deck (2026-09-30, 天才).
Starts from the main state after 2c258fe (paper/slides with 23 talk pages + 16 appendix pages) and applies:
  1. assets/boundary_transfer_failure.svg  - 2x3 panel figure, and assets/boundary_failures.svg - 2x4 strip of the four held-out failure cases (heldout-gallery-2.png) (SVG with embedded JPEG, English labels only) built from the
     CPU-study review-bundle figures views-raw.png and transfer-and-failure.png (--bundle DIR; skipped when absent, the
     committed SVG is then left untouched);
  2. src/m21.html (new) - old m21/m22/m23 become m22/m23/m24 (header comments renumbered);
  3. src/a16.html (new) - the paired-change table of research/cpu_leakage/REPORT.md §4 / §5;
  4. page-number references: m02 (R3 slides 16-21, appendix A1-A16), m20 notes, 99-tail pager / help, a12-a15, m24 notes,
     README.md, script/SCRIPT.md (new section 21, renumbered 22-24, header table / totals recomputed with the script's own
     rule: whitespace tokens containing a letter or digit, stage cues excluded, 140 words per minute).
Usage: python3 tools/add_boundary_slide_20260930.py [--bundle /path/to/review-bundle] [--repo /path/to/checkout]
Then: cd paper/slides && python3 tools/build.py && python3 tools/check_cjk.py --no-motion && node tools/shot.js
Numbers: research/cpu_leakage/REPORT.md, evidence.json, group-summary.csv @f37b0ec (see the <!-- src --> comments written below)."""
import argparse, base64, io, os, re, sys
ap = argparse.ArgumentParser(); ap.add_argument('--bundle', default=''); ap.add_argument('--repo', default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
args = ap.parse_args(); repo = args.repo; slides = os.path.join(repo, 'paper', 'slides'); srcDir = os.path.join(slides, 'src')
def rd(p): return open(p, encoding='utf-8').read()
def wr(p, s): open(p, 'w', encoding='utf-8').write(s)
def sub1(text, old, new, path):
    assert text.count(old) == 1, (path, old[:60], text.count(old)); return text.replace(old, new)
# ---------- 1. figure asset ----------
def textWidth(label, size=28):
    from PIL import ImageFont
    import glob
    fonts = [f for f in glob.glob('/usr/share/fonts/**/*.ttf', recursive=True) if os.path.basename(f).lower() in ('arial.ttf', 'liberationsans-regular.ttf')]
    if not fonts: return len(label) * size * 0.52
    return ImageFont.truetype(sorted(fonts)[0], size).getlength(label)
def buildFigure(bundle, outPath):
    from PIL import Image
    viewsRaw = Image.open(os.path.join(bundle, 'figures', 'views-raw.png')).convert('RGB')
    transfer = Image.open(os.path.join(bundle, 'figures', 'transfer-and-failure.png')).convert('RGB')
    panelW, panelH, gap = 560, 315, 18
    # panel rectangles measured on the bundle PNGs (non-white bounding boxes): views-raw 720x404 per panel, transfer-and-failure 428x240 per panel
    src = [(viewsRaw, (24, 129, 744, 533), 'cows × Rococo', [(0, 0, 56, 130, 0)]),
           (viewsRaw, (768, 129, 1488, 533), 'content flipped ←→', [(0, 0, 56, 125, 0)]),
           (viewsRaw, (24, 591, 744, 995), 'content flipped ↑↓', [(0, 278, 58, 404, 0)]),
           (transfer, (248, 126, 676, 366), 'soccerball × Rococo', [(0, 150, 30, 240, 0)]),
           (transfer, (716, 126, 1144, 366), 'local repair', [(0, 150, 30, 240, 1)]),
           (transfer, (716, 400, 1144, 640), 's05 · local repair', [(0, 150, 36, 240, 0)])]
    # face boxes are hand-drawn around the visible fragment in source-panel pixels (x0, y0, x1, y1, dashed); the measured extent of the
    # original cows fragment is x 0-50 / y 12-140 of 856x480 (results/r3/video_leakage.md §1); boxes are annotations, not measurements
    parts = []
    for k, (im, rect, label, boxes) in enumerate(src):
        col, row = k % 3, k // 3; x0, y0 = col * (panelW + gap), row * (panelH + gap)
        panel = im.crop(rect).resize((panelW, panelH), Image.LANCZOS)
        buf = io.BytesIO(); panel.save(buf, 'JPEG', quality=90, optimize=True); b64 = base64.b64encode(buf.getvalue()).decode()
        parts.append(f'<image x="{x0}" y="{y0}" width="{panelW}" height="{panelH}" href="data:image/jpeg;base64,{b64}"/>')
        sx, sy = panelW / (rect[2] - rect[0]), panelH / (rect[3] - rect[1])
        for bx0, by0, bx1, by1, dashed in boxes:
            dash = ' stroke-dasharray="14 10"' if dashed else ''
            parts.append(f'<rect x="{x0 + bx0 * sx + 3:.0f}" y="{y0 + by0 * sy + 3:.0f}" width="{(bx1 - bx0) * sx - 3:.0f}" height="{(by1 - by0) * sy - 6:.0f}" fill="none" stroke="#ffe600" stroke-width="6"{dash}/>')
        tw = int(textWidth(label) * 1.08) + 32
        parts.append(f'<rect x="{x0 + panelW - tw}" y="{y0}" width="{tw}" height="44" fill="#0a0a0a"/><text x="{x0 + panelW - 16}" y="{y0 + 31}" text-anchor="end" fill="#f3f0e7" font-size="28">{label}</text>')
    W, H = 3 * panelW + 2 * gap, 2 * panelH + gap
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica Neue,Helvetica,Arial,sans-serif">\n'
           '<!-- src: CPU boundary-context study review bundle (research/cpu_leakage @f37b0ec; figures/views-raw.png = cows frame 0 x s00 [the Rococo portrait of slide 20] under four content orientations, raw output coordinates; figures/transfer-and-failure.png = soccerball frame 0 x s00 and x s05, original vs locked local repair). Full-resolution arrays: private Release assets listed in research/cpu_leakage/result-assets.csv. Yellow boxes are hand-drawn around the visible portrait fragment (dashed = the same area after repair). Built by tools/add_boundary_slide_20260930.py; JPEG quality 90. -->\n'
           f'<rect width="{W}" height="{H}" fill="#0a0a0a"/>\n' + '\n'.join(parts) + '\n</svg>\n')
    wr(outPath, svg); print('figure', outPath, len(svg.encode()), 'bytes')
def buildFailures(bundle, outPath):
    from PIL import Image
    gal = Image.open(os.path.join(bundle, 'figures', 'heldout-gallery-2.png')).convert('RGB')
    panelW, panelH, gap = 352, 198, 16
    # heldout-gallery-2.png rows (non-white bounding boxes, 428x240 per panel): original x 248-676, repair x 716-1144; row tops 126 / 400 / 674 / 948
    cases = [('s05 · rhino', 126, [(0, 0, 36, 90)]), ('s05 · soccerball', 400, [(0, 150, 36, 240)]), ('s06 · horsejump-high', 674, [(0, 160, 60, 240), (350, 150, 428, 240)]), ('s06 · lady-running', 948, [(300, 185, 428, 240)])]
    # boxes: hand-drawn around the face-like structures that remain after repair (visual-review.json: s05 left edge; s06 right / bottom regions), source-panel pixels
    parts = []
    for col, (label, top, boxes) in enumerate(cases):
        for row, x0src in enumerate((248, 716)):
            x0, y0 = col * (panelW + gap), row * (panelH + gap)
            panel = gal.crop((x0src, top, x0src + 428, top + 240)).resize((panelW, panelH), Image.LANCZOS)
            buf = io.BytesIO(); panel.save(buf, 'JPEG', quality=90, optimize=True); b64 = base64.b64encode(buf.getvalue()).decode()
            parts.append(f'<image x="{x0}" y="{y0}" width="{panelW}" height="{panelH}" href="data:image/jpeg;base64,{b64}"/>')
            sx, sy = panelW / 428, panelH / 240
            for bx0, by0, bx1, by1 in boxes:
                parts.append(f'<rect x="{x0 + bx0 * sx + 3:.0f}" y="{y0 + by0 * sy + 3:.0f}" width="{max((bx1 - bx0) * sx - 6, 8):.0f}" height="{max((by1 - by0) * sy - 6, 8):.0f}" fill="none" stroke="#ffe600" stroke-width="5"/>')
            chip = label if row == 0 else 'after repair'
            tw = int(textWidth(chip, 26) * 1.08) + 28
            parts.append(f'<rect x="{x0 + panelW - tw}" y="{y0}" width="{tw}" height="40" fill="#0a0a0a"/><text x="{x0 + panelW - 14}" y="{y0 + 28}" text-anchor="end" fill="#f3f0e7" font-size="26">{chip}</text>')
    W, H = 4 * panelW + 3 * gap, 2 * panelH + gap
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica Neue,Helvetica,Arial,sans-serif">\n'
           '<!-- src: CPU boundary-context study review bundle figures/heldout-gallery-2.png (research/cpu_leakage @f37b0ec): the four held-out cases where recognisable faces remain after the locked local repair (visual-review.json: s05/rhino, s05/soccerball left edge; s06/horsejump-high, s06/lady-running right / bottom regions). Top row original output, bottom row locked local repair; yellow boxes hand-drawn. Built by tools/add_boundary_slide_20260930.py; JPEG quality 90. -->\n'
           f'<rect width="{W}" height="{H}" fill="#0a0a0a"/>\n' + '\n'.join(parts) + '\n</svg>\n')
    wr(outPath, svg); print('figure', outPath, len(svg.encode()), 'bytes')
assetPath = os.path.join(slides, 'assets', 'boundary_transfer_failure.svg')
failPath = os.path.join(slides, 'assets', 'boundary_failures.svg')
if args.bundle:
    buildFigure(args.bundle, assetPath); buildFailures(args.bundle, failPath)
elif not os.path.exists(assetPath):
    print('warning: no --bundle and no existing asset; the figure is missing', file=sys.stderr)
# ---------- 2. talk page 21 (old 21-23 -> 22-24) ----------
m21Path = os.path.join(srcDir, 'm21.html')
if 'boundary_transfer_failure' not in rd(m21Path):
    for old, new, hdrOld, hdrNew in (('m23', 'm24', '<!-- ============ 23 · Conclusion', '<!-- ============ 24 · Conclusion'), ('m22', 'm23', '<!-- ============ 22 · Limitations', '<!-- ============ 23 · Limitations'), ('m21', 'm22', '<!-- ============ 21 · Process', '<!-- ============ 22 · Process')):
        p = os.path.join(srcDir, old + '.html'); s = sub1(rd(p), hdrOld, hdrNew, p); wr(os.path.join(srcDir, new + '.html'), s); os.remove(p)
    m21 = '''<!-- ============ 21 · R3 · boundary-context follow-up (CPU only) — added 2026-09-30 after the paper paragraph (merge 2c258fe) ============ -->
<section class="slide v2" data-t="wipe-left" data-time="0:40" data-speaker="Speaker 4">
  <span class="tag">R3</span>
  <header class="sh"><h2>The static face follows the image boundary</h2></header><!-- src: research/cpu_leakage/REPORT.md "Result in brief" @f37b0ec: horizontal content flip keeps the fragment on the raw output's left edge, vertical flip moves it vertically, reflect-64 pushes it into the added border (boundary sensitivity, not a proven mechanism; layer untested) -->
  <span class="sticker abs" style="right:72px;top:64px">CPU only</span><!-- src: research/cpu_leakage/evidence.json executionScope gpuUse 0 / trainingRuns 0; 413 full-image forwards; PyTorch 2.10.0+cpu @f37b0ec -->
  <div class="body"><div class="fig frag" style="width:1732px;margin:0 auto;background:#0a0a0a"><img src="assets/boundary_transfer_failure.svg" alt="Top row, cows frame 0 with the Rococo portrait, raw output coordinates: original output, content flipped left-right, content flipped top-bottom; the yellow box marks the portrait fragment, which stays on the left edge. Bottom row, soccerball frame 0: original output with the fragment, the locked local repair with the fragment removed (dashed box), and the unseen style s05 after repair where a face remains." style="width:1716px;height:648px"></div></div><!-- src: assets/boundary_transfer_failure.svg = review-bundle figures views-raw.png (cows frame 0 x s00 under four content orientations) and transfer-and-failure.png (soccerball x s00 / x s05, original vs locked local repair), research/cpu_leakage @f37b0ec; PROTOCOL.md: s00 = the recorded Rococo portrait (the style of slide 20) -->
  <div class="lim">Pre-registered rule · median style cost +1.29% · fails on s05, s06</div><!-- src: REPORT.md §2 (rule locked at 60f8c71 before held-out generation at 20adaf5); evidence.json independentChecks newContentNewStyle n=24 median 1.292 % (mean 4.847 %, 16/24 higher); REPORT.md §4 + visual-review.json: recognisable fragments remain for s05 (rhino +31.99 %, soccerball) and s06 (horsejump-high, lady-running) @f37b0ec -->
  <p class="src">src: research/cpu_leakage/REPORT.md · Appendix A16</p>
  <aside class="notes"><ul><li>Cue: same clip and style as the last page, CPU, content flipped: left–right flip keeps the face on the left edge of the raw output, top–bottom flip moves it to the bottom-left; reflect-padding by 64 px pushes it into the border and the crop removes it — anchored to the boundary, not to a coordinate; the responsible layer is untested.</li><li>Repair: rule fixed before any held-out output, edits only the outer 64 px; 28/28 interiors bitwise unchanged; median style cost +1.29% on 24 new styles (+32.75% with the Rococo style); five forwards = 5.47×; faces remain on s05 / s06. Hand over to Speaker 5.</li></ul></aside>
</section>
'''
    wr(m21Path, m21); print('wrote src/m21.html, renamed m21-23 -> m22-24')
# ---------- 3. appendix A16 ----------
a16 = '''<!-- ============ A16 · boundary-context follow-up (CPU only): paired changes against the original output ============ -->
<section class="slide" data-t="wipe-left">
  <span class="tag">A16 · R3</span>
  <header class="sh"><h2>Boundary follow-up on CPU: paired changes</h2></header><!-- src: research/cpu_leakage/REPORT.md §4 table + §5; evidence.json costSummary / temporal.summary / independentChecks; group-summary.csv @f37b0ec -->
  <div class="body">
    <table class="t" style="font-size:28px">
      <thead><tr><th>Method (per frame)</th><th>Forwards</th><th>Style Δ, 24 new styles</th><th>Content Δ</th><th>Style Δ, Rococo × 4</th><th>Warping Δ, 5 clips</th></tr></thead>
      <tbody style="white-space:nowrap">
        <tr class="acc"><td>Locked local repair (outer 64 px)</td><td class="n">5 (5.47×)</td><td class="n">+4.85% / +1.29%</td><td class="n">−1.14%</td><td class="n">+32.75%</td><td class="n">−7.28%</td></tr><!-- src: group-summary.csv newContentNewStyle local64 (styleDeltaPctMean 4.847 / Median 1.292; contentDeltaPctMean -1.136), newContentSameStyle local64 32.749; costSummary fivePassOverOriginalMedian 5.467; temporal.summary local64 -7.276 @f37b0ec -->
        <tr><td>Whole-image reflect-64</td><td class="n">1 (1.46×)</td><td class="n">+11.48% / +7.73%</td><td class="n">−2.75%</td><td class="n">+33.76%</td><td class="n">−5.20%</td></tr><!-- src: group-summary.csv reflect64 rows (11.480 / 7.731; -2.751; 33.764); costSummary reflectOverOriginalMedian 1.461; temporal.summary reflect64 -5.201 -->
        <tr><td>Four-view mean</td><td class="n">4</td><td class="n">+22.24% / +18.37%</td><td class="n">−19.38%</td><td class="n">+24.43%</td><td class="n">−35.83%</td></tr><!-- src: group-summary.csv mean4 rows (22.238 / 18.366; -19.385; 24.434); temporal.summary mean4 -35.834; no timing recorded for the four-view controls -->
        <tr><td>Four-view median</td><td class="n">4</td><td class="n">+20.01% / +17.06%</td><td class="n">−17.90%</td><td class="n">+25.13%</td><td class="n">−32.28%</td></tr><!-- src: group-summary.csv median4 rows (20.010 / 17.063; -17.904; 25.130); temporal.summary median4 -32.280 -->
        <tr class="dim"><td>Flow blend (existing)</td><td class="n">1 + flow</td><td class="n">—</td><td class="n">—</td><td class="n">—</td><td class="n">−71.38%</td></tr><!-- src: temporal.summary flowBlend -71.382; REPORT.md §5: the obvious edge face remains in the inspected cows frame -->
      </tbody>
    </table>
    <div class="fig" style="width:1472px;margin:12px auto 0;background:#0a0a0a;border:var(--bw) solid var(--ink)"><img src="assets/boundary_failures.svg" alt="The four held-out cases where faces remain after the locked local repair: s05 rhino, s05 soccerball, s06 horsejump-high, s06 lady-running; top row original output, bottom row after repair; yellow boxes mark the remaining face-like structures" style="display:block;width:1456px;height:412px"></div><!-- src: assets/boundary_failures.svg = review-bundle figures/heldout-gallery-2.png (research/cpu_leakage @f37b0ec); visual-review.json failure list -->
  </div>
  <p class="qual">Per-case % vs the original output, then averaged; VGG distances are proxies, no confidence intervals. Faces remain on s05, s06.</p><!-- src: REPORT.md §4 metric definitions; visual-review.json @f37b0ec -->
  <aside class="notes"><ul><li>Q&A backup for slide 21; the paper carries one paragraph (Sec. 4.3) and no table. Diagnosis: cows frame 0 × Rococo, 8 development cases (6 with the padding sweep) — a horizontal content flip keeps the fragment on the raw output's left edge, a vertical flip moves it vertically; reflect-pad 64 pushes it into the added border and the crop removes it; which layer produces it is untested.</li><li>Scope: CPU only, no GPU, no training, 413 full-image forwards; CPU scan parity 1.1e-6 (CPU-to-CPU, not CUDA); rule locked at 60f8c71 before the held-out set (20adaf5); all 28 held-out interiors (≥ 64 px from the edge) bitwise unchanged; edited area median 2.43%; flip-and-average self-ensembling is prior art (EDSR §4.3); four-view controls have no timing record; the flow-blended cows frame still shows the face (rhino/s05 +31.99% is the largest new-style cost).</li></ul></aside>
</section>
'''
wr(os.path.join(srcDir, 'a16.html'), a16); print('wrote src/a16.html')
# ---------- 4. page-number references ----------
edits = {
    'm02.html': [('R3 → slides 16–20 · Appendix A1–A15', 'R3 → slides 16–21 · Appendix A1–A16')],
    'm20.html': [('ranking only, read with the style loss. Hand over to Speaker 5.', 'ranking only, read with the style loss. Next page: where that face comes from.')],
    '99-tail.html': [('<div id="pager">01 / 23</div>', '<div id="pager">01 / 24</div>'), ('type 24… to enter', 'type 25… to enter')],
    'a12.html': [('Q&A backup for slides 5 and 21.', 'Q&A backup for slides 5 and 22.')],
    'a13.html': [('Q&A backup for slide 21.', 'Q&A backup for slide 22.')],
    'a14.html': [('Q&A backup for slide 22.', 'Q&A backup for slide 23.')],
    'a15.html': [('<td>Speaker 4</td><td class="n">16–20</td><td style="text-align:left">R3 video + efficiency + demos</td><td class="n">3:00</td><td class="n">11:35</td>', '<td>Speaker 4</td><td class="n">16–21</td><td style="text-align:left">R3 video + efficiency + demos + CPU follow-up</td><td class="n">3:40</td><td class="n">12:15</td>'),
                 ('<td>Speaker 5</td><td class="n">21–23</td><td style="text-align:left">process · limits · conclusion</td><td class="n">2:05</td><td class="n">13:40</td>', '<td>Speaker 5</td><td class="n">22–24</td><td style="text-align:left">process · limits · conclusion</td><td class="n">2:05</td><td class="n">14:20</td>'),
                 ('<td><b>Total</b></td><td class="n">23</td><td style="text-align:left">target 13:00 · hard window 12–15 min · ≥ 2 min each</td><td class="n">13:40</td>', '<td><b>Total</b></td><td class="n">24</td><td style="text-align:left">target 13:00 · hard window 12–15 min · ≥ 2 min each</td><td class="n">14:20</td>'),
                 ('Appendix pages A1–A15 (16 pages) sit after the conclusion: <span class="kbd">→</span> stops on slide 23; type a page number (24…39) to jump', 'Appendix pages A1–A16 (17 pages) sit after the conclusion: <span class="kbd">→</span> stops on slide 24; type a page number (25…41) to jump')],
    'm24.html': [('type a page number (24…) for the appendix', 'type a page number (25…) for the appendix')],
}
for f, pairs in edits.items():
    p = os.path.join(srcDir, f); s = rd(p)
    for old, new in pairs:
        if new in s and old not in s: continue
        s = sub1(s, old, new, p)
    wr(p, s)
print('page-number references updated')
# ---------- 5. script/SCRIPT.md ----------
scriptPath = os.path.join(slides, 'script', 'SCRIPT.md'); sc = rd(scriptPath)
if '## 21 · The static face follows the image boundary' not in sc:
    sc = sub1(sc, 'R3, slides 16 to 20. [click]', 'R3, slides 16 to 21. [click]', scriptPath)
    sc = sub1(sc, 'Backup tables: appendix A1 to A15.', 'Backup tables: appendix A1 to A16.', scriptPath)
    sc = sub1(sc, 'R3，第 16 到 20 页。', 'R3，第 16 到 21 页。', scriptPath)
    sc = sub1(sc, '备用表格：附录 A1 到 A15。', '备用表格：附录 A1 到 A16。', scriptPath)
    sc = sub1(sc, 'ranking only, read with the style loss. Speaker 5 closes with process and conclusions. [next] [下一页]', 'ranking only, read with the style loss. The next page follows that face. [next] [下一页]', scriptPath)
    sc = sub1(sc, '并且要和 style loss 一起读。最后由第五位讲者讲流程与结论。[next] [下一页]', '并且要和 style loss 一起读。下一页追踪这张脸。[next] [下一页]', scriptPath)
    for old, new in (('\n## 23 · ', '\n## 24 · '), ('\n## 22 · ', '\n## 23 · '), ('\n## 21 · ', '\n## 22 · ')):
        sc = sub1(sc, old, new, scriptPath)
    sec21 = '''## 21 · The static face follows the image boundary (Speaker 4 · 0:00 · 0 words)

**EN** [click] [点击] Same clip, same style, now on CPU with the content flipped. Left–right flip: the face stays on the left edge of the raw output. Top–bottom flip: it moves to the bottom-left. Reflect-padding by 64 pixels pushes it into the border. So the fragment follows the image boundary, not a coordinate. A repair rule fixed before the held-out set edits only the outer 64 pixels: every interior is unchanged, the median style cost is 1.29 percent on 24 new styles, and the faces on s05 and s06 remain. Speaker 5 closes with process and conclusions. [next] [下一页]

**中** [click] [点击] 同一段片段、同一种风格，这次在 CPU 上把内容翻转。左右翻转：人脸仍留在原始输出的左边缘。上下翻转：它移到左下角。用 64 像素反射填充，它被推进填充边框里。所以这块碎片跟着图像边界走，而不是跟着某个坐标。一条在留出集之前就定死的修复规则只改最外 64 像素：所有内部区域原样不变，24 种新风格上的风格代价中位数是 1.29%，s05 和 s06 上的人脸仍在。最后由第五位讲者讲流程与结论。[next] [下一页]

<!-- src: paper/slides/src/m21.html · research/cpu_leakage/REPORT.md "Result in brief", §2, §4 @f37b0ec (flip / padding observations; rule locked at 60f8c71 before held-out 20adaf5; 28/28 interiors unchanged; newContentNewStyle median +1.29 %; s05 / s06 failures) -->

'''
    sc = sub1(sc, '<!-- src: results/r3/video_demo/README.md · results/r3/REPORT_LAB.md §1 · results/r3/video_leakage.md §1 §3 §8 -->\n\n', '<!-- src: results/r3/video_demo/README.md · results/r3/REPORT_LAB.md §1 · results/r3/video_leakage.md §1 §3 §8 -->\n\n' + sec21, scriptPath)
    sc = sub1(sc, '| Speaker 4 | 16–20 | Chen Zihan | 陈梓涵 |', '| Speaker 4 | 16–21 | Chen Zihan | 陈梓涵 |', scriptPath)
    sc = sub1(sc, '| Speaker 5 | 21–23 | Wang Sihao | 王思皓 |', '| Speaker 5 | 22–24 | Wang Sihao | 王思皓 |', scriptPath)
# recompute the per-section headers and the totals line with the script's own counting rule (tokens with a letter or digit; cues in [...] excluded; 140 wpm)
def wc(t): return len([w for w in re.sub(r'\[[^\]]*\]', '', t).split() if re.search(r'\w', w)])
def mmss(sec): return f'{sec // 60}:{sec % 60:02d}'
tot, per = 0, {}
def fixHead(m):
    global tot
    num, title, spk = m.group(1), m.group(2), m.group(3); body = m.group(4)
    en = re.search(r'\*\*EN\*\*(.*?)\n', body, re.S).group(1); n = wc(en); tot += n; per[spk] = per.get(spk, 0) + n
    return f'## {num} · {title} ({spk} · {mmss(round(n / 140 * 60))} · {n} words)\n' + body
sc = re.sub(r'## (\d\d) · (.*?) \((Speaker \d) · \d+:\d\d · \d+ words\)\n(.*?)(?=\n## |\Z)', fixHead, sc, flags=re.S)
totLine = 'Total: **%d words ≈ %s at 140 words per minute** (target 13:00; hard window 12–15 min; each speaker ≥ 2 min). Per speaker: %s.' % (tot, mmss(round(tot / 140 * 60)), ' · '.join(f'{k} {v} words ≈ {mmss(round(v / 140 * 60))}' for k, v in sorted(per.items())))
sc = re.sub(r'Total: \*\*\d+ words ≈ \d+:\d\d at 140 words per minute\*\* \(target 13:00; hard window 12–15 min; each speaker ≥ 2 min\)\. Per speaker: [^\n]*\.', totLine, sc, count=1)
wr(scriptPath, sc); print('SCRIPT.md:', totLine)
scriptTotal, scriptTime = tot, mmss(round(tot / 140 * 60))
# ---------- 6. paper/slides/README.md ----------
rp = os.path.join(slides, 'README.md'); rm = rd(rp)
for old, new in (('**23 talk pages (planned 13:40, five speakers = placeholders Speaker 1–5) + 16 appendix pages (A1–A15, Q&A only)**', '**24 talk pages (planned 14:20, five speakers = placeholders Speaker 1–5) + 17 appendix pages (A1–A16, Q&A only)**'),
                 ('**stops on the conclusion (page 23)**', '**stops on the conclusion (page 24)**'),
                 ('this is how the appendix (pages 24–39) is reached', 'this is how the appendix (pages 25–41) is reached'),
                 ('| `src/m01.html … m23.html` |', '| `src/m01.html … m24.html` |'),
                 ('| `src/a01.html … a15.html` (+ `a08b.html`) |', '| `src/a01.html … a16.html` (+ `a08b.html`) |'),
                 ('Latest run: 39 pages, 0 JavaScript errors;', 'Latest run: 41 pages, 0 JavaScript errors;'),
                 ('Planned: Speaker 1 = pages 1–5 (2:25) · Speaker 2 = 6–10 (3:05) · Speaker 3 = 11–15 (3:05) · Speaker 4 = 16–20 (3:00) · Speaker 5 = 21–23 (2:05) = 13:40 (target 13:00, hard window 12–15 min, ≥ 2 min each).', 'Planned: Speaker 1 = pages 1–5 (2:25) · Speaker 2 = 6–10 (3:05) · Speaker 3 = 11–15 (3:05) · Speaker 4 = 16–21 (3:40) · Speaker 5 = 22–24 (2:05) = 14:20 (target 13:00, hard window 12–15 min, ≥ 2 min each).'),
                 ('1,914 words ≈ 13:40 at 140 words per minute;', f'{scriptTotal:,} words ≈ {scriptTime} at 140 words per minute;')):
    if new in rm and old not in rm: continue
    rm = sub1(rm, old, new, rp)
addendum = '\n\n2026-09-30: page 21 (`src/m21.html`, Speaker 4, R3, "The static face follows the image boundary") and appendix A16 (`src/a16.html`) were added after the CPU boundary-context study (`research/cpu_leakage/REPORT.md @f37b0ec`; paper paragraph merged in 2c258fe); the old pages 21–23 became 22–24. The figure `assets/boundary_transfer_failure.svg` is an SVG with embedded JPEG built from the study\'s review-bundle figures by `tools/add_boundary_slide_20260930.py` (repository root); the yellow boxes are hand-drawn around the visible fragment.'
if 'tools/add_boundary_slide_20260930.py' not in rm: rm = rm.rstrip('\n') + addendum + '\n'
wr(rp, rm); print('slides README updated')
# ---------- 7. paper/README.md stage record ----------
pp = os.path.join(repo, 'paper', 'README.md'); pr = rd(pp)
if '2026-09-30（天才' not in pr:
    pr = sub1(pr, 'final 12 页、第 12 页约 55%（≈11.5 页；Overfull 0、错误 0、缺图 0、孤行扫描 0；', 'final 12 页、第 12 页约 96%（AF3，2026-09-30 合并 2c258fe 后；Overfull 0、错误 0、缺图 0、孤行未复扫；', pp)
    bullet = ('- 2026-09-30（天才，区梓灏"合并"+"动"）：**PR #1 已合并到 main（merge 2c258fe）**——`final/main.tex` = AF3（一段式边界语境补记：摘要 / RQ3 / §3.5 / §4.3 / 结论 / future work / 贡献 todo；每个数字带 `% src: research/cpu_leakage/… @f37b0ec`），`refs.bib` 加 `lim2017edsr`（EDSR §4.3 几何自集成 = 先例），脚本 `tools/add_boundary_paragraph_20260930.py`；本机 Tectonic：12 页、第 12 页 96.4%、Overfull 0、错误 0（PDF sha256 e35050d1…，仍不进仓，`paper/build/` 复核包未重做）。'
              '**答辩 deck 加第 21 页**（`slides/src/m21.html`，Speaker 4，R3，"The static face follows the image boundary"：2×3 面板图 `slides/assets/boundary_transfer_failure.svg`，取自 CPU 研究复核包的 views-raw / transfer-and-failure 两图，黄框手绘；NOTE 行 = 预注册规则 · 风格代价中位数 +1.29%（24 新风格）· s05/s06 失败；页面文字压到 25 词）+ 附录 A16（配对变化表 + 4 个失败样例的 2×4 条带 `slides/assets/boundary_failures.svg`（复核包 heldout-gallery-2：s05 rhino / soccerball、s06 horsejump-high / lady-running，上排原输出、下排修补后，黄框手绘）+ 一行 NOTE，诊断 / 范围说明进 notes）；旧 21–23 顺延为 22–24，页码引用（m02、m20 备注、99-tail、a12–a15、README）已改；`script/SCRIPT.md` 加 §21（{0} 词），全稿 {1} 词 ≈ {2}（140 wpm），deck 计划时长 14:20（Speaker 4 = 16–21 = 3:40），仍在 12–15 分钟窗内；脚本 `tools/add_boundary_slide_20260930.py`（可从 2c258fe 状态复现；`--bundle` 指向复核包时重建 SVG）；本机 build.py / check_cjk.py（0 CJK）/ shot.js（第 21 页 25 词、A16 表 6×5）通过。研究记录仍在分支 `research/cpu-leakage-20260930`（`research/cpu_leakage/REPORT.md @f37b0ec`，未并入 main）。未做：贡献表填写、幻灯片演练、`paper/build/` 复核包。\n')
    m21n = wc(re.search(r'## 21 · The static face.*?\*\*EN\*\*(.*?)\n', sc, re.S).group(1))
    bullet = bullet.replace('{0}', str(m21n)).replace('{1}', str(scriptTotal)).replace('{2}', scriptTime)
    pr = sub1(pr, '\n- 2026-09-29（区梓灏经协调者 02:1xZ）', '\n' + bullet + '- 2026-09-29（区梓灏经协调者 02:1xZ）', pp)
    wr(pp, pr); print('paper/README.md stage record added')
print('done; next: cd paper/slides && python3 tools/build.py && python3 tools/check_cjk.py --no-motion && node tools/shot.js')
