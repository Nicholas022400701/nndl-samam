#!/usr/bin/env python3
"""Layout pass over the whole deck (2026-09-30, requested by 区梓灏: "检查其他所有页的排版").
Findings came from paper/slides/tools/audit_layout.js (new) + the shot.js renders; this script applies the four fixes:
  1. m16: the two KPI boxes ended 8 px above the NOTE line and the style-loss line touched it -> KPI grid gap 40->24 px, box padding 30->24 px (about 30 px recovered).
  2. a11: the left column (table + "Ratio" box) ran 26 px into the NOTE footer -> table line-height 1.12, box margin 16->12 px, box line-height 1.3 (footer clearance about 30 px).
  3. m23: the caption under the sticker wrapped as "official x8 vs our" / "6675 / 2000 steps" -> caption on its own line below the sticker.
  4. a15: NOTE footer still said 1914 words = 13:40 (left over from the page-21 step) -> 2007 words = 14:20 (SCRIPT.md total).
Also records the pass in paper/README.md and the audit tool in paper/slides/README.md. Idempotent: every replacement asserts exactly one match or is skipped when already applied.
Run from the repo root: python3 tools/fix_layout_20260930.py ; then cd paper/slides && python3 tools/build.py && python3 tools/check_cjk.py --no-motion && node tools/shot.js && node tools/audit_layout.js
"""
import os, re, sys
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
slides = os.path.join(repo, 'paper', 'slides'); srcDir = os.path.join(slides, 'src')
def rd(p): return open(p, encoding='utf-8').read()
def wr(p, s): open(p, 'w', encoding='utf-8').write(s)
def sub1(path, old, new):
    s = rd(path)
    if new in s and old not in s: print('already applied:', os.path.relpath(path, repo), '|', old[:50]); return
    assert s.count(old) == 1, (path, old[:80], s.count(old))
    wr(path, s.replace(old, new)); print('patched:', os.path.relpath(path, repo), '|', old[:50])
# 1. m16 -- KPI column shorter so the boxes clear the NOTE line
m16 = os.path.join(srcDir, 'm16.html')
sub1(m16, '<div class="kpi" style="grid-column:2;grid-row:1">', '<div class="kpi" style="grid-column:2;grid-row:1;gap:24px">')
sub1(m16, '<div class="k acc frag"><div class="v">15/15</div>', '<div class="k acc frag" style="padding:24px 36px"><div class="v">15/15</div>')
sub1(m16, '<div class="k frag"><div class="v">≈4×</div>', '<div class="k frag" style="padding:24px 36px"><div class="v">≈4×</div>')
# 2. a11 -- left column must end above the NOTE footer (top at 925 px)
a11 = os.path.join(srcDir, 'a11.html')
s = rd(a11); old = '<table class="t" style="font-size:24px">'
if s.count(old) == 2: wr(a11, s.replace(old, '<table class="t" style="font-size:24px;line-height:1.12">')); print('patched: a11 tables line-height')
else: assert s.count('<table class="t" style="font-size:24px;line-height:1.12">') == 2; print('already applied: a11 tables')
s = rd(a11); old = '<div class="box" style="margin-top:16px;font-size:24px;line-height:1.35">'
if s.count(old) == 2: wr(a11, s.replace(old, '<div class="box" style="margin-top:12px;font-size:24px;line-height:1.3">')); print('patched: a11 boxes')
else: assert s.count('<div class="box" style="margin-top:12px;font-size:24px;line-height:1.3">') == 2; print('already applied: a11 boxes')
# 3. m23 -- caption below the sticker instead of wrapping around it
sub1(os.path.join(srcDir, 'm23.html'), '<div style="margin-top:22px"><span class="sticker">What 1% looks like</span>&nbsp;&nbsp;<span style="font-size:40px">official x8 vs our 6675 / 2000 steps</span></div>',
     '<div style="margin-top:22px"><span class="sticker">What 1% looks like</span><div style="font-size:40px;margin-top:14px">official x8 vs our 6675 / 2000 steps</div></div>')
# 4. a15 -- footer word count / time from SCRIPT.md
sc = rd(os.path.join(slides, 'script', 'SCRIPT.md'))
m = re.search(r'Total: \*\*(\d+) words ≈ (\d+:\d\d) at 140 words per minute\*\*', sc); assert m, 'SCRIPT.md total line'
tot, tm = m.group(1), m.group(2)
sub1(os.path.join(srcDir, 'a15.html'), '1914 words at 140 words per minute = 13:40)', f'{tot} words at 140 words per minute = {tm})')
# 5. slides README -- mention the audit tool
sub1(os.path.join(slides, 'README.md'), "when they are not present in the checkout.\n\n## 7. Speakers and timing",
     "when they are not present in the checkout.\n\n`node tools/audit_layout.js` (2026-09-30) measures every page's geometry in the same headless Chromium: elements outside 1920×1080, clipped or ellipsised text, figure frames whose content spills, overlapping text boxes, the gap between the body and the NOTE / source footer, missing images and title lines; it prints one row per page, writes `audit.json` and exits with code 2 on an out-of-bounds element or a negative gap (clipped text boxes, e.g. the CSS video fallbacks, are printed as warnings). Pages whose figures are not in the checkout (`assets/*.svg` built elsewhere) still get their boxes measured, but `a08` (`height:auto` image) and the video pages need the real assets.\n\n## 7. Speakers and timing")
# 6. paper/README.md stage record
pp = os.path.join(repo, 'paper', 'README.md'); pr = rd(pp); anchor = '- 2026-09-30（天才，区梓灏"合并"+"动"）'
bullet = ('- 2026-09-30（天才，区梓灏"检查其他所有页的排版"）：新增 `slides/tools/audit_layout.js`（41 页逐页量几何：越界、被裁文字、图框溢出、文字框重叠、正文底与 NOTE/来源行的间距、缺图、标题行数）+ 全页 shot.js 复看。'
          '结果：越界 0、被裁 0；真问题 3 处并已修（`tools/fix_layout_20260930.py`）：第 16 页两块 KPI 距 NOTE 线仅 8 px、风格损失行贴线（KPI 间距 40→24、内边距 30→24）；A11 左栏（表 + Ratio 框）压进 NOTE 页脚 26 px（表行高 1.12、框上距 16→12、行高 1.3，现留约 30 px）；第 23 页贴纸下说明文字折行错位（说明文字单独一行）。'
          '顺带修正 A15 页脚残留的 "1914 words = 13:40" → "2007 words = 14:20"（第 21 页那一步漏改）。未动：正文顶置、NOTE 在底的页面中间留白 230–400 px（主页 2、5、6、7、10、12、13、15、22、24；附录 A3–A6、A12–A14）——是否拉高 KPI/卡片填满由区梓灏定；第 1、4 页的视频后备图各被裁 40 / 10 px（只在视频加载失败时可见，未动）；A8 的曲线图 `height:auto` 与视频页需真机资产才能量。\n')
if bullet.split('：')[0] not in pr:
    assert pr.count(anchor) == 1; wr(pp, pr.replace(anchor, bullet + anchor)); print('paper/README.md stage record added')
else: print('already applied: paper/README.md record')
print('done; next: cd paper/slides && python3 tools/build.py && python3 tools/check_cjk.py --no-motion && node tools/shot.js && node tools/audit_layout.js')
