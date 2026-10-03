#!/usr/bin/env python3
"""Rewrite talk page 21 around the mechanism found on 2026-10-03 (天才; 区梓灏 "对 / 改 / 合").
Source of every number: research/cpu_leakage/RESULTS_scan_boundary.md (merged to main in PR #2, merge ce7ff99): one-sided pad-L
moves the fragment into the pad in 9/9 face cases; moving the start of SSM scan branch 4 (upstream get_permute_order o4: bottom-left,
up the left column) to the right column moves the face to the right edge in 6/9 cases (rev4 / swap34; control rev3 does not).
Steps: 1. assets/scan_start_face.svg (1716x648, SVG with embedded JPEG crops + vector labels; built from --out /data/cpu2/out when
present, otherwise the committed asset is left as is); 2. src/m21.html (title, figure, NOTE, src, notes); 3. script/SCRIPT.md §21
(EN + 中, header / totals recomputed with the 09-30 rule); 4. slides README line + dated paragraph; 5. paper/README.md stage record.
Usage: python3 tools/rewrite_slide21_20261003.py [--out /data/cpu2/out] [--repo DIR]; then cd paper/slides && python3 tools/build.py &&
python3 tools/check_cjk.py --no-motion && node tools/shot.js && node tools/audit_layout.js"""
import argparse, base64, io, os, re
ap = argparse.ArgumentParser(); ap.add_argument('--out', default=''); ap.add_argument('--repo', default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
args = ap.parse_args(); repo = args.repo; slides = os.path.join(repo, 'paper', 'slides'); srcDir = os.path.join(slides, 'src')
def rd(p): return open(p, encoding='utf-8').read()
def wr(p, s): open(p, 'w', encoding='utf-8').write(s)
def sub1(text, old, new, path):
    assert text.count(old) == 1, (path, old[:60], text.count(old)); return text.replace(old, new)
# ---------- 1. figure ----------
def buildFigure(outDir, outPath):
    from PIL import Image
    W, H, gap, bw, ph = 1716, 648, 18, 220, 600; pw = round(bw * ph / 480); top = 48
    orig = Image.open(os.path.join(outDir, 'samam', 'cows_f0_s00', 'id_raw.png')).convert('RGB')
    padL = Image.open(os.path.join(outDir, 'samam', 'cows_f0_s00', 'padL_raw.png')).convert('RGB')
    rev4 = Image.open(os.path.join(outDir, 'swap', 'cows_f0_s00', 'rev4_both_raw.png')).convert('RGB')
    def jpg(im):
        buf = io.BytesIO(); im.resize((pw, ph), Image.LANCZOS).save(buf, 'JPEG', quality=90, optimize=True); return base64.b64encode(buf.getvalue()).decode()
    panels = [('original', orig.crop((0, 0, bw, 480)), None), ('pad left 64', padL.crop((0, 0, bw, 480)), 64 * ph / 480),
              ('left edge', rev4.crop((0, 0, bw, 480)), None), ('right edge', rev4.crop((rev4.width - bw, 0, rev4.width, 480)), None)]
    inset = 340; x = inset + gap; parts = []
    parts.append(f'<rect width="{W}" height="{H}" fill="#0a0a0a"/>')
    # inset: the four snake scans of the upstream model; scan 4 (accent) starts bottom-left and climbs the left column
    ix, iy, iw, ih = 24, 150, 292, 164
    parts.append(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" fill="none" stroke="#f3f0e7" stroke-width="4"/>')
    parts.append(f'<path d="M{ix+22} {iy+22} h60" stroke="#8a8a8a" stroke-width="6" fill="none"/><path d="M{ix+82} {iy+12} l16 10 -16 10z" fill="#8a8a8a"/>')  # scan 1: top-left, rightwards
    parts.append(f'<path d="M{ix+iw-22} {iy+ih-22} h-60" stroke="#8a8a8a" stroke-width="6" fill="none"/><path d="M{ix+iw-82} {iy+ih-32} l-16 10 16 10z" fill="#8a8a8a"/>')  # scan 2: bottom-right, leftwards
    parts.append(f'<path d="M{ix+iw-22} {iy+22} v60" stroke="#8a8a8a" stroke-width="6" fill="none"/><path d="M{ix+iw-32} {iy+82} l10 16 10 -16z" fill="#8a8a8a"/>')  # scan 3: top-right, downwards
    parts.append(f'<path d="M{ix+22} {iy+ih-22} v-100" stroke="#ff5a1f" stroke-width="10" fill="none"/><path d="M{ix+8} {iy+ih-122} l14 -24 14 24z" fill="#ff5a1f"/>')  # scan 4: bottom-left, up the left column
    parts.append(f'<text x="{ix}" y="{iy+ih+52}" fill="#ff5a1f" font-size="30" font-weight="700">scan 4 starts here</text>')
    parts.append(f'<text x="{ix}" y="{iy-28}" fill="#f3f0e7" font-size="28">4 snake scans</text>')
    for k, (label, im, line) in enumerate(panels):
        parts.append(f'<image x="{x}" y="{top}" width="{pw}" height="{ph}" href="data:image/jpeg;base64,{jpg(im)}"/>')
        if line: parts.append(f'<line x1="{x+line:.0f}" y1="{top}" x2="{x+line:.0f}" y2="{top+ph}" stroke="#ffe600" stroke-width="5"/>')
        parts.append(f'<text x="{x}" y="{top-14}" fill="#f3f0e7" font-size="28">{label}</text>')
        x += pw + gap
        if k == 1: x += 36
    gx = inset + gap + 2 * (pw + gap) + 36
    parts.append(f'<rect x="{gx-10}" y="{top-4}" width="{2*pw+gap+20}" height="{ph+8}" fill="none" stroke="#ff5a1f" stroke-width="4"/>')
    parts.append(f'<text x="{gx}" y="{H-8}" fill="#ff5a1f" font-size="30" font-weight="700">scan-4 start moved to the right column</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica Neue,Helvetica,Arial,sans-serif">\n'
           '<!-- src: research/cpu_leakage/RESULTS_scan_boundary.md (main @ce7ff99): cows frame 0 x s00, raw output coordinates, left 220 columns; '
           'panels = id_raw, padL_raw (yellow line = 64-px reflect pad), rev4_both_raw left and right 220 columns (code_scan/swap_scan.py). '
           'Inset: upstream ARCHI/archi_utils.py get_permute_order - o1 top-left rightwards, o2 bottom-right leftwards, o3 top-right downwards, o4 bottom-left upwards. '
           'No boxes; nothing is annotated inside the crops. -->\n' + '\n'.join(parts) + '\n</svg>\n')
    wr(outPath, svg); print('figure', outPath, len(svg.encode()), 'bytes')
asset = os.path.join(slides, 'assets', 'scan_start_face.svg')
if args.out and os.path.isdir(args.out): buildFigure(args.out, asset)
else: print('figure: --out missing, committed asset kept')
# ---------- 2. src/m21.html ----------
m21 = os.path.join(srcDir, 'm21.html'); s = rd(m21)
s = sub1(s, '<!-- ============ 21 · R3 · boundary-context follow-up (CPU only) — added 2026-09-30 after the paper paragraph (merge 2c258fe) ============ -->',
         '<!-- ============ 21 · R3 · the static face is a scan-start artefact (CPU only) — added 2026-09-30, rewritten 2026-10-03 after RESULTS_scan_boundary.md (merge ce7ff99) ============ -->', m21)
s = sub1(s, re.search(r'<header class="sh"><h2>.*?</h2></header><!-- src:.*?-->', s, re.S).group(0),
         '<header class="sh"><h2>The static face is a scan-start artefact</h2></header><!-- src: research/cpu_leakage/RESULTS_scan_boundary.md @ce7ff99: pad-L moves the fragment into the pad in 9/9 face cases; style flips leave it in place; addendum: moving the start of SSM scan branch 4 (o4: bottom-left, up the left column) to the right column moves the face to the right edge in 6/9 cases, control rev3 does not; AdaIN band/interior 0.95 vs SaMam 1.90 -->', m21)
s = sub1(s, re.search(r'<span class="sticker abs"[^>]*>CPU only</span><!-- src:.*?-->', s, re.S).group(0),
         '<span class="sticker abs" style="right:72px;top:64px">CPU only</span><!-- src: RESULTS_scan_boundary.md "Inputs, environment": 2-core sandbox CPU, SaMam 141 + AdaIN 114 forwards, no training -->', m21)
s = sub1(s, re.search(r'<div class="body">.*?</div></div><!-- src:.*?-->', s, re.S).group(0),
         '<div class="body"><div class="fig frag" style="width:1732px;margin:0 auto;background:#0a0a0a"><img src="assets/scan_start_face.svg" alt="Left: schematic of the four snake scans of the model, with scan 4 highlighted: it starts at the bottom-left corner and climbs the left column. Then four tall crops of the cows frame with the Rococo portrait in raw output coordinates: the original output with the face on the left edge; the output with 64 pixels of reflect padding on the left, where the face sits inside the padding left of the yellow line; and, framed in orange, the output after moving the start of scan 4 to the right column: left edge with at most a faint washed-out remnant, face on the right edge." style="width:1716px;height:648px"></div></div><!-- src: assets/scan_start_face.svg built by tools/rewrite_slide21_20261003.py from RESULTS_scan_boundary.md outputs (cows f0 x s00: id_raw, padL_raw, rev4_both_raw; code_scan/swap_scan.py) @ce7ff99 -->', m21)
s = sub1(s, re.search(r'<div class="lim">.*?</div><!-- src:.*?-->', s, re.S).group(0),
         '<div class="lim">Pad left: 9/9 move · scan start moved: 6/9 follow · s05, s06 region faces stay</div><!-- src: RESULTS_scan_boundary.md P2 (d_L/d_R > 2 in 9 of 9, fragment inside the pad strip); addendum (swap34 / rev4 put the face on the right edge in the five s00 cases + rhino x s05 = 6 of 9; soccerball x s05, horsejump-high x s06 keep region-wide faces over grass / sand; lady-running x s06 faint) @ce7ff99 -->', m21)
s = sub1(s, '<p class="src">src: research/cpu_leakage/REPORT.md · Appendix A16</p>', '<p class="src">src: research/cpu_leakage/RESULTS_scan_boundary.md · Appendix A16</p>', m21)
s = sub1(s, re.search(r'<aside class="notes">.*?</aside>', s, re.S).group(0),
         '<aside class="notes"><ul><li>Cue: same clip and style as the last page, CPU. The decoder never sees the painting, only a 64×3×3 style code, so the face is synthesised. The model scans the image along four snake paths; scan 4 starts at the bottom-left and climbs the left column with an empty state. Pad the left side by 64 px: the face sits in the padding (9/9). Move that scan\'s start to the right column (two different edits): the face moves to the right edge (6/9; a faint washed-out remnant can stay on the left, e.g. cows, rhino); moving the other column scan\'s start does nothing. Style flips never move it; AdaIN has no such edge (band/interior 0.95 vs 1.90).</li><li>Limits: faces spread over flat sand / grass (s05, s06) stay under every edit; which layer, and why scan 4 rather than scans 1–3, is open; the 09-30 repair (A16) is the pad-left fix with its +1.29% median style cost. Hand over to Speaker 5.</li></ul></aside>', m21)
wr(m21, s); print('m21.html rewritten')
# ---------- 3. SCRIPT.md ----------
scriptPath = os.path.join(slides, 'script', 'SCRIPT.md'); sc = rd(scriptPath)
en = ('**EN** [click] [点击] Same clip and style, on CPU. Where does the face come from? Not from the painting: the decoder sees only a 576-number style code. SaMam scans along four snake paths; one starts at the bottom-left and climbs the left column with no history. Pad the left side by 64 pixels and the face sits in the padding, nine of nine. Move that scan\'s start to the right column and the face moves to the right edge, six of nine. Faces over flat sand or grass remain. Speaker 5 closes with process and conclusions. [next] [下一页]')
zh = ('**中** [click] [点击] 同一段片段、同一种风格，在 CPU 上。这张脸从哪来？不是从画里：解码器只看到一个 576 个数的风格码。SaMam 沿四条蛇形路径扫描，其中一条从左下角出发、沿左列向上，起点没有任何历史。给左侧补 64 像素，人脸就落在补边里，九例全中。把这条扫描的起点挪到右列，人脸挪到右边缘，九例中六例。铺在平坦沙地或草地上的人脸仍在。最后由第五位讲者讲流程与结论。[next] [下一页]')
old = re.search(r'## 21 · The static face follows the image boundary \(Speaker 4 · \d+:\d\d · \d+ words\)\n\n\*\*EN\*\*.*?\n\n\*\*中\*\*.*?\n\n<!-- src:.*?-->', sc, re.S).group(0)
new = ('## 21 · The static face is a scan-start artefact (Speaker 4 · 0:00 · 0 words)\n\n' + en + '\n\n' + zh +
       '\n\n<!-- src: paper/slides/src/m21.html · research/cpu_leakage/RESULTS_scan_boundary.md @ce7ff99 (style code 64x3x3 = 576 from upstream GlobalStyleEncoder; o4 start bottom-left up the left column; P2 9/9; addendum 6/9 for swap34 / rev4; s05 / s06 region-wide faces) -->')
sc = sub1(sc, old, new, scriptPath)
def wc(t): return len([w for w in re.sub(r'\[[^\]]*\]', '', t).split() if re.search(r'\w', w)])
def mmss(sec): return f'{sec // 60}:{sec % 60:02d}'
tot, per = 0, {}
def fixHead(m):
    global tot
    num, title, spk, body = m.group(1), m.group(2), m.group(3), m.group(4)
    n = wc(re.search(r'\*\*EN\*\*(.*?)\n', body, re.S).group(1)); tot += n; per[spk] = per.get(spk, 0) + n
    return f'## {num} · {title} ({spk} · {mmss(round(n / 140 * 60))} · {n} words)\n' + body
sc = re.sub(r'## (\d\d) · (.*?) \((Speaker \d) · \d+:\d\d · \d+ words\)\n(.*?)(?=\n## |\Z)', fixHead, sc, flags=re.S)
totLine = 'Total: **%d words ≈ %s at 140 words per minute** (target 13:00; hard window 12–15 min; each speaker ≥ 2 min). Per speaker: %s.' % (tot, mmss(round(tot / 140 * 60)), ' · '.join(f'{k} {v} words ≈ {mmss(round(v / 140 * 60))}' for k, v in sorted(per.items())))
sc = re.sub(r'Total: \*\*\d+ words ≈ \d+:\d\d at 140 words per minute\*\* \(target 13:00; hard window 12–15 min; each speaker ≥ 2 min\)\. Per speaker: [^\n]*\.', totLine, sc, count=1)
wr(scriptPath, sc); n21 = wc(en.split('**EN**', 1)[1]); t21 = mmss(round(n21 / 140 * 60)); print('SCRIPT.md:', totLine, '| §21', n21, 'words', t21)
# page data-time follows the script's own rounding (0:40 before; keep the deck plan in sync)
s = rd(m21); s = sub1(s, 'data-time="0:40"', f'data-time="{t21}"', m21); wr(m21, s)
# ---------- 3b. A15 footer word count ----------
a15 = os.path.join(slides, 'src', 'a15.html'); a = rd(a15)
a = re.sub(r'script/SCRIPT\.md, \d+ words at 140 words per minute = \d+:\d\d\)', f'script/SCRIPT.md, {tot} words at 140 words per minute = {mmss(round(tot / 140 * 60))})', a, count=1); wr(a15, a); print('a15 footer:', re.search(r'SCRIPT\.md, [^)]*\)', a).group(0))
# ---------- 4. slides README ----------
rp = os.path.join(slides, 'README.md'); rm = rd(rp)
rm = re.sub(r'(\d[\d,]*) words ≈ \d+:\d\d at 140 words per minute;', f'{tot:,} words ≈ {mmss(round(tot / 140 * 60))} at 140 words per minute;', rm, count=1)
para = (f'\n\n2026-10-03: page 21 rewritten around the mechanism ("The static face is a scan-start artefact", `tools/rewrite_slide21_20261003.py`): the figure `assets/scan_start_face.svg` shows the four snake scans of the model, the cows × Rococo left edge, the same output with a 64-px left pad (face inside the pad) and the output after moving the start of scan 4 to the right column (face on the right edge). Numbers from `research/cpu_leakage/RESULTS_scan_boundary.md` (merge ce7ff99): pad-left moves the fragment in 9/9 face cases, the moved scan start takes the face with it in 6/9, s05 / s06 region-wide faces stay. Script §21 = {n21} words ({t21}); total {tot:,} words ≈ {mmss(round(tot / 140 * 60))}. A16 unchanged.')
if 'rewrite_slide21_20261003.py' not in rm: rm = rm.rstrip('\n') + para + '\n'
wr(rp, rm); print('slides README updated')
# ---------- 5. paper/README.md ----------
pp = os.path.join(repo, 'paper', 'README.md'); pr = rd(pp)
if '2026-10-03（天才' not in pr:
    bullet = ('- 2026-10-03（天才，区梓灏"对 / 改 / 合"）：**研究分支并入 main（PR #2，merge ce7ff99）**——`research/cpu_leakage/RESULTS_scan_boundary.md`（预注册 7fb77bb 在前）：只补左侧 64 px，9/9 人脸例的碎片整体进补边；风格图翻转不动它；AdaIN 同 29 例无边缘偏好（带/内 0.95 vs 1.90）；补记：把 SSM 第 4 条蛇形扫描（左下起、沿左列向上）的起点挪到右列，人脸 6/9 例挪到右缘，对照扫描不挪；10-03 以 2× 复看后把 RESULTS 补记里"清空左缘"改为"锐利人脸离开左缘，cows / rhino 留淡影"。'
              f'**第 21 页改写为机制页**（`slides/src/m21.html`，"The static face is a scan-start artefact"，图 `slides/assets/scan_start_face.svg`：四条扫描示意 + cows × Rococo 原图 / 补左 / 起点右移后左右边缘；NOTE "Pad left: 9/9 move · scan start moved: 6/9 follow · s05, s06 region faces stay"；脚本 `tools/rewrite_slide21_20261003.py`）；SCRIPT.md §21 {n21} 词（{t21}），全稿 {tot} 词 ≈ {mmss(round(tot / 140 * 60))}；A16、final、progress 未动。环境与预注册的偏差（torch 2.14.1+cu130、wikiart 重取风格图、HF 来源 AdaIN 解码器、两处设错的阈值）写在 RESULTS 末节。\n')
    pr = sub1(pr, '\n- 2026-09-30（天才，区梓灏"合并"+"动"）', '\n' + bullet + '- 2026-09-30（天才，区梓灏"合并"+"动"）', pp); wr(pp, pr); print('paper/README.md stage record added')
print('done; next: cd paper/slides && python3 tools/build.py && python3 tools/check_cjk.py --no-motion && node tools/shot.js && node tools/audit_layout.js')
