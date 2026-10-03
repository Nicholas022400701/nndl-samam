"""2026-10-03 (evening): add the "start -> middle" panel (RESULTS_scan_layer.md roll4) to slide 21 and refresh A16 / script / READMEs.
Rebuilds paper/slides/assets/scan_start_face.svg (1716x648, embedded JPEG q90) from the cows f0 x s00 raw outputs: id_raw, padL_raw
(harness.runCase), rev4_both_raw (swap_scan.py), roll4_raw (layer_scan.py). Usage: python3 tools/add_roll4_panel_20261003.py OUTROOT
where OUTROOT holds samam/cows_f0_s00, swap/cows_f0_s00, layer/cows_f0_s00 (the CPU study's out/ directory). Text edits are exact
string replacements and fail loudly if the source has moved on."""
import sys, io, base64, pathlib, re
from PIL import Image
outRoot = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '/data/cpu2/out'); slides = pathlib.Path('paper/slides')
idImg = Image.open(outRoot / 'samam/cows_f0_s00/id_raw.png').convert('RGB'); padImg = Image.open(outRoot / 'samam/cows_f0_s00/padL_raw.png').convert('RGB')
revImg = Image.open(outRoot / 'swap/cows_f0_s00/rev4_both_raw.png').convert('RGB'); rollImg = Image.open(outRoot / 'layer/cows_f0_s00/roll4_raw.png').convert('RGB')
W, H = idImg.size; assert H == 480 and padImg.size == (W + 64, H) and revImg.size == (W, H) and rollImg.size == (W, H), (idImg.size, padImg.size, revImg.size, rollImg.size)
PH, TOP, PW = 560, 48, 250; SC = PH / H; BW = round(PW / SC); mid = W // 2
def jpg(im):
    b = io.BytesIO(); im.save(b, 'JPEG', quality=90); return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()
def crop(im, x0): return im.crop((x0, 0, x0 + BW, H)).resize((PW, PH), Image.LANCZOS)
panels = [('original', crop(idImg, 0), None, None), ('pad left 64 px', crop(padImg, 0), 64 * SC, None), ('left edge', crop(revImg, 0), None, 'A'), ('right edge', crop(revImg, W - BW), None, 'A'), ('middle', crop(rollImg, mid - BW // 2), None, 'B')]
xs = []; x = 308; prev = None
for lab, im, line, grp in panels:
    if grp != prev and grp is not None: x += 36
    xs.append(x); x += PW + 18; prev = grp
assert xs[-1] + PW <= 1716, xs
OR = '#ff5a1f'; parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1716" height="648" viewBox="0 0 1716 648" font-family="Arial, Helvetica, sans-serif">', '<rect width="1716" height="648" fill="#0a0a0a"/>']
ix, iy, iw, ih = 24, 170, 260, 146  # inset: the image frame with the four snake scans
parts.append(f'<text x="{ix + iw / 2}" y="{iy - 22}" fill="#fff" font-size="28" text-anchor="middle">4 snake scans</text>')
parts.append(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" fill="none" stroke="#fff" stroke-width="3"/>')
def arrow(x1, y1, x2, y2, col, wdt):  # straight scan arrow with a head at (x2, y2)
    import math; a = math.atan2(y2 - y1, x2 - x1); hx, hy = x2 - 14 * math.cos(a), y2 - 14 * math.sin(a); px, py = 7 * math.sin(a), -7 * math.cos(a)
    return f'<line x1="{x1}" y1="{y1}" x2="{hx:.0f}" y2="{hy:.0f}" stroke="{col}" stroke-width="{wdt}"/><polygon points="{x2},{y2} {hx + px:.0f},{hy + py:.0f} {hx - px:.0f},{hy - py:.0f}" fill="{col}"/>'
g = 14
parts.append(arrow(ix + g + 24, iy + g, ix + iw - g - 24, iy + g, '#9a9a9a', 3))  # scan 1: top-left, along the rows
parts.append(arrow(ix + iw - g - 24, iy + ih - g, ix + g + 24, iy + ih - g, '#9a9a9a', 3))  # scan 2: bottom-right, rows backwards
parts.append(arrow(ix + iw - g, iy + g + 10, ix + iw - g, iy + ih - g - 10, '#9a9a9a', 3))  # scan 3: top-right, down the right column
parts.append(arrow(ix + g, iy + ih - g, ix + g, iy + g + 6, OR, 6))  # scan 4: bottom-left, up the left column
for k, (tx, ty) in enumerate([(ix + iw / 2, iy + g + 30), (ix + iw / 2, iy + ih - g - 14), (ix + iw - g - 30, iy + ih / 2 + 8), (ix + g + 30, iy + ih / 2 + 8)]):
    parts.append(f'<text x="{tx}" y="{ty}" fill="{OR if k == 3 else "#9a9a9a"}" font-size="22" text-anchor="middle">{k + 1}</text>')
parts.append(f'<circle cx="{ix + g}" cy="{iy + ih - g}" r="7" fill="{OR}"/>')
parts.append(f'<text x="{ix + iw / 2}" y="{iy + ih + 36}" fill="{OR}" font-size="26" text-anchor="middle">scan 4 starts here</text>')
parts.append(f'<text x="{ix + iw / 2}" y="{iy + ih + 70}" fill="{OR}" font-size="26" text-anchor="middle">empty state, left column</text>')
groups = {}
for (lab, im, line, grp), x in zip(panels, xs):
    parts.append(f'<image x="{x}" y="{TOP}" width="{PW}" height="{PH}" href="{jpg(im)}" preserveAspectRatio="none"/>')
    parts.append(f'<text x="{x + PW / 2}" y="{TOP + PH + 32}" fill="#fff" font-size="26" text-anchor="middle">{lab}</text>')
    if line is not None: parts.append(f'<line x1="{x + line:.1f}" y1="{TOP}" x2="{x + line:.1f}" y2="{TOP + PH}" stroke="#ffd400" stroke-width="4"/>')
    if lab == 'middle': parts.append(f'<line x1="{x + PW / 2}" y1="{TOP}" x2="{x + PW / 2}" y2="{TOP + PH}" stroke="{OR}" stroke-width="3" stroke-dasharray="12 10"/>')
    if grp: groups.setdefault(grp, []).append(x)
for grp, title, anchor in [('A', 'scan 4 start → right column', 'middle'), ('B', 'start → middle', 'middle')]:
    x0, x1 = min(groups[grp]) - 10, max(groups[grp]) + PW + 10
    parts.append(f'<rect x="{x0}" y="{TOP - 10}" width="{x1 - x0}" height="{PH + 20}" fill="none" stroke="{OR}" stroke-width="4"/>')
    parts.append(f'<text x="{(x0 + x1) / 2 if anchor == "middle" else x1}" y="{TOP - 20}" fill="{OR}" font-size="26" text-anchor="{anchor}">{title}</text>')
parts.append('</svg>'); svg = '\n'.join(parts)
(slides / 'assets' / 'scan_start_face.svg').write_text(svg, encoding='utf-8'); print('svg', len(svg.encode()), 'bytes; panels at', xs, 'BW', BW, 'mid', mid)
def rep(path, pairs):
    p = pathlib.Path(path); t = p.read_text(encoding='utf-8')
    for old, new in pairs:
        assert t.count(old) == 1, (path, old[:60], t.count(old)); t = t.replace(old, new)
    p.write_text(t, encoding='utf-8'); print('edited', path)
rep(slides / 'src/m21.html', [
    ('rewritten 2026-10-03 after RESULTS_scan_boundary.md (merge ce7ff99) ============', 'rewritten 2026-10-03 after RESULTS_scan_boundary.md (merge ce7ff99); "start -> middle" panel added 2026-10-03 evening after RESULTS_scan_layer.md (751599d) ============'),
    ('control rev3 does not; AdaIN band/interior 0.95 vs SaMam 1.90 -->', 'control rev3 does not; AdaIN band/interior 0.95 vs SaMam 1.90. RESULTS_scan_layer.md @751599d: roll4 (scan 4 started at column W/2, all six SSM modules) paints the face at W/2 in 7/9 face cases and clears the sharp left face in 6/6 follow cases; no single SSM module reproduces it (0/6) -->'),
    ('and, framed in orange, the output after moving the start of scan 4 to the right column: left edge with at most a faint washed-out remnant, face on the right edge."', 'then, framed in orange, the output after moving the start of scan 4 to the right column: left edge with at most a faint washed-out remnant, face on the right edge; and, in a second orange frame, the middle columns of the output after moving the start of scan 4 to the middle column (dashed line): the face is painted there."'),
    ('(cows f0 x s00: id_raw, padL_raw, rev4_both_raw; code_scan/swap_scan.py) @ce7ff99 -->', '(cows f0 x s00: id_raw, padL_raw, rev4_both_raw; code_scan/swap_scan.py) @ce7ff99; rebuilt by tools/add_roll4_panel_20261003.py with the roll4_raw panel (code_scan/layer_scan.py, RESULTS_scan_layer.md @751599d) -->'),
    ('<div class="lim">Pad left: 9/9 move · scan start moved: 6/9 follow · s05, s06 region faces stay</div>', '<div class="lim">Pad left: 9/9 · start → right: 6/9 · start → middle: 7/9 · s05, s06 region faces stay</div>'),
    ('lady-running x s06 faint) @ce7ff99 -->', 'lady-running x s06 faint) @ce7ff99; RESULTS_scan_layer.md @751599d roll4: face at column W/2 in 7/9 (not horsejump-high x s06 [obstacle at W/2], lady-running x s06 [faint]) -->'),
    ('<p class="src">src: research/cpu_leakage/RESULTS_scan_boundary.md · Appendix A16</p>', '<p class="src">src: research/cpu_leakage/RESULTS_scan_boundary.md · RESULTS_scan_layer.md · Appendix A16</p>'),
    ('Move that scan\'s start to the right column (two different edits): the face moves to the right edge (6/9; a faint washed-out remnant can stay on the left, e.g. cows, rhino); moving the other column scan\'s start does nothing.', 'Move that scan\'s start to the right column (two different edits): the face moves to the right edge (6/9; a faint washed-out remnant can stay on the left, e.g. cows, rhino); start it in the middle column and the face is painted in the middle (7/9) while the left edge clears; moving the other column scan\'s start does nothing.'),
    ('<li>Limits: faces spread over flat sand / grass (s05, s06) stay under every edit; which layer, and why scan 4 rather than scans 1–3, is open;', '<li>Limits: faces spread over flat sand / grass (s05, s06) stay under every edit; no single SSM module reproduces the move (0/6), so it is cumulative over the six modules; warming scan 4\'s start alone leaves the face (5/6), warming all four scans removes it (6/6) but paints a new face on the right edge in one case; why scan 4 rather than scans 1–3 is open;'),
])
rep(slides / 'src/a16.html', [
    ('<p class="qual">Per-case % vs the original output, then averaged; VGG distances are proxies, no confidence intervals. Faces remain on s05, s06.</p>', '<p class="qual">Per-case % vs original output; VGG proxies, no confidence intervals. Faces remain on s05, s06. Scan-4 start moved: face follows 6/9, 7/9.</p><!-- src: research/cpu_leakage/RESULTS_scan_boundary.md @ce7ff99 (rev4 / swap34 6/9); RESULTS_scan_layer.md @751599d (roll4 7/9; E1, E2, G1M1, G1M2, G2M1, G2M2 alone 0/6) -->'),
    ('which layer produces it is untested.</li>', 'which layer produces it was untested on 09-30; the 10-03 layer study (RESULTS_scan_layer.md) found no single module responsible (0/6), the move only appears when all six SSM modules are edited.</li>'),
])
rep(slides / 'script/SCRIPT.md', [
    ('Move that scan\'s start to the right column and the face moves to the right edge, six of nine. Faces over flat sand', 'Move that scan\'s start to the right column or to the middle, and the face moves with it: six and seven of nine. Faces over flat sand'),
    ('把这条扫描的起点挪到右列，人脸挪到右边缘，九例中六例。', '把这条扫描的起点挪到右列或挪到中间，人脸跟着挪：九例中六例和七例。'),
    ('## 21 · The static face is a scan-start artefact (Speaker 4 · 0:40 · 93 words)', '## 21 · The static face is a scan-start artefact (Speaker 4 · 0:40 · 97 words)'),
    ('addendum 6/9 for swap34 / rev4; s05 / s06 region-wide faces) -->', 'addendum 6/9 for swap34 / rev4; s05 / s06 region-wide faces) · research/cpu_leakage/RESULTS_scan_layer.md @751599d (roll4: face at the middle column in 7/9) -->'),
    ('Total: **2006 words ≈ 14:20 at 140 words per minute**', 'Total: **2010 words ≈ 14:21 at 140 words per minute**'),
    ('Speaker 4 507 words ≈ 3:37', 'Speaker 4 511 words ≈ 3:39'),
])
rep(slides / 'src/a15.html', [('(script/SCRIPT.md, 2006 words at 140 words per minute = 14:20)', '(script/SCRIPT.md, 2010 words at 140 words per minute = 14:21)')])
rep(slides / 'README.md', [
    ('is written against the final slide text: 2,006 words ≈ 14:20 at 140 words per minute;', 'is written against the final slide text: 2,010 words ≈ 14:21 at 140 words per minute;'),
    ('Script §21 = 93 words (0:40); total 2,006 words ≈ 14:20. A16 unchanged.\n', 'Script §21 = 93 words (0:40); total 2,006 words ≈ 14:20. A16 unchanged.\n\n2026-10-03 (evening): `assets/scan_start_face.svg` rebuilt by `tools/add_roll4_panel_20261003.py` with a fifth panel — the middle columns of the output after moving the start of scan 4 to the middle column, where the face is now painted (`research/cpu_leakage/RESULTS_scan_layer.md` @751599d: 7/9 face cases; the sharp left face clears in 6/6 follow cases; no single SSM module reproduces the move, 0/6). NOTE line and cues of page 21 and the caption of A16 updated; script §21 = 97 words (still 0:40); total 2,010 words ≈ 14:21. The four other panels are regenerated from the same code and inputs (id / padL via `code_scan/harness.py`, rev4 via `code_scan/swap_scan.py`), not copied from the morning build.\n'),
])
