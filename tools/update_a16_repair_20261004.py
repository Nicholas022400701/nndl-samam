"""2026-10-04: appendix A16 gets one line with the source-repair result (research/cpu_leakage/RESULTS_scan_repair.md @a606291); the
failure strip shrinks 412 -> 380 px to make room for the second caption line. Run from the repository root; then build/check/shot/audit."""
import pathlib
a16 = pathlib.Path('paper/slides/src/a16.html'); t = a16.read_text(encoding='utf-8')
pairs = [
    ('<div class="fig" style="width:1472px;margin:12px auto 0;background:#0a0a0a;border:var(--bw) solid var(--ink)"><img src="assets/boundary_failures.svg"', '<div class="fig" style="width:1359px;margin:12px auto 0;background:#0a0a0a;border:var(--bw) solid var(--ink)"><img src="assets/boundary_failures.svg"'),
    ('style="display:block;width:1456px;height:412px"></div>', 'style="display:block;width:1343px;height:380px"></div>'),
    ('Faces remain on s05, s06. Scan-4 start moved: face follows 6/9, 7/9.</p>', 'Faces remain on s05, s06. Scan-4 start moved: face follows 6/9, 7/9. Source repair, 29 cases: own-segment warm start 0/9 gone · all four scans warmed 6/9 gone, 3 new faces, 2.1× time · reflect-64 6/9 gone, no new face, 1.5× time.</p><!-- src: research/cpu_leakage/RESULTS_scan_repair.md @a606291 (Wseg 0/9, D_s +0.24%, 0.98x; Wall 6/9 gone + 3 new faces, D_s +2.91%, 41.8 s vs 19.6 s = 2.1x; pad64 6/9 gone, 0 new, D_s +13.71%, 29.9 s = 1.5x) -->'),
    ('the move only appears when all six SSM modules are edited.</li>', 'the move only appears when all six SSM modules are edited.</li><li>Source repair (RESULTS_scan_repair.md, pre-registered, 98 CPU forwards): a warm start of every scan from its own first row or column changes almost nothing (style distance +0.24 %) and leaves the face in 9/9; warming all four scans with the whole sequence clears the left edge in 6/9 at 2.1× time but paints a new face elsewhere in 3/9 (cows top, horsejump-high right edge, soccerball bottom-left); whole-image reflect-64 clears the six sharp edge faces with no new face, leaves the s05/s06 region faces, costs +13.7 % style distance (median) and 1.5× time. The upstream style distance does not see faces: removing them raises it 39–59 % on those cases. No variant passes the pre-registered rule; the practical repair stays the padded / local one in the table.</li>'),
]
for old, new in pairs:
    assert t.count(old) == 1, (old[:60], t.count(old)); t = t.replace(old, new)
a16.write_text(t, encoding='utf-8'); print('edited', a16)
