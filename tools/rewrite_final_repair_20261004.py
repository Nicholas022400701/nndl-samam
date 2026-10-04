"""2026-10-04: final/main.tex takes the source-repair result (research/cpu_leakage/RESULTS_scan_repair.md @a606291).
Sec. 4.3: the warm-start sentence re-read at 2x (the all-four warm start clears the left edge in 6/6 but paints a fragment elsewhere
in 3 of them) + the almost-free own-segment warm start (0/9). Conclusion future work: the padded start is no longer open, a learned
start is. Optional --cut-urls drops the four long NeurIPS URL fields in refs.bib (pre-approved next-tier cut) when the page budget
overflows. Usage: python3 tools/rewrite_final_repair_20261004.py [--cut-urls]  (run from the repository root)."""
import sys, pathlib
tex = pathlib.Path('paper/final/main.tex'); bib = pathlib.Path('paper/refs.bib')
def rep(path, pairs):
    t = path.read_text(encoding='utf-8')
    for old, new in pairs:
        assert t.count(old) == 1, (path, old[:70], t.count(old)); t = t.replace(old, new)
    path.write_text(t, encoding='utf-8'); print('edited', path)
rep(tex, [
    ('a warm start of all four scans removes the sharp fragment in 6 / 6 and paints one on the right edge in one case. The fragment is synthesised',
     'a warm start of all four scans clears the left edge in 6 / 6 but paints a fragment elsewhere in 3 of them, and a warm start of every scan from its own first row or column alone, almost free, leaves it in 9 / 9. The fragment is synthesised'),
    ('W4 1/6, Wall 6/6 + horsejump-high right edge); code = ARCHI/StyleEmbedder.py',
     'W4 1/6, Wall 6/6); RESULTS_scan_repair.md @a606291 (Wall re-read at 2x: new fragments in cows top, horsejump-high right edge, soccerball bottom-left = 3 of the 6; Wseg 0/9, D_s +0.24%, 0.98x time); code = ARCHI/StyleEmbedder.py'),
    ('a repair at the source of the leak (a learned or padded start for the fourth scan instead of the local blend) and testing whether \\stytr{} shares it;',
     'a learned start state for the four scans, since neither a padded start nor a full warm start repairs the leak cleanly (Sec.~\\ref{sec:r3}), and testing whether \\stytr{} shares it;'),
])
if '--cut-urls' in sys.argv:
    t = bib.read_text(encoding='utf-8'); n = 0
    for line in list(t.splitlines()):
        if line.strip().startswith('url') and ('papers.nips.cc' in line or 'proceedings.neurips.cc' in line):
            t = t.replace(line + '\n', ''); n += 1
    assert n == 4, n; bib.write_text(t, encoding='utf-8'); print('cut 4 NeurIPS url fields in', bib)  # cut 2026-10-04: pre-approved next-tier page cut (Notion 10.1)
