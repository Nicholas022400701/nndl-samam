"""2026-10-04 (区梓灏 "削"): make room on page 12 for the contribution table. (1) Drop the four long NeurIPS URL fields from
paper/refs.bib (plainnat prints url fields); pre-approved as the next-tier page cut (Notion handover 10.1). Each dropped field is kept
verbatim as a `% cut 2026-10-04` line above its entry, outside the entry where BibTeX ignores it, so it can be moved back. (2) Widen the
"Work done" column of the empty contribution table 4.0 -> 5.0 cm (the fixed widths then sum to 13.6 cm of the 17 cm text width; the
cells stay empty, nothing is filled in) and break its header before the parenthesis instead of inside "analysis". (3) Add the VARIANT AF6 header line. Usage: python3 tools/cut_bib_urls_20261004.py  (repo root)."""
import pathlib, re
bib = pathlib.Path('paper/refs.bib'); tex = pathlib.Path('paper/final/main.tex')
lines = bib.read_text(encoding='utf-8').split('\n'); out = []; n = 0; entryStart = None
for ln in lines:
    if ln.startswith('@'): entryStart = len(out)
    if re.match(r'\s*url\s*=', ln) and ('papers.nips.cc' in ln or 'proceedings.neurips.cc' in ln):
        assert entryStart is not None
        out.insert(entryStart, '% cut 2026-10-04 (天才, page budget; pre-approved next-tier cut, 区梓灏 "削"): ' + ln.strip().rstrip(',') + '  -- move back into the entry to restore')
        if out[-1].rstrip().endswith(','): out[-1] = out[-1].rstrip()[:-1]
        n += 1; continue
    out.append(ln)
assert n == 4, n
bib.write_text('\n'.join(out), encoding='utf-8'); print('cut', n, 'NeurIPS url fields in', bib)
t = tex.read_text(encoding='utf-8')
pairs = [
    ('\\begin{tabular}{@{}p{3.2cm}p{4.0cm}p{2.8cm}p{2.6cm}c@{}}', '\\begin{tabular}{@{}p{3.2cm}p{5.0cm}p{2.8cm}p{2.6cm}c@{}}'),  # layout 2026-10-04: Work-done column 4.0 -> 5.0 cm
    ('Member & Work done (experiments, code, analysis) & Sections written', 'Member & Work done\\newline (experiments, code, analysis) & Sections written'),  # layout 2026-10-04: header broke as "analy-sis" at 5.0 cm
    ('% VARIANT AF4 (2026-10-03, 天才):', '% VARIANT AF6 (2026-10-04, 天才): Sec. 4.3 + future work take the source-repair result (tools/rewrite_final_repair_20261004.py, RESULTS_scan_repair.md @a606291); four NeurIPS url fields cut from refs.bib and the contribution table\'s Work-done column widened 4.0 -> 5.0 cm (tools/cut_bib_urls_20261004.py, 区梓灏 "削"); 12 pages, 0 Overfull, the table still empty.\n% VARIANT AF4 (2026-10-03, 天才):'),
]
for old, new in pairs:
    assert t.count(old) == 1, (old[:60], t.count(old)); t = t.replace(old, new)
tex.write_text(t, encoding='utf-8'); print('edited', tex)
