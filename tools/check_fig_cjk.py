#!/usr/bin/env python3
"""Count CJK characters in every figure source listed in paper/figs/convert_svgs.sh (MAP) and in paper/figs/*.svg.
Embedded raster data (data: URIs) is removed before counting, so only text/markup is inspected. The English-only
rule for figures (all figure text must be readable in the PDF built with Latin fonts) is enforced: exit 1 if any
source contains CJK, or if a MAP source is missing. Usage: python3 tools/check_fig_cjk.py  (from the repository root)."""
import glob, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
CJK = re.compile('[\u2e80-\u2fdf\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]')
DATA_URI = re.compile(r'data:[^"\')\s]*', re.S)
sh = open('paper/figs/convert_svgs.sh', encoding='utf-8').read()
m = re.search(r'declare -A MAP=\((.*?)\n\)', sh, re.S)
pairs = re.findall(r'\[([^\]]+)\]=(\S+)', m.group(1))
rows, bad, missing = [], 0, 0
for pdf, svg in pairs:
    if not os.path.isfile(svg):
        rows.append((svg, pdf, 'MISSING', '')); missing += 1; continue
    raw = open(svg, encoding='utf-8', errors='replace').read()
    txt = DATA_URI.sub('', raw)
    n = len(CJK.findall(txt))
    sample = ''.join(dict.fromkeys(CJK.findall(txt)))[:12]
    rows.append((svg, pdf, str(n), sample)); bad += n > 0
extra = [p for p in sorted(glob.glob('paper/figs/*.svg')) if p not in dict((s, 1) for _, s in pairs)]
for p in extra:
    txt = DATA_URI.sub('', open(p, encoding='utf-8', errors='replace').read()); n = len(CJK.findall(txt))
    rows.append((p, '(paper/figs, not in MAP)', str(n), '')); bad += n > 0
w = max(len(r[0]) for r in rows)
print(f'{"source":<{w}}  {"target pdf":<26} CJK  sample')
for r in sorted(rows):
    print(f'{r[0]:<{w}}  {r[1]:<26} {r[2]:>4}  {r[3]}')
print(f'\n{len(pairs)} MAP entries; {bad} source(s) with CJK text; {missing} missing.')
sys.exit(1 if (bad or missing) else 0)
