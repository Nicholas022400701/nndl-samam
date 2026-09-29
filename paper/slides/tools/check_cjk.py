#!/usr/bin/env python3
"""Static self-check: no CJK character may reach the audience.
Scans the deck's visible text sources — index.html, src/*.html (m??/a??/00-head/99-tail), assets/*.svg, media/*.svg,
motion/src/*.ts(x) — after stripping HTML comments (<!-- -->), CSS/JS block comments (/* */) and // line comments.
Exit 1 when a CJK code point (U+3000–30FF, 3400–9FFF, F900–FAFF, FF00–FFEF) survives; prints file:line and a snippet.
Comments may stay in any language; anything that can render must be English.
Usage: python3 tools/check_cjk.py [--no-motion]   (run inside paper/slides/)"""
import glob, os, re, sys
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.dirname(here))
CJK = re.compile(r'[\u3000-\u30ff\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]')
def strip(text, kind):
    text = re.sub(r'<!--.*?-->', lambda m: '\n' * m.group(0).count('\n'), text, flags=re.S)
    text = re.sub(r'/\*.*?\*/', lambda m: '\n' * m.group(0).count('\n'), text, flags=re.S)
    if kind in ('ts', 'js'):
        text = re.sub(r'(^|\s)//[^\n]*', r'\1', text)
    return text
files = ['index.html'] + sorted(glob.glob('src/[0-9am][0-9-]*.html')) + sorted(glob.glob('assets/*.svg')) + sorted(glob.glob('media/*.svg'))
files = [f for f in files if not os.path.basename(f).startswith('old-')]
if '--no-motion' not in sys.argv:
    files += sorted(glob.glob('motion/src/*.ts')) + sorted(glob.glob('motion/src/*.tsx'))
bad = 0
for f in files:
    kind = 'ts' if f.endswith(('.ts', '.tsx')) else 'html'
    text = strip(open(f, encoding='utf-8').read(), kind)
    for i, line in enumerate(text.split('\n'), 1):
        m = CJK.search(line)
        if m:
            bad += 1; j = m.start()
            print(f'{f}:{i}: {line[max(0, j - 40):j + 40].strip()}')
print(f'checked {len(files)} files, {bad} lines with CJK -> {"FAIL" if bad else "ok"}')
sys.exit(1 if bad else 0)
