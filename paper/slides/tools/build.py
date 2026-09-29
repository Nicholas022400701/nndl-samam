#!/usr/bin/env python3
"""Assemble src/ fragments into index.html:
  src/00-head.html   <head> + CSS, up to <main id="deck">
  src/m??.html       main-flow pages (the talk, sorted by file name)
  src/a??.html       appendix pages (Q&A only, not in the talk flow; class appx, data-speaker, data-time=0:00, data-alabel/data-anum and a corner badge are added here;
                     a08b.html = continuation of A8: same number, label 'A8 (cont.)')
  src/99-tail.html   from </main> to the end (HUD, help, fallback-animation CSS, slide engine)
Section ids are renumbered s1…sN in order; edit src/, never index.html directly.
Usage: python3 tools/build.py   (run inside paper/slides/; prints the page table and per-speaker time)"""
import glob, os, re, sys
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here); os.chdir(root)
head = open('src/00-head.html', encoding='utf-8').read()
tail = open('src/99-tail.html', encoding='utf-8').read()
mains = sorted(glob.glob('src/m[0-9][0-9].html')); apps = sorted(glob.glob('src/a[0-9][0-9]*.html'))  # a08b.html = continuation page of A8 (label 'A8 (cont.)', same number)
out, rows, k = [], [], 0
def secs(t):
    a = t.split(':'); return int(a[0]) * 60 + int(a[1])
for f in mains + apps:
    s = open(f, encoding='utf-8').read().strip() + '\n'
    assert s.count('<section ') == 1 and s.count('</section>') == 1, f
    k += 1; appx = f in apps
    m = re.search(r'<section class="slide([^"]*)"([^>]*)>', s); cls, attrs = m.group(1), m.group(2)
    attrs = re.sub(r'\s*id="[^"]*"', '', attrs)
    if appx:
        cls = (cls + ' appx').strip(); attrs = re.sub(r'\s*data-time="[^"]*"', '', attrs); attrs = re.sub(r'\s*data-speaker="[^"]*"', '', attrs)
        attrs += ' data-time="0:00" data-speaker="Appendix · Q&A"'
    new = f'<section class="slide {cls}" id="s{k}"{attrs}>'
    s = s[:m.start()] + new + s[m.end():]
    if appx:
        mm = re.match(r'a(\d+)([a-z]?)\.html', os.path.basename(f)); n = int(mm.group(1)); cont = bool(mm.group(2))
        lab = f'A{n}' + (' (cont.)' if cont else '')
        new2 = new.replace(' id=', f' data-alabel="{lab}" data-anum="{n}" id=', 1); s = s.replace(new, new2, 1); new = new2
        s = s.replace(new, new + f'\n  <span class="abadge">Appendix {lab} · page {k}</span>', 1)
    t = re.search(r'data-time="([^"]*)"', s).group(1); sp = re.search(r'data-speaker="([^"]*)"', s).group(1)
    h2 = re.search(r'<h2>(.*?)</h2>', s, re.S); dt = re.search(r'data-title="([^"]*)"', s)
    title = re.sub(r'<[^>]+>', '', h2.group(1)) if h2 else (dt.group(1) if dt else '(untitled)')
    rows.append((k, os.path.basename(f), t, sp, title)); out.append(s)
html = head + '\n'.join(out) + tail
open('index.html', 'w', encoding='utf-8').write(html)
tot = {}; cum = 0
for k, f, t, sp, title in rows:
    cum += secs(t); tot[sp] = tot.get(sp, 0) + secs(t)
    print(f'{k:>2} {f:<28} {t:>5} {cum // 60}:{cum % 60:02d} {sp:<12} {title[:40]}')
print('speakers:', {k: f'{v // 60}:{v % 60:02d}' for k, v in tot.items()}, 'total', f'{cum // 60}:{cum % 60:02d}', 'main', len(mains), 'appendix', len(apps), 'bytes', len(html.encode()))
