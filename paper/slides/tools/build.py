#!/usr/bin/env python3
"""把 src/ 里的片段拼成 index.html：
  src/00-head.html                 <head> + CSS，到 <main id="deck"> 为止
  src/m??.html                   主流页（演讲流，按文件名排序）
  src/a??.html                   附录页（Q&A 用，不在演讲流内；自动加 class appx、data-speaker=附录、data-time=0:00、角标）
  src/99-tail.html                 </main> 起到文件末尾（HUD、帮助、回退动画样式、翻页引擎）
section 的 id 由本脚本按顺序重编为 s1…sN；请改 src/，不要直接改 index.html。
用法：python3 tools/build.py   （在 paper/slides/ 下运行；打印页表与讲者用时）"""
import glob, os, re, sys
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here); os.chdir(root)
head = open('src/00-head.html', encoding='utf-8').read()
tail = open('src/99-tail.html', encoding='utf-8').read()
mains = sorted(glob.glob('src/m[0-9][0-9].html')); apps = sorted(glob.glob('src/a[0-9][0-9].html'))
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
        attrs += ' data-time="0:00" data-speaker="附录 · Q&A"'
    new = f'<section class="slide {cls}" id="s{k}"{attrs}>'
    s = s[:m.start()] + new + s[m.end():]
    if appx:
        n = k - len(mains)
        s = s.replace(new, new + f'\n  <span class="abadge">附录 A{n} · 第 {k} 页</span>', 1)
    t = re.search(r'data-time="([^"]*)"', s).group(1); sp = re.search(r'data-speaker="([^"]*)"', s).group(1)
    h2 = re.search(r'<h2>(.*?)</h2>', s, re.S); title = re.sub(r'<[^>]+>', '', h2.group(1)) if h2 else '(无标题)'
    rows.append((k, os.path.basename(f), t, sp, title)); out.append(s)
html = head + '\n'.join(out) + tail
open('index.html', 'w', encoding='utf-8').write(html)
tot = {}; cum = 0
for k, f, t, sp, title in rows:
    cum += secs(t); tot[sp] = tot.get(sp, 0) + secs(t)
    print(f'{k:>2} {f:<28} {t:>5} {cum // 60}:{cum % 60:02d} {sp:<12} {title[:40]}')
print('speakers:', {k: f'{v // 60}:{v % 60:02d}' for k, v in tot.items()}, 'total', f'{cum // 60}:{cum % 60:02d}', 'main', len(mains), 'appendix', len(apps), 'bytes', len(html.encode()))
