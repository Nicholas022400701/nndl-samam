#!/usr/bin/env python3
"""Collect the build report for the paper PDFs (used by .github/workflows/paper.yml; runs anywhere with pdfinfo/pdftotext).
For each document paper/<doc>/main.{pdf,log,tex}: page count (pdfinfo), Overfull/Underfull box counts and LaTeX errors
('!' lines) from the log, \\todo count in the non-comment part of the .tex, and the number of red 'figure not yet
produced' boxes in the PDF text. Copies the PDFs to <build>/<doc>.pdf, writes <build>/BUILD.md, appends the table to
$GITHUB_STEP_SUMMARY and key=value lines to $GITHUB_OUTPUT when those variables are set. Exit 1 when a PDF is missing,
a document exceeds --limit pages, a LaTeX error occurred, or an upstream check (--cjk-ok / --statics-ok) reported 0."""
import argparse, datetime, os, re, shutil, subprocess, sys
ap = argparse.ArgumentParser()
ap.add_argument('--docs', nargs='+', default=['progress', 'final'])
ap.add_argument('--limit', type=int, default=12)
ap.add_argument('--build', default='paper/build')
ap.add_argument('--cjk-log', default='')
ap.add_argument('--cjk-ok', type=int, default=1)
ap.add_argument('--statics-log', default='')
ap.add_argument('--statics-ok', type=int, default=1)
ap.add_argument('--engine', default='XeLaTeX')
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.makedirs(a.build, exist_ok=True)

def run(cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True, errors='replace').stdout
    except FileNotFoundError: return ''

rows, fail = [], []
for d in a.docs:
    tex, log, pdf = f'paper/{d}/main.tex', f'paper/{d}/main.log', f'paper/{d}/main.pdf'
    body = re.sub(r'(?<!\\)%.*', '', open(tex, encoding='utf-8').read()) if os.path.isfile(tex) else ''
    todo = len(re.findall(r'\\todo\{', body))
    logt = open(log, encoding='utf-8', errors='replace').read() if os.path.isfile(log) else ''
    over = len(re.findall(r'^Overfull', logt, re.M)); under = len(re.findall(r'^Underfull', logt, re.M))
    errs = re.findall(r'^! .*', logt, re.M)
    if os.path.isfile(pdf):
        m = re.search(r'^Pages:\s+(\d+)', run(['pdfinfo', pdf]), re.M); pages = int(m.group(1)) if m else -1
        boxes = run(['pdftotext', pdf, '-']).count('figure not yet produced')
        # widow heuristic (2026-09-29, after a one-line paragraph tail landed under a top float and looked like table
        # overflow): a short line (< 60 chars) ending with '.', preceded by a blank line, not table-like (no double space).
        widows = []
        for pg in range(1, max(pages, 0) + 1):
            prev = ''
            for line in run(['pdftotext', '-f', str(pg), '-l', str(pg), '-layout', pdf, '-']).split('\n'):
                s = line.strip()
                if s and len(s) < 60 and s.endswith('.') and '  ' not in s and prev == '': widows.append(f'p{pg}: {s}')
                prev = s
        shutil.copyfile(pdf, f'{a.build}/{d}.pdf')
    else:
        pages, boxes, widows = -1, -1, []; fail.append(f'{d}: no PDF produced')
    if pages > a.limit: fail.append(f'{d}: {pages} pages > limit {a.limit}')
    if errs: fail.append(f'{d}: {len(errs)} LaTeX error(s), first: {errs[0][:120]}')
    if boxes > 0: fail.append(f'{d}: {boxes} missing-figure box(es) in the PDF')
    rows.append((d, pages, over, under, len(errs), todo, boxes, errs[:5], widows))
if not a.cjk_ok: fail.append('figure sources contain CJK text (see check_fig_cjk output)')
if not a.statics_ok: fail.append('check_tex.py reported problems')

now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
sha = os.environ.get('GITHUB_SHA', '')[:7] or 'local'; runid = os.environ.get('GITHUB_RUN_ID', '')
hdr = '| document | pages | limit | Overfull | Underfull | LaTeX errors | \\todo | missing figures | widow lines? |\n|---|---|---|---|---|---|---|---|---|\n'
tab = hdr + ''.join(f'| {d} | {p if p >= 0 else "none"} | {a.limit} | {o} | {u} | {e} | {t} | {b if b >= 0 else "-"} | {len(w)} |\n'
                    for d, p, o, u, e, t, b, _, w in rows)
md = [f'# Paper build report\n', f'Built {now} from source commit `{sha}`' + (f' (run {runid})' if runid else '') +
      f' with {a.engine}; PDFs in this directory are overwritten by every build and are not hand-edited.\n', tab,
      f'Status: {"OK" if not fail else "FAILED - " + "; ".join(fail)}\n']
for d, *_, errs, widows in rows:
    if errs: md.append(f'\nFirst LaTeX errors in {d}/main.log:\n```\n' + '\n'.join(errs) + '\n```\n')
    if widows: md.append(f'\nPossible widow lines in {d}.pdf (heuristic, check by eye):\n```\n' + '\n'.join(widows) + '\n```\n')
if a.statics_log and os.path.isfile(a.statics_log):
    md.append('\nStatic checks (paper/verify/check_tex.py):\n```\n' + open(a.statics_log, encoding='utf-8', errors='replace').read().strip() + '\n```\n')
if a.cjk_log and os.path.isfile(a.cjk_log):
    md.append('\nFigure sources, CJK characters per file (tools/check_fig_cjk.py; must all be 0):\n```\n' + open(a.cjk_log, encoding='utf-8', errors='replace').read().strip() + '\n```\n')
open(f'{a.build}/BUILD.md', 'w', encoding='utf-8').write('\n'.join(md))
print('\n'.join(md))
if os.environ.get('GITHUB_STEP_SUMMARY'):
    open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8').write('\n'.join(md[:4]))
if os.environ.get('GITHUB_OUTPUT'):
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as f:
        for d, p, o, u, e, t, b, _, _w in rows: f.write(f'pages_{d}={p}\noverfull_{d}={o}\nerrors_{d}={e}\ntodo_{d}={t}\n')
        f.write(f'status={"ok" if not fail else "fail"}\nsummary={"; ".join(fail) or "all checks passed"}\n')
sys.exit(1 if fail else 0)
