#!/usr/bin/env python3
"""Render paper/slides/script/SCRIPT.md as a .docx (the bilingual speaker script of the all-in-one package).
Usage: python3 tools/script_docx.py paper/slides/script/SCRIPT.md out.docx
Headings, paragraphs, the speaker table, **bold** and `code` runs are kept; HTML comments (<!-- src: ... -->) are dropped."""
import re, sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
src, out = sys.argv[1], sys.argv[2]
lines = open(src, encoding='utf-8').read().split('\n')
doc = Document()
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2); s.top_margin = s.bottom_margin = Cm(2)
def fonts(style, latin, ea, size, bold=None, color=None):
    style.font.name = latin; style.font.size = Pt(size)
    if bold is not None: style.font.bold = bold
    if color is not None: style.font.color.rgb = RGBColor(*color)
    rpr = style.element.get_or_add_rPr(); rf = rpr.find(qn('w:rFonts'))
    if rf is None: rf = OxmlElement('w:rFonts'); rpr.append(rf)
    for k in ('w:ascii', 'w:hAnsi', 'w:cs'): rf.set(qn(k), latin)
    rf.set(qn('w:eastAsia'), ea)
    for k in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'): rf.attrib.pop(qn(k), None)
fonts(doc.styles['Normal'], 'Calibri', 'Microsoft YaHei', 11)
fonts(doc.styles['Heading 1'], 'Calibri', 'Microsoft YaHei', 18, True, (0, 0, 0))
fonts(doc.styles['Heading 2'], 'Calibri', 'Microsoft YaHei', 14, True, (0, 0, 0))
doc.styles['Normal'].paragraph_format.space_after = Pt(6)
inline = re.compile(r'(\*\*.+?\*\*|`[^`]+`)')
def runs(par, text):
    for tok in inline.split(text):
        if not tok: continue
        if tok.startswith('**') and tok.endswith('**'): r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith('`') and tok.endswith('`'):
            r = par.add_run(tok[1:-1]); r.font.name = 'Consolas'
            r._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), 'Microsoft YaHei')
        else: par.add_run(tok)
def flushPar(buf):
    if buf: runs(doc.add_paragraph(), ' '.join(buf)); buf.clear()
def flushTable(rows):
    if not rows: return
    body = [r for r in rows if not re.fullmatch(r'\|[\s:|-]+\|', r.strip())]
    rows.clear()
    cells = [[c.strip() for c in r.strip().strip('|').split('|')] for r in body]
    t = doc.add_table(rows=len(cells), cols=max(len(c) for c in cells)); t.style = 'Table Grid'
    for i, row in enumerate(cells):
        for j, c in enumerate(row):
            p = t.cell(i, j).paragraphs[0]; runs(p, c)
            if i == 0:
                for r in p.runs: r.bold = True
    doc.add_paragraph()
par, table = [], []
for raw in lines:
    line = raw.rstrip()
    if re.fullmatch(r'\s*<!--.*-->\s*', line): continue
    if line.startswith('|'): flushPar(par); table.append(line); continue
    flushTable(table)
    if not line.strip(): flushPar(par); continue
    m = re.match(r'^(#{1,3})\s+(.*)$', line)
    if m: flushPar(par); runs(doc.add_heading(level=len(m.group(1))), m.group(2)); continue
    par.append(line.strip())
flushPar(par); flushTable(table)
cp = doc.core_properties; cp.author = '区梓灏'; cp.last_modified_by = '区梓灏'
cp.title = 'SaMam final presentation · speaker script (EN / 中)'; cp.subject = 'AI3003 NNDL course project'
doc.save(out); print(out, 'paragraphs', len(doc.paragraphs), 'tables', len(doc.tables))
