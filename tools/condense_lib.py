# -*- coding: utf-8 -*-
"""Line-based helpers shared by condense_progress.py / condense_final.py.
Visible text = part of a line before the first unescaped '%'. All edits keep the inline comment of the edited line
and the comment-only lines that follow a paragraph (they hold '% src:' and '% caveat verbatim' records)."""
import re
class Doc:
    def __init__(self, path):
        self.path = path
        self.lines = open(path, encoding='utf-8').read().split('\n')
    @staticmethod
    def split(l):
        m = re.search(r'(?<!\\)%', l)
        return (l[:m.start()], l[m.start():]) if m else (l, '')
    def find(self, prefix, desc=''):
        idx = [i for i, l in enumerate(self.lines) if l.startswith(prefix)]
        assert len(idx) == 1, (desc or prefix[:50], idx)
        return idx[0]
    def set_par(self, prefix, new_vis, desc=''):
        i = self.find(prefix, desc)
        vis, com = self.split(self.lines[i])
        self.lines[i] = new_vis.rstrip() + ((' ' + com) if com else '')
        return i
    def comments_after(self, i):
        j = i + 1
        while j < len(self.lines) and self.lines[j].startswith('%'):
            j += 1
        return j
    def cut_par(self, prefix, desc=''):
        """remove the paragraph line + following comment lines; return (index, comment lines incl. the inline one)."""
        i = self.find(prefix, desc)
        j = self.comments_after(i)
        vis, com = self.split(self.lines[i])
        coms = ([com] if com else []) + self.lines[i + 1:j]
        del self.lines[i:j]
        # collapse a double blank left behind
        if i < len(self.lines) and i > 0 and self.lines[i] == '' and self.lines[i - 1] == '':
            del self.lines[i]
        return i, coms
    def insert(self, i, new_lines):
        self.lines[i:i] = list(new_lines)
    def remove_env(self, label, desc=''):
        k = self.find(r'\label{' + label + '}', 'label ' + label)
        s = k
        while not re.match(r'\\begin\{(table|figure)', self.lines[s]):
            s -= 1
        env = re.match(r'\\begin\{(table|figure)', self.lines[s]).group(1)
        e = k
        while not self.lines[e].startswith(r'\end{' + env + '}'):
            e += 1
        block = self.lines[s:e + 1]
        del self.lines[s:e + 1]
        if s < len(self.lines) and s > 0 and self.lines[s] == '' and self.lines[s - 1] == '':
            del self.lines[s]
        return s, block
    def replace_exact(self, old, new, desc='', count=1):
        t = '\n'.join(self.lines)
        assert t.count(old) == count, (desc or old[:50], t.count(old))
        self.lines = t.replace(old, new).split('\n')
    def text(self):
        return '\n'.join(self.lines)
    def save(self):
        open(self.path, 'w', encoding='utf-8').write('\n'.join(self.lines))
def shorts_from_phase2b(path='/data/samam/tools/edit_phase2b.py'):
    src = open(path, encoding='utf-8').read()
    out = {}
    for name in ['GAP_SHORT', 'BA_SHORT', 'DE_SHORT', 'R4_SHORT']:
        m = re.search(name + r' = r"""(.*?)"""', src, re.S)
        assert m, name
        out[name] = m.group(1)
    return out
