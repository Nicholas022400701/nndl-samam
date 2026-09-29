"""Static checks for the .tex skeletons (no TeX on this machine): brace balance per line-stripped file,
\\begin/\\end pairing, \\cite keys present in refs.bib, \\ref/\\eqref labels defined, bib entry syntax."""
import re,sys,os
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bib=open(os.path.join(root,'refs.bib'),encoding='utf-8').read()
bibkeys=set(re.findall(r'^@\w+\{([^,]+),',bib,re.M))
ok=True
def strip(s):
  s=re.sub(r'(?<!\\)%.*','',s); return s
for rel in ['progress/main.tex','final/main.tex']:
  t=open(os.path.join(root,rel),encoding='utf-8').read(); body='\n'.join(strip(l) for l in t.split('\n'))
  # control characters (a TAB once replaced "\t" of \textwidth after a re.sub replacement string was not escaped)
  ctl=[(i+1,repr(ch)) for i,l in enumerate(t.split('\n')) for ch in l if ord(ch)<32]
  if ctl: print(f'  CONTROL CHARS (TAB etc.) at lines: {ctl[:10]}'); ok=False
  if re.search(r'\{[\d.]+\s*extwidth\}',t): print('  BROKEN \\textwidth (missing backslash)'); ok=False
  b=body.replace('\\{','').replace('\\}','')
  depth=0; bad=None
  for i,ch in enumerate(b):
    if ch=='{': depth+=1
    elif ch=='}':
      depth-=1
      if depth<0: bad=i; break
  print(f'[{rel}] brace depth at end = {depth}', 'FIRST NEGATIVE at char %d'%bad if bad is not None else '')
  if depth!=0 or bad is not None: ok=False
  st=[]
  for m in re.finditer(r'\\(begin|end)\{(\w+\*?)\}',body):
    if m.group(1)=='begin': st.append(m.group(2))
    else:
      if not st or st[-1]!=m.group(2): print(f'  ENV MISMATCH: \\end{{{m.group(2)}}} vs stack {st[-3:]}'); ok=False
      else: st.pop()
  if st: print(f'  UNCLOSED ENVS: {st}'); ok=False
  else: print('  environments: all paired')
  cites=set(k.strip() for m in re.finditer(r'\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]*)\}',body) for k in m.group(1).split(','))
  missing=cites-bibkeys
  print(f'  cite keys used: {len(cites)}; missing in refs.bib: {sorted(missing) if missing else "none"}')
  if missing: ok=False
  labels=set(re.findall(r'\\label\{([^}]*)\}',body)); refs=set(re.findall(r'\\(?:eq)?ref\{([^}]*)\}',body))
  print(f'  labels: {len(labels)}; refs: {len(refs)}; undefined refs: {sorted(refs-labels) or "none"}; unused labels: {sorted(labels-refs) or "none"}')
  if refs-labels: ok=False
  print(f'  \\todo count: {len(re.findall(r"\\todo",body))}; \\pv count: {len(re.findall(r"\\pv",body))}; figfiles: {sorted(set(re.findall(r"\\figfile\{([^}]*)\}",body)))}')
# bib sanity: each entry's braces balance and required fields exist
ents=re.split(r'\n(?=@)',bib); n=0
for e in ents:
  if not e.startswith('@'): continue
  n+=1; k=re.match(r'@(\w+)\{([^,]+),',e); typ,key=k.group(1),k.group(2)
  if e.count('{')!=e.count('}'): print(f'  BIB BRACE MISMATCH in {key}'); ok=False
  need={'article':['author','title','journal','year'],'inproceedings':['author','title','booktitle','year'],'misc':['title']}[typ]
  miss=[f for f in need if not re.search(rf'^\s*{f}\s*=',e,re.M)]
  if miss: print(f'  BIB MISSING FIELDS {key}: {miss}'); ok=False
print(f'[refs.bib] entries: {n}; keys unique: {len(bibkeys)==n}; unused keys: {sorted(bibkeys-set(k for rel in ["progress/main.tex","final/main.tex"] for m in re.finditer(r"\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]*)\}",open(os.path.join(root,rel),encoding="utf-8").read()) for k in m.group(1).split(",")))}')
print('ALL OK' if ok else 'PROBLEMS FOUND'); sys.exit(0 if ok else 1)
