#!/usr/bin/env python3
"""mkpush.py — 生成 GitHub MCP push_files 的 arguments 文件（≤1 MiB，文本文件）。
用法: python3 mkpush.py <out.json> "<commit message>" <path…>   （路径相对 /data/samam，如 results/r2/REPORT.md train/x.py）
规矩：拒绝 results/*/raw/ 下的路径（调度器领地，08:45Z）；拒绝二进制；匿名正则（Kaggle kernel 目录）命中即失败。"""
import json, os, re, sys
out, msg, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
ROOT = '/data/samam'
pat = re.compile(r'nicholas|022400701|区梓灏|ou\s?zihao|nicholasu|bnbu|\buic\b|hkbu|beijing normal|oppenheimersith|xschool|\bst-(r[1-3]|assets|baselines|orch|subset)', re.I)
files = []
for p in paths:
    p = p.replace(ROOT + '/', '', 1)
    if re.match(r'results/[^/]+/raw/', p):
        sys.exit(f'REFUSED (scheduler territory): {p}')
    if p.endswith(('.jpg', '.png', '.pt', '.ckpt', '.tar', '.gz', '.zip')):
        sys.exit(f'REFUSED (binary): {p}')
    s = open(os.path.join(ROOT, p), encoding='utf-8').read()
    if 'kernels/lab-' in p and pat.search(s):
        sys.exit(f'ANONYMITY HIT in {p}: {pat.search(s).group(0)}')
    files.append({'path': p, 'content': s})
payload = {'owner': 'Nicholas022400701', 'repo': 'nndl-samam', 'branch': 'main', 'message': msg, 'files': files}
json.dump(payload, open(out, 'w'), ensure_ascii=False)
n = os.path.getsize(out)
assert n < 1048576, f'payload {n} bytes > 1 MiB, split it'
print(f'{out}: {len(files)} files, {n} bytes')
