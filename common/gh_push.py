"""收集 A 的文本产出，写成 GitHub MCP push_files 的参数文件（/tmp/push_args.json），不推权重/大文件。
python3 common/gh_push.py [--message MSG] [--withImages] [--imagesOnly] [--files a b c] [--maxTotalKB 980]
随后 mcp_run_tool(Github, push_files, arguments_file_path=/tmp/push_args.json)。MCP 参数文件上限 1 MiB → 超限就分批。
安全检查：内容里不得含 Kaggle token 原文（逐字比较，不打印）。>200 KB 的 JSON 自动压成单行。"""
import argparse
import base64
import glob
import json
import os
root = '/data/samam'
tok = open(os.path.join(root, 'secrets', 'kaggle_token')).read().strip()
textGlobs = ['common/*.py', 'common/*.md', 'common/*.sh', 'common/state/*.json', 'common/vendor/*.py', 'common/kernels/*/main.py', 'common/kernels/*/kernel-metadata.json', 'mech/*.py', 'mech/*.md', 'mech/out/*.json', 'results/r1/*.json', 'results/r1/*.md', 'results/r1/*.txt', 'results/r1/raw/*/results/manifest_*.json', 'results/r1/raw/*/results/*.jsonl', 'results/r1/raw/*/results/env_*.json', 'results/r1/raw/*/results/conc.json']
imgGlobs = ['results/r1/*.jpg', 'results/r1/*.png', 'results/r1/samples/*.jpg', 'mech/figs/*.png', 'results/r1/official_samples_sel/*.jpg']
def textEntry(p):
    s = open(p, encoding='utf-8', errors='replace').read()
    if tok in s:
        raise SystemExit(f'token found in {p}, abort')
    if p.endswith('.json') and len(s) > 200 * 1024:
        s = json.dumps(json.loads(s), separators=(',', ':'), ensure_ascii=False)
    return {'path': os.path.relpath(p, root), 'content': s}
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--message', default='A: R1 results')
    ap.add_argument('--withImages', action='store_true')
    ap.add_argument('--imagesOnly', action='store_true')
    ap.add_argument('--files', nargs='*', default=None)
    ap.add_argument('--maxImgKB', type=int, default=700)
    ap.add_argument('--maxTotalKB', type=int, default=980)
    a = ap.parse_args()
    files = []
    if a.files is not None:
        for p in a.files:
            p = os.path.join(root, p)
            files.append(textEntry(p) if not p.lower().endswith(('.jpg', '.png')) else {'path': os.path.relpath(p, root), 'content': base64.b64encode(open(p, 'rb').read()).decode()})
    else:
        for g in ([] if a.imagesOnly else textGlobs):
            for p in sorted(glob.glob(os.path.join(root, g))):
                files.append(textEntry(p))
        if a.withImages or a.imagesOnly:
            for g in imgGlobs:
                for p in sorted(glob.glob(os.path.join(root, g))):
                    if os.path.getsize(p) <= a.maxImgKB * 1024:
                        files.append({'path': os.path.relpath(p, root), 'content': base64.b64encode(open(p, 'rb').read()).decode()})
    tot = sum(len(f['content']) for f in files) // 1024
    if tot > a.maxTotalKB:
        raise SystemExit(f'payload {tot} KB > {a.maxTotalKB} KB (MCP 1 MiB limit), split the push: ' + ', '.join(f"{f['path']}({len(f['content']) // 1024}K)" for f in files if len(f['content']) > 100 * 1024))
    json.dump({'owner': 'Nicholas022400701', 'repo': 'nndl-samam', 'branch': 'main', 'message': a.message, 'files': files}, open('/tmp/push_args.json', 'w'))
    print(len(files), 'files,', tot, 'KB ->', '/tmp/push_args.json')
if __name__ == '__main__':
    main()
