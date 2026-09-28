"""用法: python3 gh_pull.py <saved_tool_result_path> <local_dir>：解析 get_file_contents 目录列表（download_url 带短期 token），立刻 curl 全部文件到 local_dir。"""
import json, os, subprocess, sys
raw = json.load(open(sys.argv[1]))
items = json.loads(raw['content'][0]['text'])
dest = sys.argv[2]
os.makedirs(dest, exist_ok=True)
ok = 0
for it in items:
    if it.get('type') != 'file' or not it.get('download_url'):
        continue
    p = os.path.join(dest, it['name'])
    r = subprocess.run(['curl', '-sSfL', '-o', p + '.tmp', it['download_url']], capture_output=True, text=True)
    if r.returncode == 0 and os.path.getsize(p + '.tmp') == it['size']:
        os.replace(p + '.tmp', p); ok += 1
    else:
        print('FAIL', it['name'], r.returncode, r.stderr[:100], os.path.getsize(p + '.tmp') if os.path.exists(p + '.tmp') else None)
print('ok', ok, 'of', sum(1 for i in items if i.get('type') == 'file'), '->', dest)
