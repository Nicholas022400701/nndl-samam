#!/usr/bin/env python3
"""klog.py <slug> [--seconds 30] [--grep REGEX] [--out state/klog_<slug>.txt]：读 RUNNING kernel 的实时日志流（SSE，get_kernel_session_logs_stream，E 03:58Z 实证可用），
最多读 --seconds 秒或到 END_OF_LOG；原文追加到 --out，stdout 只打匹配 --grep 的行。每次调用 = 1 次 API 请求，只用于 st- 前缀 kernel。已结束的会话会返回持久化日志（application/json）。"""
import argparse, json, os, re, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionLogsStreamRequest
ap = argparse.ArgumentParser()
ap.add_argument('slug')
ap.add_argument('--seconds', type=float, default=30)
ap.add_argument('--grep', default=r'step \d+|MAIN DECISION|DRIVER DONE|probe|rc=|peak|oom|Error|error|params |auto-resume|setup|mamba|Traceback|resume|stopReason')
ap.add_argument('--out', default=None)
ap.add_argument('--user', default='oppenheimersith')
ap.add_argument('--wait-url', type=int, default=20)
a = ap.parse_args()
api = KaggleApi(); api.authenticate()
out = a.out or f'state/klog_{a.slug}.txt'
pat = re.compile(a.grep)
rq = ApiGetKernelSessionLogsStreamRequest()
rq.user_name, rq.kernel_slug, rq.wait_for_logs_url_seconds = a.user, a.slug, a.wait_url
t0 = time.time()
n = 0
with api.build_kaggle_client() as kc, open(out, 'a') as f:
    rs = kc.kernels.kernels_api_client.get_kernel_session_logs_stream(rq)
    ct = rs.headers.get('Content-Type', '') if hasattr(rs, 'headers') else str(type(rs))
    print(f'# content-type {ct} status {getattr(rs, "status_code", "?")}', flush=True)
    f.write(f'\n# ---- {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {a.slug} {ct}\n')
    if 'json' in ct and 'event-stream' not in ct:
        try:
            data = rs.json()
        except Exception:
            data = rs.text
        txt = json.dumps(data, ensure_ascii=False) if not isinstance(data, str) else data
        # 持久化日志：list of {time, stream_name, data}
        if isinstance(data, list):
            for e in data:
                line = e.get('data', '') if isinstance(e, dict) else str(e)
                f.write(line if line.endswith('\n') else line + '\n')
                if pat.search(line):
                    print(line.rstrip(), flush=True)
        else:
            f.write(txt + '\n')
            print(txt[:3000])
        sys.exit(0)
    for raw in rs.iter_lines(decode_unicode=True):
        if raw is None:
            continue
        line = raw if isinstance(raw, str) else raw.decode('utf-8', 'replace')
        if line.startswith('data:'):
            payload = line[5:].strip()
            try:
                d = json.loads(payload)
                text = d.get('data', d.get('message', payload)) if isinstance(d, dict) else str(d)
            except Exception:
                text = payload
        elif line.startswith(':') or line.startswith('event:') or not line.strip():
            if 'END_OF_LOG' in line:
                print('# END_OF_LOG', flush=True); break
            continue
        else:
            text = line
        if 'END_OF_LOG' in text:
            print('# END_OF_LOG', flush=True); break
        n += 1
        f.write(text if text.endswith('\n') else text + '\n')
        if pat.search(text):
            print(text.rstrip()[:400], flush=True)
        if time.time() - t0 > a.seconds:
            break
print(f'# {n} lines in {time.time()-t0:.0f}s -> {out}', flush=True)
