"""Orchestration probe 02: heartbeat for up to 240 s so the RUNNING session can be located and cancelled through the API."""
import json, os, re, time
t0 = time.time()
keys = sorted(k for k in os.environ if 'KAGGLE' in k.upper())
print('env keys:', keys, flush=True)
for k in keys:
    if any(w in k.upper() for w in ('TOKEN', 'KEY', 'SECRET', 'USER')):
        continue
    v = os.environ[k]
    if '@' in v or re.search(r'[A-Za-z0-9_-]{20,}', v):
        continue
    print(k, '=', v, flush=True)
n = 0
while time.time() - t0 < 240:
    n += 1
    print(f'heartbeat {n} t={time.time() - t0:.0f}s', flush=True)
    time.sleep(10)
with open('result.json', 'w') as f:
    json.dump({'heartbeats': n, 'seconds': round(time.time() - t0)}, f)
print('done', flush=True)
