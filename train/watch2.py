#!/usr/bin/env python3
"""watch2.py — 每 180 s 查一次 (c)(d) 消融链五个 kernel 的状态，写 state/watch2.log；终态后 120 s（错开调度器拉取防 429）自动后处理：
训练 kernel → kfetch 拉 results/*.json、run.json、*.log、samples/*.jpg（不拉 .pt/.ckpt）到 results/r2/raw/<slug>/，并跑 abl_compare.py 对基线 st-r2-train-01 的损失曲线；
评测 kernel → post_eval.py --slug --tag。不推任何 kernel，不改任何 orch 文件。最长守 7 h。"""
import json, os, subprocess, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
api = KaggleApi(); api.authenticate()
U = 'oppenheimersith'
log = open('state/watch2.log', 'a')
def say(*x):
    s = time.strftime('%H:%M:%SZ', time.gmtime()) + ' ' + ' '.join(str(v) for v in x)
    print(s, flush=True); log.write(s + '\n'); log.flush()
def status(slug):
    try:
        r = api.kernels_status(f'{U}/{slug}')
        return str(getattr(r, 'status', r)).split('.')[-1], getattr(r, 'failure_message', '') or ''
    except Exception as e:
        return ('NOT_PUSHED' if '404' in str(e) else 'ERR'), str(e)[:120]
TERMINAL = {'COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCEL_REQUESTED'}
JOBS = {'st-r2-abl-c-01': ('train', 'abl_c'), 'st-r2-abl-d-01': ('train', 'abl_d'), 'st-r2-abl-c-ev-01': ('eval', 'abl-c'), 'st-r2-abl-d-ev-01': ('eval', 'abl-d'), 'st-r2-eval-03': ('eval', 'base2k'),
        'st-r2-base-s1-01': ('train', 'base_s1'), 'st-r2-abl-c-s1-01': ('train', 'abl_c_s1'), 'st-r2-base-s1-ev-01': ('eval', 'base-s1'), 'st-r2-abl-c-s1-ev-01': ('eval', 'abl-c-s1'), 'st-r2-abl-e2-01': ('train', 'abl_e2')}
if len(sys.argv) > 1:
    JOBS = {k: v for k, v in JOBS.items() if k in sys.argv[1:]}
done = {s: False for s in JOBS}
seen, firstRunning = {}, {}
t0 = time.time()
while not all(done.values()) and time.time() - t0 < 7 * 3600:
    for slug, (kind, tag) in JOBS.items():
        if done[slug]:
            continue
        st, msg = status(slug)
        if seen.get(slug) != st:
            say(slug, st, msg)
            seen[slug] = st
            if st == 'RUNNING':
                firstRunning[slug] = time.time()
        if st in TERMINAL:
            done[slug] = True
            say(slug, 'terminal ->', 'post-processing after 120 s')
            time.sleep(120)
            try:
                if kind == 'eval':
                    r = subprocess.run([sys.executable, 'post_eval.py', '--slug', slug, '--tag', tag], capture_output=True, text=True)
                    say('post_eval', slug, 'rc', r.returncode, (r.stdout + r.stderr)[-1200:])
                else:
                    from kfetch import fetchMatching
                    raw = os.path.join('/data/samam/results/r2/raw', slug)
                    os.makedirs(raw, exist_ok=True)
                    got, pages = fetchMatching(api, f'{U}/{slug}', raw, r'(results/[^/]*\.json|samples/[^/]*\.jpg|[^/]*\.log)$')
                    say('pulled', slug, len(got), 'files in', pages, 'pages:', got[:12])
                    if os.path.isfile(os.path.join(raw, 'results', 'losses.json')):
                        r = subprocess.run([sys.executable, 'abl_compare.py', '--base', 'st-r2-train-01', '--abl', slug, '--name', tag], capture_output=True, text=True)
                        say('abl_compare', slug, 'rc', r.returncode, (r.stdout + r.stderr)[-800:])
            except Exception as e:
                say('post-processing error', slug, repr(e)[:300])
    if not all(done.values()):
        time.sleep(180)
say('watch2 exit', done)
