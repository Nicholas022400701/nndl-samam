#!/usr/bin/env python3
"""watch.py — 每 180 s 查一次 st-r2-eval-02 / st-r2-abl-e-01 状态（每链 ≤1 轮/3 min），写 state/watch.log；
eval-02 终态 → 自动 post_eval.py 拉 json/jpg/log 并出对比表；abl-e-01 终态 → 单文件拉 ckpt/model_only.pt + run/losses 到 dsets/st-r2-abl-e01-ckpt/（dataset 版本上传由人手做）。
不推任何 kernel，不改任何 orch 文件。"""
import json, os, shutil, subprocess, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
api = KaggleApi(); api.authenticate()
U = 'oppenheimersith'
log = open('state/watch.log', 'a')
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
done = {'st-r2-eval-02': False, 'st-r2-abl-e-01': False}
seen = {}
t0 = time.time()
while not all(done.values()) and time.time() - t0 < 4 * 3600:
    for slug in done:
        if done[slug]:
            continue
        st, msg = status(slug)
        if seen.get(slug) != st:
            say(slug, st, msg)
            seen[slug] = st
        if st in TERMINAL:
            done[slug] = True
            say(slug, 'terminal ->', 'post-processing')
            if slug == 'st-r2-eval-02':
                time.sleep(120)  # 刚 COMPLETE 时调度器也在拉，错开防 429
                r = subprocess.run([sys.executable, 'post_eval.py', '--slug', slug, '--tag', 'short'], capture_output=True, text=True)
                say('post_eval rc', r.returncode, (r.stdout + r.stderr)[-1500:])
            else:
                tmp = '/data/samam/tmp_able'
                os.makedirs(tmp, exist_ok=True)
                try:
                    from kfetch import fetchMatching
                    got, pages = fetchMatching(api, f'{U}/{slug}', tmp, r'(ckpt/model_only\.pt|results/run\.json|results/losses\.json|[^/]*\.log)$')
                    say('pulled', len(got), 'files in', pages, 'pages')
                except Exception as e:
                    say('pull error', repr(e)[:300])
                dst = 'dsets/st-r2-abl-e01-ckpt'
                for root, _, files in os.walk(tmp):
                    for f in files:
                        shutil.copy2(os.path.join(root, f), os.path.join(dst, f))
                        say('copied', f, os.path.getsize(os.path.join(dst, f)))
    if not all(done.values()):
        time.sleep(180)
say('watch exit', done)
