"""Kaggle 操作封装（A 用；只走 token，读 /data/samam/secrets/kaggle_token 进环境变量，绝不打印）。系统 python3 跑。
  quota | push <slug> [--timeout S] [--needH H] [--force] | status <slug> | wait <slug> [--every 60] [--maxWait S] | fetch <slug> | busy | list | myhours
kernel 目录 common/kernels/<slug>/{kernel-metadata.json, main.py}；状态 common/state/<slug>.json；输出 results/r1/raw/<slug>/。
push 前做匿名自检（rg 姓名/账号）。"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)
stateDir = os.path.join(here, 'state')
rawDir = os.path.join(root, 'results', 'r1', 'raw')
minRemainH = 3.0
forbidden = re.compile(r'nicholas|022400701|区梓灏|ouzihao|nicholasu', re.I)
def loadToken():
    if 'KAGGLE_API_TOKEN' not in os.environ:
        with open(os.path.join(root, 'secrets', 'kaggle_token')) as f:
            os.environ['KAGGLE_API_TOKEN'] = f.read().strip()
def api():
    loadToken()
    from kaggle.api.kaggle_api_extended import KaggleApi
    a = KaggleApi()
    a.authenticate()
    return a
def hours(td):
    return td.total_seconds() / 3600 if hasattr(td, 'total_seconds') else float(td) / 3600
def quota(a=None):
    a = a or api()
    r = a.quota_view()
    g = r.gpu_quota
    used, allowed = hours(g.time_used), hours(g.total_time_allowed)
    return {'usedH': round(used, 3), 'remainH': round(allowed - used, 3), 'allowedH': round(allowed, 2), 'refreshAt': str(r.quota_refresh_time)}
def statePath(slug):
    return os.path.join(stateDir, slug + '.json')
def loadState(slug):
    with open(statePath(slug)) as f:
        return json.load(f)
def saveState(st):
    os.makedirs(stateDir, exist_ok=True)
    with open(statePath(st['slug']), 'w') as f:
        json.dump(st, f, indent=1)
def userOf(kdir):
    with open(os.path.join(kdir, 'kernel-metadata.json')) as f:
        return json.load(f)['id'].split('/')[0]
def checkAnon(kdir):
    for p in glob.glob(os.path.join(kdir, '*')):
        with open(p, 'rb') as f:
            for i, line in enumerate(f.read().decode('utf-8', 'replace').splitlines(), 1):
                if forbidden.search(line):
                    sys.exit(f'匿名自检失败 {p}:{i}: {line.strip()[:80]}')
def cmdQuota(_):
    print(json.dumps(quota()))
def cmdPush(a):
    kdir = os.path.join(here, 'kernels', a.slug)
    if not os.path.isfile(os.path.join(kdir, 'kernel-metadata.json')):
        sys.exit(f'{kdir} 不存在')
    if os.path.exists(statePath(a.slug)) and not a.force:
        sys.exit(f'{a.slug} 已 push 过，slug 必须唯一；确要重推加 --force')
    checkAnon(kdir)
    k = api()
    q = quota(k)
    print('quota before:', json.dumps(q))
    if q['remainH'] < minRemainH:
        sys.exit(f"GPU 余量 {q['remainH']} h < {minRemainH} h，铁律：不启动")
    if a.needH and q['remainH'] < a.needH:
        sys.exit(f"GPU 余量 {q['remainH']} h < 预计 {a.needH} h，不启动")
    r = k.kernels_push(kdir, timeout=str(a.timeout) if a.timeout else None)
    url = getattr(r, 'url', None) or f"https://www.kaggle.com/code/{userOf(kdir)}/{a.slug}"
    err = getattr(r, 'error', None)
    if err:
        sys.exit(f'push 失败: {err}')
    st = {'slug': a.slug, 'user': userOf(kdir), 'url': url, 'pushedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'timeout': a.timeout, 'quotaBefore': q, 'status': 'pushed'}
    saveState(st)
    print('pushed:', url)
def getStatus(k, st, tries=6):
    # Kaggle API 会 429（同账号多链同时轮询）；指数退避重试，绝不让 wait 链因一次 429 崩掉
    for i in range(tries):
        try:
            r = k.kernels_status(f"{st['user']}/{st['slug']}")
            break
        except Exception as e:
            if i == tries - 1:
                raise
            print(f'status error ({e}); treat as unknown, retry in 180 s', flush=True)
            time.sleep(180)
    s = str(r.status).split('.')[-1]
    msg = getattr(r, 'failure_message', None) or ''
    st['status'] = s
    st['failureMessage'] = msg
    st['statusAt'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    if (s in ('COMPLETE', 'ERROR') or 'CANCEL' in s) and 'endedAt' not in st:
        st['endedAt'] = st['statusAt']
    saveState(st)
    return s, msg
def cmdStatus(a):
    st = loadState(a.slug)
    s, msg = getStatus(api(), st)
    print(a.slug, s, msg)
def cmdFetch(a, k=None):
    k = k or api()
    st = loadState(a.slug)
    raw = os.path.join(rawDir, a.slug)
    os.makedirs(raw, exist_ok=True)
    k.kernels_output(f"{st['user']}/{st['slug']}", raw, force=True, quiet=True)
    q = quota(k)
    st['quotaAfter'] = q
    st['fetchedAt'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    st['quotaDeltaH'] = round(q['usedH'] - st['quotaBefore']['usedH'], 3) if 'quotaBefore' in st else None
    # 归属按 wall（push→终态）算：账号上可能有别人的/隐藏的 GPU 会话同时在烧配额，quota delta 会翻倍（2026-09-27 实测 2.0×）
    end = st.get('endedAt') or st.get('statusAt') or st['fetchedAt']
    st['wallH'] = round((time.mktime(time.strptime(end, '%Y-%m-%dT%H:%M:%SZ')) - time.mktime(time.strptime(st['pushedAt'], '%Y-%m-%dT%H:%M:%SZ'))) / 3600, 3)
    st['gpuHoursUsed'] = st['wallH']
    saveState(st)
    print(f"fetched -> {raw}; wall {st['wallH']} h (quota delta {st['quotaDeltaH']} h)")
def cmdWait(a):
    k = api()
    st = loadState(a.slug)
    t0 = time.time()
    while True:
        s, msg = getStatus(k, st)
        print(time.strftime('%H:%M:%S'), a.slug, s, msg, flush=True)
        if s in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCEL_REQUESTED') or 'ERROR' in s or 'CANCEL' in s:
            break
        if a.maxWait and time.time() - t0 > a.maxWait:
            print('wait 超时，退出（kernel 仍在跑）')
            return
        time.sleep(a.every)
    cmdFetch(a, k)
def busyKernels(k):
    # 铁律（BRIEF §5，08:31Z）：只查 st- 前缀且 24 h 内有 lastRunTime 的 kernel；每链每 3 min 最多 1 轮；429 视为未知（不当空闲）
    import datetime
    out = []
    cutoff = datetime.datetime.utcnow() - datetime.timedelta(hours=24)
    for kn in k.kernels_list(mine=True, page_size=50):
        ref = getattr(kn, 'ref', None)
        if not ref or '/' not in str(ref) or not str(ref).split('/')[1].startswith('st-'):
            continue
        lr = getattr(kn, 'last_run_time', None) or getattr(kn, 'lastRunTime', None)
        if lr is not None and lr.replace(tzinfo=None) < cutoff:
            continue
        try:
            r = k.kernels_status(kn.ref)
        except Exception as e:
            out.append((ref, f'UNKNOWN({str(e)[:40]})'))
            continue
        s = str(r.status).split('.')[-1]
        if s in ('RUNNING', 'QUEUED'):
            out.append((kn.ref, s))
    return out
def cmdBusy(_):
    b = busyKernels(api())
    print(' '.join(f'{ref}:{s}' for ref, s in b) if b else 'none')
def cmdMyHours(_):
    tot = 0.0
    for p in glob.glob(os.path.join(stateDir, '*.json')):
        with open(p) as f:
            st = json.load(f)
        if 'slug' in st and st.get('gpuHoursUsed'):
            tot += st['gpuHoursUsed']
    print(round(tot, 3))
def cmdList(_):
    for p in sorted(glob.glob(os.path.join(stateDir, '*.json'))):
        with open(p) as f:
            st = json.load(f)
        if 'slug' in st:
            print(st['slug'], st.get('status'), st.get('pushedAt'), 'gpuH', st.get('gpuHoursUsed'), st.get('url'))
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('quota')
    p = sub.add_parser('push')
    p.add_argument('slug')
    p.add_argument('--timeout', type=int, default=7200)
    p.add_argument('--needH', type=float, default=0)
    p.add_argument('--force', action='store_true')
    for c in ('status', 'fetch'):
        sub.add_parser(c).add_argument('slug')
    p = sub.add_parser('wait')
    p.add_argument('slug')
    p.add_argument('--every', type=int, default=180)
    p.add_argument('--maxWait', type=int, default=0)
    sub.add_parser('list')
    sub.add_parser('busy')
    sub.add_parser('myhours')
    a = ap.parse_args()
    {'quota': cmdQuota, 'push': cmdPush, 'status': cmdStatus, 'fetch': cmdFetch, 'wait': cmdWait, 'list': cmdList, 'busy': cmdBusy, 'myhours': cmdMyHours}[a.cmd](a)
if __name__ == '__main__':
    main()
