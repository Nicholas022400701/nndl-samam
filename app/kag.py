"""Kaggle 操作封装（agent C）。只走 token（/data/samam/secrets/kaggle_token 进环境变量，绝不打印）。用系统 python3（kaggle 包在系统 python）。
  quota | push <slug> [--timeout S --needH H --force] | status <slug> | wait <slug> [--every 60] | fetch <slug> | list | busy | myhours
  adopt <slug> --pushedAt ISO [--fetch]   # 沙箱重启后凭 Kaggle 重建 state（重启韧性）
状态文件 app/state/kag/<slug>.json；输出下载到 results/r3/raw/<slug>/。busy 列出账号上 RUNNING/QUEUED 的 kernel（含别的 agent 的）。"""
import argparse
import glob
import json
import os
import sys
import time
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)
stateDir = os.path.join(here, 'state', 'kag')
resDir = os.path.join(root, 'results', 'r3')
minRemainH = 3.0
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
def cmdQuota(_):
    print(json.dumps(quota()))
def cmdPush(a):
    kdir = os.path.join(here, 'kernels', a.slug)
    if not os.path.isfile(os.path.join(kdir, 'kernel-metadata.json')):
        sys.exit(f'{kdir} 不存在，先 gen.py')
    if os.path.exists(statePath(a.slug)) and not a.force:
        sys.exit(f'{a.slug} 已经 push 过，slug 必须唯一；确要重推加 --force')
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
    saveState({'slug': a.slug, 'user': userOf(kdir), 'url': url, 'pushedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'timeout': a.timeout, 'quotaBefore': q, 'status': 'pushed'})
    print('pushed:', url)
def getStatus(k, st):
    r = k.kernels_status(f"{st['user']}/{st['slug']}")
    s = str(r.status).split('.')[-1]
    st['status'] = s
    st['failureMessage'] = getattr(r, 'failure_message', None) or ''
    st['statusAt'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    saveState(st)
    return s, st['failureMessage']
def cmdStatus(a):
    st = loadState(a.slug)
    try:
        s, msg = getStatus(api(), st)
    except Exception as e:
        print(a.slug, 'UNKNOWN', str(e)[:160].replace('\n', ' '))
        sys.exit(2)
    print(a.slug, s, msg)
def cmdFetch(a, k=None):
    k = k or api()
    st = loadState(a.slug)
    raw = os.path.join(resDir, 'raw', a.slug)
    os.makedirs(raw, exist_ok=True)
    k.kernels_output(f"{st['user']}/{st['slug']}", raw, force=True, quiet=True)
    q = quota(k)
    st['quotaAfter'] = q
    st['quotaDeltaH'] = round(q['usedH'] - st['quotaBefore']['usedH'], 3) if 'quotaBefore' in st else None
    st['fetchedAt'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    wall = None
    for p in glob.glob(os.path.join(raw, '**', 'manifest_*.json'), recursive=True):
        with open(p) as f:
            wall = json.load(f).get('elapsedSec')
    if wall is None:
        import datetime as dt
        f = '%Y-%m-%dT%H:%M:%SZ'
        wall = (dt.datetime.strptime(st['statusAt'], f) - dt.datetime.strptime(st['pushedAt'], f)).total_seconds()
        st['gpuHoursNote'] = 'wall clock push->finish (includes queue)'
    else:
        st['gpuHoursNote'] = 'kernel manifest elapsedSec'
    st['gpuHoursUsed'] = round(wall / 3600, 3)
    st['files'] = sorted(os.path.relpath(p, raw) for p in glob.glob(os.path.join(raw, '**', '*.json'), recursive=True))
    saveState(st)
    print(f"fetched -> {raw}; json files {st['files']}; kernel GPU hours (quota delta) {st['gpuHoursUsed']}")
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
    """BRIEF §5 限流铁律（08:30Z）：1 次 kernels list，只对 st- 前缀且 last_run_time 在 24 h 内（或未知）的 kernel 逐个查 status，
    optbugs-* 一律不查；任何 429 / 异常 → 返回 (None, 原因) 表示“未知”，调用方绝不能当“空闲”。"""
    import datetime as dt
    try:
        ks = k.kernels_list(mine=True, page_size=50)
    except Exception as e:
        return None, f'list error {str(e)[:160]}'
    now = dt.datetime.utcnow()
    out = []
    for kn in ks:
        ref = getattr(kn, 'ref', None) or ''
        if not ref.split('/')[-1].startswith('st-'):
            continue
        lrt = getattr(kn, 'last_run_time', None)
        if lrt is not None and (now - lrt.replace(tzinfo=None)).total_seconds() > 24 * 3600:
            continue
        try:
            r = k.kernels_status(ref)
        except Exception as e:
            return None, f'status error {ref} {str(e)[:160]}'
        st = str(r.status).split('.')[-1]
        if st in ('RUNNING', 'QUEUED'):
            out.append((ref, st))
    return out, None
def cmdBusy(_):
    b, err = busyKernels(api())
    if b is None:
        print('unknown', err.replace('\n', ' '))
        sys.exit(2)
    print(' '.join(f'{ref}:{st}' for ref, st in b) if b else 'none')
def myHours():
    tot = 0.0
    for p in glob.glob(os.path.join(stateDir, '*.json')):
        with open(p) as f:
            st = json.load(f)
        if st.get('gpuHoursUsed'):
            tot += st['gpuHoursUsed']
    return round(tot, 3)
def cmdMyHours(_):
    print(myHours())
def cmdList(_):
    for p in sorted(glob.glob(os.path.join(stateDir, '*.json'))):
        with open(p) as f:
            st = json.load(f)
        print(st['slug'], st.get('status'), st.get('pushedAt'), 'gpuH', st.get('gpuHoursUsed'), st.get('url'))
def cmdAdopt(a):
    """重启韧性：本机 state 丢了时，仅凭 Kaggle 上的 kernel 重建 state/kag/<slug>.json（1 次 status；--fetch 再加 1 次 output + 1 次 quota）。"""
    if os.path.exists(statePath(a.slug)) and not a.force:
        sys.exit(f'{a.slug} state 已存在，确要覆盖加 --force')
    st = {'slug': a.slug, 'user': a.user, 'url': f'https://www.kaggle.com/code/{a.user}/{a.slug}', 'pushedAt': a.pushedAt, 'adopted': True,
          'adoptedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'note': 'state rebuilt from Kaggle after sandbox reset; pushedAt from coordinator/kernel list'}
    k = api()
    s, msg = getStatus(k, st)
    print(a.slug, s, msg)
    if a.fetch and s == 'COMPLETE':
        cmdFetch(a, k)
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('quota')
    p = sub.add_parser('adopt'); p.add_argument('slug'); p.add_argument('--pushedAt', required=True, help='ISO UTC 如 2026-09-27T08:56:00Z'); p.add_argument('--user', default='oppenheimersith'); p.add_argument('--fetch', action='store_true'); p.add_argument('--force', action='store_true')
    p = sub.add_parser('push'); p.add_argument('slug'); p.add_argument('--timeout', type=int, default=4200); p.add_argument('--needH', type=float, default=0); p.add_argument('--force', action='store_true')
    for c in ('status', 'fetch'):
        sub.add_parser(c).add_argument('slug')
    p = sub.add_parser('wait'); p.add_argument('slug'); p.add_argument('--every', type=int, default=60); p.add_argument('--maxWait', type=int, default=0)
    sub.add_parser('list'); sub.add_parser('busy'); sub.add_parser('myhours')
    a = ap.parse_args()
    {'adopt': cmdAdopt, 'quota': cmdQuota, 'push': cmdPush, 'status': cmdStatus, 'fetch': cmdFetch, 'wait': cmdWait, 'list': cmdList, 'busy': cmdBusy, 'myhours': cmdMyHours}[a.cmd](a)
if __name__ == '__main__':
    main()
