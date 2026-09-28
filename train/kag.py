"""Kaggle 操作封装，只走 token（读 /data/samam/secrets/kaggle_token 进环境变量，绝不打印）。用系统 python3 跑（kaggle 包装在系统 python）。
子命令：
  quota                      打印 GPU 已用/剩余小时
  push <slug> [--timeout S]  slug 唯一性检查 + 配额检查（剩余 <3 h 拒绝）+ kernels push，状态写 train/state/<slug>.json
  status <slug>              打印并记录状态
  wait <slug> [--every 60]   轮询到 COMPLETE/ERROR/CANCEL 后自动 fetch
  fetch <slug>               下载输出到 results/r2/raw/<slug>/，把 results/*.json 复制到 results/r2/runs/，记录配额差 = 本 kernel 消耗
  list                       列出所有 state
  busy                       列出账号上 RUNNING/QUEUED 的 kernel（含别的 agent 的），空则打印 none；用于"同时只跑 1 个"检查
  myhours                    我（runner/state）已消耗的 GPU 小时合计
"""
import re, argparse
import glob
import json
import os
import shutil
import sys
import time
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)
stateDir = os.path.join(here, 'state')
resDir = os.path.join(root, 'results', 'r2')
minRemainH = 3.0
def loadToken():
    if 'KAGGLE_API_TOKEN' not in os.environ:
        with open('/data/samam/secrets/kaggle_token') as f:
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
    return {'usedH': round(used, 3), 'remainH': round(allowed - used, 3), 'allowedH': round(allowed, 2), 'reservedH': round(hours(g.time_reserved), 3), 'refreshAt': str(r.quota_refresh_time)}
def hiddenBurnH(needH):
    """state/hidden_gpu_until 里写一个 UTC 时间（如 2026-09-27T09:56:00Z）：到该时刻前账号上有个 API 看不见的 GPU 会话按 1×墙钟额外烧配额（A 07:46–08:17Z 实测总速率 2.0×）。返回本 kernel 运行期间它还会多吃的小时数。"""
    p = os.path.join(stateDir, 'hidden_gpu_until')
    if not os.path.isfile(p):
        return 0.0
    with open(p) as f:
        until = f.read().strip()
    try:
        t = time.mktime(time.strptime(until, '%Y-%m-%dT%H:%M:%SZ')) - time.timezone
    except ValueError:
        return 0.0
    return round(max(0.0, min(float(needH), (t - time.time()) / 3600)), 3)
def statePath(slug):
    return os.path.join(stateDir, slug + '.json')
def loadState(slug):
    p = statePath(slug)
    with open(p) as f:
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
        sys.exit(f'{kdir} 不存在')
    if os.path.exists(statePath(a.slug)) and not a.force:
        sys.exit(f'{a.slug} 已经 push 过（{statePath(a.slug)}），slug 必须唯一；确要重推加 --force')
    # 02:07Z 双推事故：调度器 02:04Z 已推 st-r2-abl-e-01，本机只查了 state 文件又推了一版 → 两个会话并行烧配额。此后先问 Kaggle：slug 已存在一律拒绝（--force 也不放行，重推=新版本=幽灵会话）
    try:
        kdir0 = os.path.join(here, 'kernels', a.slug)
        meta0 = json.load(open(os.path.join(kdir0, 'kernel-metadata.json')))
        r0 = api().kernels_status(meta0["id"])
        sys.exit(f"{a.slug} 已存在于 Kaggle（status {str(getattr(r0, 'status', r0)).split('.')[-1]}），禁止重推：登记在 orch/plan/B.json 的条目只由调度器推；手推前必须先 adopt:true 提交 GitHub")
    except SystemExit:
        raise
    except Exception:
        pass  # 404/不存在 → 可推
    k = api()
    q = quota(k)
    print('quota before:', json.dumps(q))
    if q['remainH'] < minRemainH:
        sys.exit(f"GPU 余量 {q['remainH']} h < {minRemainH} h，铁律：不启动")
    extraH = hiddenBurnH(a.needH or 0)
    if a.needH and q['remainH'] - extraH < a.needH + minRemainH:
        sys.exit(f"GPU 余量 {q['remainH']} h − 隐藏会话额外消耗 {extraH} h < 本 kernel 预计需要 {a.needH} h + 保底 {minRemainH} h，不启动")
    try:
        r = k.kernels_push(kdir, timeout=str(a.timeout) if a.timeout else None)
    except Exception as e:
        sys.exit(f'push 失败: {repr(e)[:400]}')
    url = getattr(r, 'url', None) or f"https://www.kaggle.com/code/{userOf(kdir)}/{a.slug}"
    err = getattr(r, 'error', None)
    if err:
        sys.exit(f'push 失败: {err}')
    st = {'slug': a.slug, 'user': userOf(kdir), 'url': url, 'pushedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'timeout': a.timeout, 'quotaBefore': q, 'status': 'pushed'}
    saveState(st)
    print('pushed:', url)
def getStatus(k, st):
    r = k.kernels_status(f"{st['user']}/{st['slug']}")
    s = str(r.status).split('.')[-1]
    msg = getattr(r, 'failure_message', None) or ''
    st['status'] = s
    st['failureMessage'] = msg
    st['statusAt'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    saveState(st)
    return s, msg
def cmdStatus(a):
    st = loadState(a.slug)
    s, msg = getStatus(api(), st)
    print(a.slug, s, msg)
def cmdFetch(a, k=None):
    k = k or api()
    st = loadState(a.slug)
    raw = os.path.join(resDir, 'raw', a.slug)
    os.makedirs(raw, exist_ok=True)
    k.kernels_output(f"{st['user']}/{st['slug']}", raw, file_pattern=getattr(a, 'pattern', None) or None, force=True, quiet=True, page_size=200)
    runsDir = os.path.join(resDir, 'runs')
    os.makedirs(runsDir, exist_ok=True)
    copied = []
    for p in glob.glob(os.path.join(raw, 'results', '*.json')):
        if os.path.basename(p).startswith('manifest_'):
            continue
        shutil.copyfile(p, os.path.join(runsDir, os.path.basename(p)))
        copied.append(os.path.basename(p))
    q = quota(k)
    st['quotaAfter'] = q
    metaP = os.path.join(here, 'kernels', a.slug, 'kernel-metadata.json')
    gpuKernel = json.load(open(metaP)).get('enable_gpu', True) if os.path.isfile(metaP) else True
    st['quotaDeltaH'] = round(q['usedH'] - st['quotaBefore']['usedH'], 3) if 'quotaBefore' in st else None
    wall = kernelWallH(raw, a.slug, st)
    st['wallH'] = wall
    st['gpuHoursUsed'] = wall if gpuKernel else 0.0
    st['accountingNote'] = 'GPU hours = kernel wall clock (log last timestamp, else push→terminal); quota delta kept separately because other sessions on the account also burn quota' if gpuKernel else 'CPU kernel: 0 GPU hours'
    st['fetchedAt'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    st['files'] = copied
    saveState(st)
    print(f"fetched {len(copied)} json -> {runsDir}; log/raw -> {raw}; kernel GPU hours (quota delta) {st['gpuHoursUsed']}")
def kernelWallH(raw, slug, st):
    """kernel 墙钟小时：优先取下载日志里最后一条的 time（秒，从 kernel 启动起算）；没有日志就用 pushedAt→statusAt（含排队，偏保守）。"""
    best = None
    for p in glob.glob(os.path.join(raw, '*.log')):
        try:
            with open(p) as f:
                ts = [float(x) for x in re.findall(r'"time":\s*([0-9.]+)', f.read())]
            if ts:
                best = max(best or 0.0, max(ts))
        except Exception:
            pass
    if st.get('status') == 'CANCEL_ACKNOWLEDGED' and st.get('timeout'):
        best = max(best or 0.0, float(st['timeout']))
    if best is not None:
        return round(best / 3600, 3)
    try:
        t0 = time.mktime(time.strptime(st['pushedAt'], '%Y-%m-%dT%H:%M:%SZ'))
        t1 = time.mktime(time.strptime(st.get('statusAt') or st['pushedAt'], '%Y-%m-%dT%H:%M:%SZ'))
        return round(max(0.0, t1 - t0) / 3600, 3)
    except Exception:
        return None
def cmdRebuild(a):
    """沙箱重启后从 Kaggle 重建 state/<slug>.json（重启韧性 §5②）：status 来自 kernels_status，pushedAt 取 kernels_list 的 lastRunTime（可用 --pushedAt 覆盖）。"""
    k = api()
    st = loadState(a.slug) if os.path.exists(statePath(a.slug)) else {'slug': a.slug, 'user': 'oppenheimersith', 'url': f'https://www.kaggle.com/code/oppenheimersith/{a.slug}'}
    if a.pushedAt:
        st['pushedAt'] = a.pushedAt
    elif 'pushedAt' not in st:
        for kn in k.kernels_list(mine=True, page_size=50):
            if str(getattr(kn, 'ref', '')).endswith('/' + a.slug) and getattr(kn, 'last_run_time', None):
                st['pushedAt'] = kn.last_run_time.strftime('%Y-%m-%dT%H:%M:%SZ')
    st['rebuiltAt'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    saveState(st)
    s, msg = getStatus(k, st)
    print(a.slug, s, st.get('pushedAt'), msg[:100])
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
    """账号上 RUNNING/QUEUED 的 GPU kernel → (list[(ref, status)], unknown)。铁律（BRIEF §5，协调者 08:32Z）：只查 st- 前缀且 24 h 内有 lastRunTime 的 kernel（optbugs-* 一律不查）；
    已记为终态的 (ref@lastRunTime) 缓存在 state/status_cache.json 不再查；任何一次 429 立即结束本轮并返回 unknown=True（调用方等 3 min 再查，绝不当空闲）。"""
    import datetime
    out, unknown = [], False
    now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    cacheP = os.path.join(stateDir, 'status_cache.json')
    cache = json.load(open(cacheP)) if os.path.isfile(cacheP) else {}
    try:
        kernels = k.kernels_list(mine=True, page_size=50)
    except Exception as e:
        return [('list', 'error ' + str(e)[:60].replace(' ', '_'))], True
    for kn in kernels:
        ref = str(getattr(kn, 'ref', '') or '')
        if '/' not in ref or not ref.split('/')[-1].startswith('st-'):
            continue
        lr = getattr(kn, 'last_run_time', None)
        if lr is not None and (now - lr.replace(tzinfo=None)).total_seconds() > 24 * 3600:
            continue
        key = f'{ref}@{lr}'
        if cache.get(key) in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'):
            continue
        try:
            r = k.kernels_status(ref)
        except Exception as e:
            err = str(e)
            out.append((ref, 'status_error_' + ('429' if '429' in err else err[:40].replace(' ', '_'))))
            unknown = True
            if '429' in err:
                break
            continue
        st = str(r.status).split('.')[-1]
        if st in ('RUNNING', 'QUEUED'):
            out.append((ref, st))
        elif st in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'):
            cache[key] = st
        time.sleep(1.0)
    os.makedirs(stateDir, exist_ok=True)
    with open(cacheP, 'w') as f:
        json.dump(cache, f, indent=1)
    return out, unknown
def cmdBusy(_):
    b, unknown = busyKernels(api())
    print((' '.join(f'{ref}:{st}' for ref, st in b) if b else 'none') + (' UNKNOWN' if unknown else ''))
def cmdSlots(_):
    """打印一行：<占用槽位数 或 -1(有 429/未知)> <明细>。autopilot 用第一个字段：<2 才 push。"""
    b, unknown = busyKernels(api())
    n = sum(1 for _, st in b if st in ('RUNNING', 'QUEUED'))
    print(-1 if unknown else n, ' '.join(f'{ref}:{st}' for ref, st in b) if b else 'none')
def myHours():
    tot = 0.0
    for p in glob.glob(os.path.join(stateDir, '*.json')):
        with open(p) as f:
            st = json.load(f)
        if 'slug' in st and st.get('gpuHoursUsed'):
            tot += st['gpuHoursUsed']
    return round(tot, 3)
def cmdMyHours(_):
    print(myHours())
def cmdList(_):
    for p in sorted(glob.glob(os.path.join(stateDir, '*.json'))):
        with open(p) as f:
            st = json.load(f)
        if 'slug' not in st:
            continue
        print(st['slug'], st.get('status'), st.get('pushedAt'), 'gpuH', st.get('gpuHoursUsed'), st.get('url'))
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('quota')
    p = sub.add_parser('push')
    p.add_argument('slug')
    p.add_argument('--timeout', type=int, default=11400, help='Kaggle 硬超时秒数，默认 3h10m（kernel 内自限 maxSec 应更小）')
    p.add_argument('--needH', type=float, default=0, help='本 kernel 预计 GPU 小时，余量不足则拒绝')
    p.add_argument('--force', action='store_true')
    sub.add_parser('status').add_argument('slug')
    p = sub.add_parser('fetch')
    p.add_argument('slug')
    p.add_argument('--pattern', default=None, help='只下载匹配此正则的输出文件')
    p = sub.add_parser('wait')
    p.add_argument('slug')
    p.add_argument('--every', type=int, default=60)
    p.add_argument('--maxWait', type=int, default=0)
    sub.add_parser('list')
    sub.add_parser('busy')
    sub.add_parser('myhours')
    r = sub.add_parser('rebuild'); r.add_argument('slug'); r.add_argument('--pushedAt', default=None)
    sub.add_parser('slots')
    a = ap.parse_args()
    {'quota': cmdQuota, 'push': cmdPush, 'status': cmdStatus, 'fetch': cmdFetch, 'wait': cmdWait, 'list': cmdList, 'busy': cmdBusy, 'slots': cmdSlots, 'myhours': cmdMyHours, 'rebuild': cmdRebuild}[a.cmd](a)
if __name__ == '__main__':
    main()
