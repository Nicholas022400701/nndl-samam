#!/bin/bash
# agent C 的后台接力链（用法：cd /data/samam/app && nohup bash autopilot.sh > /dev/null 2>&1 &）。日志 app/state/autopilot.log。
# 链：等 GPU 空闲（账号无 RUNNING/QUEUED kernel，间隔 2 min 两次确认；若 BRIEF 第 3 节出现"允许 2 个并发"则允许账号上已有 1 个在跑）
#     → push st-r3-bench-01（效率基准 + 高分辩率样例，≤ 0.6 h）→ 等结束并下载 → 读 bench.json 选 SaMam 更快的纯 torch 扫描实现（loop / chunk）
#     → gen st-r3-video-01（含匿名自检）→ 等 GPU 空闲 → push（≤ 1.3 h）→ 等结束并下载 → chain done。
# 每次 push 前：我的累计 GPU 小时 + 预计 ≤ 5 h（BRIEF 预算），账号余量 ≥ 3 h（kag.py push 内）。token 只进环境变量，不打印。
cd "$(dirname "$0")"
export KAGGLE_API_TOKEN=$(cat /data/samam/secrets/kaggle_token)
log=state/autopilot.log
capH=5.0
b1=${B1:-st-r3-bench-01}; v1=${V1:-st-r3-video-01}
say(){ echo "$(date -u +%H:%M:%S) $*" >> "$log"; }
allowN(){ grep -q "允许 2 个并发" /data/samam/BRIEF.md && echo 1 || echo 0; }
busyCount(){ local b; b=$(python3 kag.py busy 2>&1 | tail -1); [ "$b" = "none" ] && echo 0 || echo "$b" | wc -w; }
waitFree(){
  local n lim
  while true; do
    lim=$(allowN); n=$(busyCount)
    if [ "$n" -le "$lim" ]; then
      sleep 120
      n=$(busyCount); lim=$(allowN)
      [ "$n" -le "$lim" ] && return 0
    fi
    say "gpu busy: $(python3 kag.py busy 2>&1 | tail -1) (allow $lim), waiting"
    sleep 240
  done
}
waitDone(){
  local slug=$1 st
  while true; do
    st=$(python3 kag.py status "$slug" 2>&1 | tail -1)
    case "$st" in *RUNNING*|*QUEUED*|*pushed*) sleep 90;; *) break;; esac
  done
  say "$slug: $st"
  grep -q fetchedAt "state/kag/$slug.json" || python3 kag.py fetch "$slug" >> "$log" 2>&1
}
pushRun(){
  local slug=$1 needH=$2 tmo=$3 used
  used=$(python3 kag.py myhours)
  python3 -c "import sys; sys.exit(0 if float('$used') + float('$needH') <= $capH else 1)" || { say "my used $used h + need $needH h > cap $capH h, stop"; exit 1; }
  waitFree
  python3 kag.py push "$slug" --timeout "$tmo" --needH "$needH" >> "$log" 2>&1 || { say "push $slug failed"; exit 1; }
  say "pushed $slug (my used before: $used h)"
  sleep 150
  waitDone "$slug"
}
say "autopilot start; my used $(python3 kag.py myhours) h; quota $(python3 kag.py quota 2>&1 | tail -1)"
if [ ! -f "state/kag/$b1.json" ]; then
  pushRun "$b1" 0.6 3300
fi
scan=$(python3 - <<PY
import json,glob
p=glob.glob('/data/samam/results/r3/raw/$b1/**/bench.json', recursive=True)
scan='loop'
if p:
    d=json.load(open(p[0]))['methods']
    def sec(k):
        r=d.get(k,{}).get('res',{}).get('512',{})
        return None if r.get('oom') or 'sec' not in r else r['sec']
    l,c=sec('samam:loop'),sec('samam:chunk')
    if c is not None and (l is None or c<l): scan='chunk'
print(scan)
PY
)
say "video scan choice: $scan"
python3 gen.py --slug "$v1" --job video --scan "$scan" >> "$log" 2>&1 || { say "gen $v1 failed"; exit 1; }
rg -q -i "nicholas|022400701|区梓灏|ouzihao" "kernels/$v1/" && { say "anonymity grep failed on kernels/$v1"; exit 1; }
pushRun "$v1" 1.3 4200
say "chain done; my used $(python3 kag.py myhours) h; quota $(python3 kag.py quota 2>&1 | tail -1)"
