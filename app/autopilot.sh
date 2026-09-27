#!/bin/bash
# ⚠️ 13:02Z 起停用（协调者/agent E 新规矩）：沙箱链最多只到"推出下一个 kernel"，等/取/推下一个一律交给 kag-sched（见私有仓库 orch/README.md）。
#    新作业流程：python3 gen.py --slug <slug> ... → 用 MCP push_files 把 app/kernels/<slug>/ 与 orch/plan.json（jobs 追加一条）推到 main → 调度器 ≤15 min 内推 Kaggle、等、取回 results/r3/raw/<slug>/。
#    本脚本仅作历史记录；要跑必须 ALLOW_LEGACY=1（并且不要再挂 waitDone/fetch）。
[ "${ALLOW_LEGACY:-0}" = "1" ] || { echo "autopilot.sh 已停用：改用 kag-sched（orch/README.md）"; exit 2; }
# agent C 的后台接力链（用法：cd /data/samam/app && nohup bash autopilot.sh > /dev/null 2>&1 &）。日志 app/state/autopilot.log。
# 链：等 GPU 空闲（账号无 RUNNING/QUEUED kernel，间隔 2 min 两次确认；若 BRIEF 第 3 节出现"允许 2 个并发"则允许账号上已有 1 个在跑）
#     → push st-r3-bench-01（效率基准 + 高分辩率样例，≤ 0.6 h；SaMam 三种扫描实现 mamba-ssm 官方 wheel / chunk / loop 同测）→ 等结束并下载
#     → 读 bench.json 选 512 处最快的 SaMam 扫描实现（默认 mamba；mamba 则帧短边 480，否则 360）
#     → gen st-r3-video-01（含匿名自检）→ 等 GPU 空闲 → push（≤ 1.3 h）→ 等结束并下载 → chain done.
# push 被拒（如 "Maximum batch GPU session count of 2 reached"）→ 每 5 min 重试，最多 30 次；配额铁律拒绝则直接停。
# 08:30Z 起 BRIEF §3 允许 2 个并发（allowN=1：账号已有 1 个在跑仍可推），§5 限流铁律见 waitFree/waitDone 注释。
# 记账：kag.py fetch 用 kernel manifest 的 elapsedSec 墙钟记 gpuHoursUsed（配额差值受隐藏会话干扰会翻倍，仅作 quotaDeltaH 记录）。
# 每次 push 前：我的累计 GPU 小时 + 预计 ≤ 5 h（BRIEF 预算），账号余量 ≥ 3 h（kag.py push 内）。token 只进环境变量，不打印。
cd "$(dirname "$0")"
export KAGGLE_API_TOKEN=$(cat /data/samam/secrets/kaggle_token)
log=state/autopilot.log
capH=5.0
b1=${B1:-st-r3-bench-01}; v1=${V1:-st-r3-video-01}
say(){ echo "$(date -u +%H:%M:%S) $*" >> "$log"; }
allowN(){ grep -q "允许 2 个并发" /data/samam/BRIEF.md && echo 1 || echo 0; }
# BRIEF §5 限流铁律：每轮只调 1 次 kag.py busy（内部 1 次 list + 只查 st- 前缀 24 h 内的 kernel），轮间 ≥ 3 min；
# 输出不是 none 也不是严格的 "ref:RUNNING|QUEUED ..." 形式（含 429 / unknown / traceback）→ 视为未知，等 3 min 再查，绝不当空闲。
waitFree(){
  local n lim out
  while true; do
    lim=$(allowN); out=$(python3 kag.py busy 2>&1 | tail -1)
    if [ "$out" = "none" ]; then
      return 0
    elif [[ "$out" =~ ^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+:(RUNNING|QUEUED) ?)+$ ]]; then
      n=$(echo "$out" | wc -w)
      [ "$n" -le "$lim" ] && return 0
      say "gpu busy: $out (allow $lim), waiting 4 min"
      sleep 240
    else
      say "busy query unknown (${out:0:200}), waiting 3 min, not treated as free"
      sleep 180
    fi
  done
}
waitDone(){
  local slug=$1 st unk=0 i
  while true; do
    st=$(python3 kag.py status "$slug" 2>&1 | tail -1)
    case "$st" in
      *RUNNING*|*QUEUED*|*pushed*) unk=0; sleep 180;;
      *COMPLETE*|*ERROR*|*CANCEL*) break;;
      *) unk=$((unk+1)); say "$slug status unknown ($unk: ${st:0:160}), retry in 3 min"; [ "$unk" -ge 40 ] && { say "$slug status unknown 40 times (2 h), giving up this kernel"; exit 1; }; sleep 180;;
    esac
  done
  say "$slug: $st"
  for i in 1 2 3 4 5; do
    grep -q fetchedAt "state/kag/$slug.json" && break
    python3 kag.py fetch "$slug" >> "$log" 2>&1 || { say "fetch $slug failed (try $i), retry in 3 min"; sleep 180; }
  done
}
pushRun(){
  local slug=$1 needH=$2 tmo=$3 used
  used=$(python3 kag.py myhours)
  python3 -c "import sys; sys.exit(0 if float('$used') + float('$needH') <= $capH else 1)" || { say "my used $used h + need $needH h > cap $capH h, stop"; exit 1; }
  local try=0
  while true; do
    waitFree
    if python3 kag.py push "$slug" --timeout "$tmo" --needH "$needH" >> "$log" 2>&1; then break; fi
    try=$((try+1))
    if grep -q "铁律\|余量" <(tail -3 "$log"); then say "push $slug refused by quota rule, stop"; exit 1; fi
    [ "$try" -ge 30 ] && { say "push $slug failed $try times, stop"; exit 1; }
    say "push $slug failed (try $try, likely GPU session slots taken), retry in 5 min"
    sleep 300
  done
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
scan='chunk'
if p:
    d=json.load(open(p[0]))['methods']
    def sec(k):
        r=d.get(k,{}).get('res',{}).get('512',{})
        return None if r.get('oom') or 'sec' not in r else r['sec']
    c=[(sec(k),k.split(':')[1]) for k in ('samam:mamba','samam:chunk','samam:loop') if sec(k) is not None]
    if c: scan=min(c)[1]
print(scan)
PY
)
size=360; [ "$scan" = "mamba" ] && size=480
say "video scan choice: $scan, frame short side $size"
python3 gen.py --slug "$v1" --job video --scan "$scan" --size "$size" >> "$log" 2>&1 || { say "gen $v1 failed"; exit 1; }
rg -q -i "nicholas|022400701|区梓灏|ouzihao" "kernels/$v1/" && { say "anonymity grep failed on kernels/$v1"; exit 1; }
pushRun "$v1" 1.3 4200
say "chain done; my used $(python3 kag.py myhours) h; quota $(python3 kag.py quota 2>&1 | tail -1)"
