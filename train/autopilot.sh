#!/bin/bash
# agent B 后台接力链（cd /data/samam/train && nohup bash autopilot.sh >/dev/null 2>&1 &），日志 state/autopilot.log。
# 13:02Z 起：链只推出下一个 kernel 就退出；等待/取回/续跑(<slug>-r1)/消融 st-r2-abl-e-01 全部由 kag-sched 按 orch/plan.json 执行（见 orch/README.md）。
# 铁律: 每次 push 前账号余量 ≥3 h(kag.py 内)、我的累计(墙钟) + 预计 ≤ capH；push 被 GPU 会话数上限拒绝则每 5 min 重试；Kaggle 状态轮询每链 ≥3 min 一轮、只查 st- 前缀、429 视为未知；token 只进环境变量。
cd "$(dirname "$0")"
export KAGGLE_API_TOKEN=$(cat /data/samam/secrets/kaggle_token)
log=state/autopilot.log
capH=12.0
say(){ echo "$(date -u +%H:%M:%S) $*" >> "$log"; }
statusOf(){ python3 kag.py status "$1" 2>&1 | tail -1; }
termState(){ python3 -c "import json,sys; s=json.load(open('state/$1.json')).get('status',''); sys.exit(0 if s in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCEL_REQUESTED') else 1)" 2>/dev/null; }
waitDone(){
  local slug=$1
  while true; do
    python3 kag.py status "$slug" >/dev/null 2>&1
    termState "$slug" && break
    sleep 180
  done
  say "$slug: $(statusOf "$slug")"
}
waitFree(){
  # 协调者 08:32Z：账号 RUNNING+QUEUED <2 即可 push（允许 2 个并发，我的训练优先，A/C 各 ≤1）；每 3 min 最多查一轮；429/未知(-1) 绝不当空闲。
  local line n
  while true; do
    line=$(python3 kag.py slots 2>&1 | tail -1)
    n=${line%% *}
    case "$n" in 0|1) return 0;; esac
    say "gpu slots not free ($line), waiting 3 min"
    sleep 180
  done
}
pushRun(){
  local slug=$1 needH=$2 tmo=$3 pattern=$4 used out rc n=0
  used=$(python3 kag.py myhours)
  python3 -c "import sys; sys.exit(0 if float('$used') + float('$needH') <= $capH else 1)" || { say "my used $used h + need $needH h > cap $capH h, stop"; exit 1; }
  while true; do
    waitFree
    out=$(python3 kag.py push "$slug" --timeout "$tmo" --needH "$needH" 2>&1); rc=$?
    echo "$out" >> "$log"
    [ "$rc" = "0" ] && break
    if echo "$out" | grep -qi "session count\|Maximum batch\|GPU session"; then
      n=$((n + 1)); say "push $slug rejected by GPU session limit (try $n; hidden session, see A 08:17Z), retry in 5 min"; sleep 300; continue
    fi
    say "push $slug failed"; exit 1
  done
  say "pushed $slug (my used before: $used h)"
  [ "${handoff:-0}" = "1" ] && return 0
  sleep 180
  waitDone "$slug"
  python3 kag.py fetch "$slug" ${pattern:+--pattern "$pattern"} >> "$log" 2>&1
}
say "autopilot start; my used $(python3 kag.py myhours) h"
# 13:02Z 协调者/agent E 新规：沙箱链只负责"推出下一个 kernel"，之后的等/取/推下一个交给 kag-sched（私有仓库 orch/plan.json 登记，GitHub Actions 每 15 min 一轮）。
# 因此本链现在只做：若 st-r2-train-01 尚未 push → 定协议 → 生成 kernel → push → 退出。绝不在 push 后 wait/fetch/推 abl（会与调度器双推同一 slug）。
if [ -f state/st-r2-train-01.json ]; then say "st-r2-train-01 already pushed ($(python3 -c "import json; print(json.load(open('state/st-r2-train-01.json')).get('pushedAt'))")); nothing to do, kag-sched owns the rest"; exit 0; fi
[ -f state/protocol.json ] || { python3 protocol.py --trainH 7.2 >> "$log" 2>&1 || { say "protocol.py failed"; exit 1; }; }
bash mktrain.sh st-r2-train-01 >> "$log" 2>&1 || { say "mktrain failed"; exit 1; }
needH=$(python3 -c "import json; print(json.load(open('state/protocol.json'))['needH'])")
tmo=$(python3 -c "import json; print(json.load(open('state/protocol.json'))['kernelTimeoutSec'])")
handoff=1
pushRun st-r2-train-01 "$needH" "$tmo" ""
say "handed over to kag-sched (orch/plan.json); chain exits"
