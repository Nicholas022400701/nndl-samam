#!/bin/bash
# agent B 后台接力链（cd /data/samam/train && nohup bash autopilot.sh >/dev/null 2>&1 &），日志 state/autopilot.log。
# 阶段: 1) GPU 空闲 → push st-r2-speed-01 → 等结束下载  2) 等 state/TRAIN_READY(本人写好 protocol.py/mktrain.sh) 与 st-r2-data-01 COMPLETE
#       3) protocol.py 依据 speed.json 定协议并生成训练 kernel → GPU 空闲 → push → 等结束 → 只下载 results/samples  4) 失败且有 ckpt 则续训一次  5) 消融 pilot (e) 去恒等损失（协调者 07:3x 改定，论文空白点）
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
  sleep 180
  waitDone "$slug"
  python3 kag.py fetch "$slug" ${pattern:+--pattern "$pattern"} >> "$log" 2>&1
}
say "autopilot start; my used $(python3 kag.py myhours) h"
if ! grep -q fetchedAt state/st-r2-speed-01.json 2>/dev/null; then
  pushRun st-r2-speed-01 0.4 1800 ""
fi
say "stage1 done: $(cat /data/samam/results/r2/raw/st-r2-speed-01/results/speed.json 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); print([(r.get("mode"),r.get("batch"),r.get("secPerStep"),r.get("peakMemGB"),r.get("error","")[:60]) for r in d["runs"]])' 2>&1)"
while [ ! -f state/TRAIN_READY ]; do sleep 60; done
waitDone st-r2-data-01
say "data kernel: $(statusOf st-r2-data-01)"
python3 kag.py fetch st-r2-data-01 --pattern "^results/" >> "$log" 2>&1
grep -q "COMPLETE" state/st-r2-data-01.json || { say "data kernel not COMPLETE, stop"; exit 1; }
if [ ! -f state/protocol.json ]; then
  python3 protocol.py >> "$log" 2>&1 || { say "protocol.py failed (see log)"; exit 1; }
  say "protocol: $(python3 -c "import json; p=json.load(open('state/protocol.json')); print({k: p[k] for k in ('mode', 'batch', 'secPerStep', 'peakMemGB', 'iterations', 'needH', 'hybridOk')})")"
fi
bash mktrain.sh st-r2-train-01 >> "$log" 2>&1 || { say "mktrain failed"; exit 1; }
needH=$(python3 -c "import json; print(json.load(open('state/protocol.json'))['needH'])")
tmo=$(python3 -c "import json; print(json.load(open('state/protocol.json'))['kernelTimeoutSec'])")
pushRun st-r2-train-01 "$needH" "$tmo" "^results/|^samples/|^eval/"
if ! grep -q '"COMPLETE"' state/st-r2-train-01.json; then
  say "train-01 not COMPLETE; trying resume once"
  bash mktrain.sh st-r2-train-02 --resume st-r2-train-01 >> "$log" 2>&1 && pushRun st-r2-train-02 "$needH" "$tmo" "^results/|^samples/|^eval/"
fi
/data/samam/.venv/bin/python aggregate.py >> "$log" 2>&1
if [ -f state/ABL_READY ]; then
  bash mktrain.sh st-r2-abl-e-01 --identity 0 >> "$log" 2>&1 || { say "mktrain abl failed"; exit 1; }
  needH=$(python3 -c "import json; print(json.load(open('state/protocol.json'))['ablNeedH'])")
  tmo=$(python3 -c "import json; print(json.load(open('state/protocol.json'))['ablKernelTimeoutSec'])")
  pushRun st-r2-abl-e-01 "$needH" "$tmo" "^results/|^samples/|^eval/"
  /data/samam/.venv/bin/python aggregate.py >> "$log" 2>&1
fi
say "chain done; my used $(python3 kag.py myhours) h"
