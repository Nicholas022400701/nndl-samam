#!/bin/bash
# agent B 后台接力链（cd /data/samam/train && nohup bash autopilot.sh >/dev/null 2>&1 &），日志 state/autopilot.log。
# 阶段: 1) GPU 空闲 → push st-r2-speed-01 → 等结束下载  2) 等 state/TRAIN_READY(本人写好 protocol.py/mktrain.sh) 与 st-r2-data-01 COMPLETE
#       3) protocol.py 依据 speed.json 定协议并生成训练 kernel → GPU 空闲 → push → 等结束 → 只下载 results/samples  4) 失败且有 ckpt 则续训一次  5) 消融 pilot (e) 去恒等损失（协调者 07:3x 改定，论文空白点）
# 铁律: 每次 push 前账号余量 ≥3 h(kag.py 内)、我的累计 + 预计 ≤ capH；token 只进环境变量。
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
    sleep 120
  done
  say "$slug: $(statusOf "$slug")"
}
waitFree(){
  local b
  while true; do
    b=$(python3 kag.py busy 2>&1 | tail -1 | tr ' ' '\n' | grep -v "st-r2-data" | grep -c "RUNNING\|QUEUED")
    if [ "$b" = "0" ]; then
      sleep 150
      b=$(python3 kag.py busy 2>&1 | tail -1 | tr ' ' '\n' | grep -v "st-r2-data" | grep -c "RUNNING\|QUEUED")
      [ "$b" = "0" ] && return 0
    fi
    say "gpu busy ($(python3 kag.py busy 2>&1 | tail -1)), waiting"
    sleep 240
  done
}
pushRun(){
  local slug=$1 needH=$2 tmo=$3 pattern=$4 used
  used=$(python3 kag.py myhours)
  python3 -c "import sys; sys.exit(0 if float('$used') + float('$needH') <= $capH else 1)" || { say "my used $used h + need $needH h > cap $capH h, stop"; exit 1; }
  waitFree
  python3 kag.py push "$slug" --timeout "$tmo" --needH "$needH" >> "$log" 2>&1 || { say "push $slug failed"; exit 1; }
  say "pushed $slug (my used before: $used h)"
  sleep 180
  waitDone "$slug"
  python3 kag.py fetch "$slug" ${pattern:+--pattern "$pattern"} >> "$log" 2>&1
}
say "autopilot start; my used $(python3 kag.py myhours) h"
if ! grep -q fetchedAt state/st-r2-speed-01.json 2>/dev/null; then
  pushRun st-r2-speed-01 0.3 1500 ""
fi
say "stage1 done: $(cat /data/samam/results/r2/raw/st-r2-speed-01/results/speed.json 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); print([(r.get("mode"),r.get("batch"),r.get("secPerStep"),r.get("peakMemGB"),r.get("error","")[:60]) for r in d["runs"]])' 2>&1)"
while [ ! -f state/TRAIN_READY ]; do sleep 60; done
waitDone st-r2-data-01
say "data kernel: $(statusOf st-r2-data-01)"
python3 kag.py fetch st-r2-data-01 --pattern "^results/" >> "$log" 2>&1
grep -q "COMPLETE" state/st-r2-data-01.json || { say "data kernel not COMPLETE, stop"; exit 1; }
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
