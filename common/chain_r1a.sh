#!/bin/bash
# 链 A1：等方向一 kernel 结束 → push st-r1-env-01 → 它 RUNNING 后 push st-r1-conc-01 并记录两者状态时间线 → 等 env 完成并 fetch → 整理样例图。
cd /data/samam
log=common/state/chain_r1a.log
py=python3
kag="$py common/kag.py"
echo "$(date -u +%FT%TZ) chain start" >> $log
while $kag busy | grep -q "optbugs-e1-lrsweep-02:RUNNING\|optbugs-e1-lrsweep-02:QUEUED"; do sleep 60; done
echo "$(date -u +%FT%TZ) optbugs kernel gone" >> $log
$kag push st-r1-env-01 --timeout 7000 --needH 1.5 >> $log 2>&1 || { echo "push env failed" >> $log; exit 1; }
tl=results/r1/concurrency_timeline.txt
: > $tl
for i in $(seq 1 60); do
  s=$($kag status st-r1-env-01 2>>$log | awk '{print $2}')
  echo "$(date -u +%FT%TZ) env=$s" >> $tl
  [ "$s" = "RUNNING" ] && break
  sleep 15
done
if [ "$s" = "RUNNING" ]; then
  $kag push st-r1-conc-01 --timeout 900 --needH 0.1 >> $log 2>&1 && echo "$(date -u +%FT%TZ) conc pushed" >> $tl || echo "$(date -u +%FT%TZ) conc push FAILED" >> $tl
  for i in $(seq 1 30); do
    e=$($kag status st-r1-env-01 2>>$log | awk '{print $2}')
    c=$($kag status st-r1-conc-01 2>>$log | awk '{print $2}')
    echo "$(date -u +%FT%TZ) env=$e conc=$c" >> $tl
    case "$c" in COMPLETE|ERROR|CANCEL*) break;; esac
    sleep 10
  done
  $kag fetch st-r1-conc-01 >> $log 2>&1
else
  echo "$(date -u +%FT%TZ) env never RUNNING within 15 min, conc test skipped" >> $tl
fi
$kag wait st-r1-env-01 --every 60 >> $log 2>&1
/data/samam/.venv/bin/python common/post_env.py >> $log 2>&1
echo "$(date -u +%FT%TZ) chain done" >> $log
