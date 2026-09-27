#!/bin/bash
# 链 A1 续：env 已 RUNNING；补做并发测试（push st-r1-conc-01，记两者状态与账号 busy 时间线）→ 等 env 完成并 fetch → 整理 → 写 chain done。
cd /data/samam
log=common/state/chain_r1a.log
kag="python3 common/kag.py"
tl=results/r1/concurrency_timeline.txt
echo "$(date -u +%FT%TZ) resume chain (previous instance killed by mistake at 07:48Z)" >> $log
echo "$(date -u +%FT%TZ) --- retry conc test; busy-before-push: $($kag busy 2>>$log)" >> $tl
e=$($kag status st-r1-env-01 2>>$log | awk '{print $2}')
if [ "$e" = "RUNNING" ]; then
  if $kag push st-r1-conc-01 --timeout 900 --needH 0.1 --force >> $log 2>&1; then
    echo "$(date -u +%FT%TZ) conc pushed" >> $tl
    for i in $(seq 1 40); do
      e=$($kag status st-r1-env-01 2>>$log | awk '{print $2}')
      c=$($kag status st-r1-conc-01 2>>$log | awk '{print $2}')
      echo "$(date -u +%FT%TZ) env=$e conc=$c | busy: $($kag busy 2>>$log)" >> $tl
      case "$c" in COMPLETE|ERROR|CANCEL*) break;; esac
      sleep 10
    done
    $kag fetch st-r1-conc-01 >> $log 2>&1
  else
    echo "$(date -u +%FT%TZ) conc push FAILED: $(tail -1 $log)" >> $tl
  fi
else
  echo "$(date -u +%FT%TZ) env not RUNNING ($e), conc test skipped" >> $tl
fi
$kag wait st-r1-env-01 --every 60 >> $log 2>&1
/data/samam/.venv/bin/python common/post_env.py >> $log 2>&1
echo "$(date -u +%FT%TZ) chain done" >> $log
