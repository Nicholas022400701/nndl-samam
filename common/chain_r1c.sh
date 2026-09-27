#!/bin/bash
# 链 A3：并发复测。等 st-r1-eval-01 结束后，每 5 min 看账号：若有别人的 kernel 在 RUNNING（B/C 的），就 push 1 分钟探针 st-r1-conc-01；
# 成功 → 记两者状态时间线到 concurrency_timeline.txt 并 fetch；被拒（隐藏会话仍占槽）→ 10 min 后再试；最多试到 10:30Z。顺带每次记配额速率。
cd /data/samam
log=common/state/chain_r1c.log
tl=results/r1/concurrency_timeline.txt
kag="python3 common/kag.py"
echo "$(date -u +%FT%TZ) chain c start" >> $log
while ! grep -q "chain b done\|push eval failed" common/state/chain_r1b.log 2>/dev/null; do sleep 120; done
echo "$(date -u +%FT%TZ) eval chain finished, start conc retries" >> $log
while [ "$(date -u +%H%M)" -lt 1030 ]; do
  busy=$($kag busy 2>>$log)
  q1=$($kag quota 2>>$log | python3 -c "import sys,json; print(json.load(sys.stdin)['usedH'])"); t1=$(date +%s)
  if echo "$busy" | grep -q "RUNNING"; then
    if $kag push st-r1-conc-01 --timeout 900 --needH 0.1 --force >> $log 2>&1; then
      echo "$(date -u +%FT%TZ) --- retry while [$busy]: conc PUSHED (2nd slot free)" >> $tl
      for i in $(seq 1 40); do
        c=$($kag status st-r1-conc-01 2>>$log | awk '{print $2}')
        echo "$(date -u +%FT%TZ) conc=$c | busy: $($kag busy 2>>$log)" >> $tl
        case "$c" in COMPLETE|ERROR|CANCEL*) break;; esac
        sleep 10
      done
      $kag fetch st-r1-conc-01 >> $log 2>&1
      echo "$(date -u +%FT%TZ) conc test done: $c" >> $log
      break
    else
      echo "$(date -u +%FT%TZ) --- retry while [$busy]: conc push REJECTED: $(tail -1 $log)" >> $tl
    fi
  else
    echo "$(date -u +%FT%TZ) nothing RUNNING on account, skip probe" >> $log
  fi
  sleep 300
  q2=$($kag quota 2>>$log | python3 -c "import sys,json; print(json.load(sys.stdin)['usedH'])"); t2=$(date +%s)
  echo "$(date -u +%FT%TZ) quota rate over 5 min: $(python3 -c "print(round(($q2-$q1)*3600/($t2-$t1),2))")x | busy: $($kag busy 2>>$log)" >> $tl
  sleep 300
done
echo "$(date -u +%FT%TZ) chain c done" >> $log
