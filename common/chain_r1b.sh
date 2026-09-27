#!/bin/bash
# 链 A2：等链 A1 完成 → 按 env_summary.json 的 mamba.ok 生成 st-r1-eval-01 → push → wait/fetch → 聚合表。
cd /data/samam
log=common/state/chain_r1b.log
kag="python3 common/kag.py"
echo "$(date -u +%FT%TZ) chain b start" >> $log
while ! grep -q "chain done" common/state/chain_r1a.log 2>/dev/null; do sleep 60; done
m=$(python3 -c "import json; print(1 if json.load(open('results/r1/env_summary.json'))['mamba']['ok'] else 0)" 2>>$log || echo 0)
echo "$(date -u +%FT%TZ) env chain done, mamba=$m" >> $log
python3 common/gen_eval.py --slug st-r1-eval-01 --mamba $m >> $log 2>&1 || exit 1
$kag push st-r1-eval-01 --timeout 7000 --needH 1.5 >> $log 2>&1 || { echo "push eval failed" >> $log; exit 1; }
$kag wait st-r1-eval-01 --every 60 >> $log 2>&1
/data/samam/.venv/bin/python common/post_eval.py >> $log 2>&1
echo "$(date -u +%FT%TZ) chain b done" >> $log
