#!/bin/bash
# 链 A2 续（08:35Z 按 §5 新铁律重挂：每 3 min 查 1 次，429 视为未知再等 3 min）：等 st-r1-eval-01 终态 → fetch → post_eval.py。
cd /data/samam
log=common/state/chain_r1b.log
echo "$(date -u +%FT%TZ) resume chain b (previous wait crashed on 429)" >> $log
python3 common/kag.py wait st-r1-eval-01 --every 180 >> $log 2>&1
/data/samam/.venv/bin/python common/post_eval.py >> $log 2>&1
echo "$(date -u +%FT%TZ) chain b done (resumed)" >> $log
