#!/bin/bash
# 用法: bash mkeval.sh <slug> <trainSlug> [maxSeconds=2700]；生成独立评测 kernel 目录 kernels/<slug>/：挂 <trainSlug> 的输出，载 model_only.pt（退路 last.ckpt），
# R1 评测集 512+256 各 800 对 + A 的 metrics.py，逐分辩率落盘，硬时间预算 maxSeconds（kernel timeout 建议 3600，needH 0.5）。
set -e
cd "$(dirname "$0")"
slug=$1; trainSlug=$2; maxSec=${3:-2700}
evalList=/data/samam/results/r1/eval_list.json; metricsPy=/data/samam/common/metrics.py; vendorPy=/data/samam/common/vendor/inception_artfid.py
[ -f "$evalList" ] || evalList=ext_a/eval_list.json
[ -f "$metricsPy" ] || metricsPy=ext_a/metrics.py
[ -f "$vendorPy" ] || vendorPy=ext_a/vendor/inception_artfid.py
cmd="python ext/eval_ckpt.py --upstream /kaggle/working/SaMam --vgg vgg_normalised.pth --ckpt model_only.pt --out /kaggle/working --eval-list ext/eval_list.json --eval-res 512,256 --metrics-py ext/metrics.py --art-inception art_inception.pth --max-seconds $maxSec --mamba 2 --tag short"
python3 mkkernel.py --slug "$slug" --files samam_ext.py eval_ckpt.py ablate/__init__.py $evalList:eval_list.json $metricsPy:metrics.py $vendorPy:vendor/inception_artfid.py --datasets oppenheimersith/st-assets awsaf49/coco-2017-dataset steubk/wikiart --kernels oppenheimersith/$trainSlug --pip einops lpips scikit-image --cmd "$cmd"
rg -n -i "nicholas|022400701|区梓灏" "kernels/$slug/" && { echo "anonymity grep failed"; exit 1; }
echo "mkeval ok: $slug <- $trainSlug maxSec=$maxSec"
