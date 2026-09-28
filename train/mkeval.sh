#!/bin/bash
# 用法: bash mkeval.sh <slug> <trainSlug|-> [maxSeconds=2700] [extraDataset|-] [tag=short] [ckptName=model_only.pt]；生成独立评测 kernel 目录 kernels/<slug>/：挂 <trainSlug> 的输出（trainSlug 为 - 则不挂 kernel）
# 以及可选的私有 ckpt dataset <extraDataset>（非 COMPLETE 版本的 kernel 输出不会被挂载，所以 ckpt 走 dataset 兜底），载 model_only.pt（退路 last.ckpt），
# R1 评测集 512+256 各 800 对 + A 的 metrics.py，逐分辩率落盘，硬时间预算 maxSeconds（kernel timeout 建议 3600，needH 0.5）。
set -e
cd "$(dirname "$0")"
slug=$1; trainSlug=$2; maxSec=${3:-2700}; extraDs=${4:-}; tag=${5:-short}; ckptName=${6:-model_only.pt}
[ "$extraDs" = "-" ] && extraDs=""
[ "$trainSlug" = "-" ] && trainSlug=""
evalList=/data/samam/results/r1/eval_list.json; metricsPy=/data/samam/common/metrics.py; vendorPy=/data/samam/common/vendor/inception_artfid.py
[ -f "$evalList" ] || evalList=ext_a/eval_list.json
[ -f "$metricsPy" ] || metricsPy=ext_a/metrics.py
[ -f "$vendorPy" ] || vendorPy=ext_a/vendor/inception_artfid.py
cmd="python ext/eval_ckpt.py --upstream /kaggle/working/SaMam --vgg vgg_normalised.pth --ckpt $ckptName --out /kaggle/working --eval-list ext/eval_list.json --eval-res 512,256 --metrics-py ext/metrics.py --art-inception art_inception.pth --max-seconds $maxSec --mamba 2 --tag $tag"
python3 mkkernel.py --slug "$slug" --files samam_ext.py eval_ckpt.py ablate/__init__.py $evalList:eval_list.json $metricsPy:metrics.py $vendorPy:vendor/inception_artfid.py --datasets oppenheimersith/st-assets ${extraDs:+oppenheimersith/$extraDs} awsaf49/coco-2017-dataset steubk/wikiart ${trainSlug:+--kernels oppenheimersith/$trainSlug} --pip einops lpips scikit-image --cmd "$cmd"
rg -n -i "nicholas|022400701|区梓灏" "kernels/$slug/" && { echo "anonymity grep failed"; exit 1; }
echo "mkeval ok: $slug <- kernel=${trainSlug:-none} dataset=${extraDs:-none} maxSec=$maxSec tag=$tag ckpt=$ckptName"
