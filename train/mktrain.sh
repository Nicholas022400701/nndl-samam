#!/bin/bash
# 用法: bash mktrain.sh <slug> [--resume <prevSlug>] [--variant raster|noloe|plainin] ；读 state/protocol.json 生成训练 kernel 目录 kernels/<slug>/
set -e
cd "$(dirname "$0")"
slug=$1; shift
resume=""; variant="base"; identity=1
while [ $# -gt 0 ]; do case "$1" in --resume) resume=$2; shift 2;; --variant) variant=$2; shift 2;; --identity) identity=$2; shift 2;; *) echo "bad arg $1"; exit 1;; esac; done
read batch iters maxSec ablMaxSec mamba ckpt < <(python3 -c "import json; p=json.load(open('state/protocol.json')); print(p['batch'], p['iterations'], p['trainMaxSec'], p['ablMaxSec'], p.get('mamba', 0), int(bool(p.get('ckptGrad', True))))")
{ [ "$variant" != "base" ] || [ "$identity" != "1" ]; } && maxSec=$ablMaxSec
cmd="python ext/train_short.py --upstream /kaggle/working/SaMam --vgg vgg_normalised.pth --data-tar data512.tar --extract-dir /kaggle/tmp/data512 --out /kaggle/working --iterations $iters --batch-size $batch --max-seconds $maxSec --seed 0 --num-workers 3 --variant $variant --identity $identity --mamba $mamba"
[ "$ckpt" = "0" ] && cmd="$cmd --no-ckpt-grad"
kernels="oppenheimersith/st-r2-data-01"
if [ -n "$resume" ]; then
  cmd="$cmd --checkpoint last.ckpt --prev-results /kaggle/input/kernels/oppenheimersith/$resume/results"
  kernels="$kernels oppenheimersith/$resume"
fi
files="samam_ext.py train_short.py ablate/__init__.py"
if [ -f /data/samam/results/r1/eval_list.json ]; then
  files="$files /data/samam/results/r1/eval_list.json /data/samam/common/metrics.py /data/samam/common/vendor/inception_artfid.py:vendor/inception_artfid.py"
  cmd="$cmd --eval-list ext/eval_list.json --metrics-py ext/metrics.py --art-inception art_inception.pth --eval-res 256,512 --eval-nstyles512 4"
fi
python3 mkkernel.py --slug "$slug" --files $files --datasets oppenheimersith/st-assets awsaf49/coco-2017-dataset steubk/wikiart --kernels $kernels --pip einops pytorch-lightning lpips scikit-image --cmd "$cmd"
rg -n -i "nicholas|022400701|区梓灏" "kernels/$slug/" && { echo "anonymity grep failed"; exit 1; }
echo "mktrain ok: $slug variant=$variant identity=$identity mamba=$mamba ckpt=$ckpt iters=$iters batch=$batch maxSec=$maxSec resume=$resume"
