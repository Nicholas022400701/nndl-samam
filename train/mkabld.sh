#!/bin/bash
# 用法: bash mkabld.sh <slug> [budgetSec=9000] [targetSamples=16000] [batches=8,4,2] [probeSteps=20]；生成 (d) patch 4 消融训练 kernel：
# ext/abl_d_driver.py 先探针（s/step、峰值显存，OOM 就降 batch）再按剩余时间盒正式训练；协议其余同基线（seed 0、lr 1e-4、crop 256、mamba 2、identity 1）。
set -e
cd "$(dirname "$0")"
slug=$1; budget=${2:-9000}; target=${3:-16000}; batches=${4:-8,4,2}; probe=${5:-20}
train="python ext/train_short.py --upstream /kaggle/working/SaMam --vgg vgg_normalised.pth --data-tar data512.tar --extract-dir /kaggle/tmp/data512 --seed 0 --num-workers 3 --variant base --identity 1 --mamba 2 --patch-size 4"
cmd="python ext/abl_d_driver.py --budget-sec $budget --target-samples $target --batches $batches --probe-steps $probe --out /kaggle/working --probe-out /kaggle/tmp/probe --train-args \"$train\""
python3 mkkernel.py --slug "$slug" --files samam_ext.py train_short.py ablate/__init__.py abl_d_driver.py --datasets oppenheimersith/st-assets awsaf49/coco-2017-dataset steubk/wikiart --kernels oppenheimersith/st-r2-data-01 --pip einops pytorch-lightning lpips scikit-image --cmd "$cmd"
rg -n -i "nicholas|022400701|区梓灏" "kernels/$slug/" && { echo "anonymity grep failed"; exit 1; }
echo "mkabld ok: $slug budget=$budget target=$target batches=$batches probe=$probe"
