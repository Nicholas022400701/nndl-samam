#!/bin/bash
# 用法: bash mktrain.sh <slug> [--resume <prevSlug>] [--variant raster|noloe|plainin] [--identity 0|1] [--no-eval] [--max-sec S] [--iters N] [--seed K] [--id-off N] ；读 state/protocol.json 生成训练 kernel 目录 kernels/<slug>/（--iters/--max-sec 覆盖 protocol 的步数/时间盒，消融对齐基线 step_002000 用 --iters 2000）
set -e
cd "$(dirname "$0")"
slug=$1; shift
resume=""; variant="base"; identity=1; noeval=0; maxSecOverride=""; itersOverride=""; seed=0; idoff=0
while [ $# -gt 0 ]; do case "$1" in --resume) resume=$2; shift 2;; --variant) variant=$2; shift 2;; --identity) identity=$2; shift 2;; --no-eval) noeval=1; shift;; --max-sec) maxSecOverride=$2; shift 2;; --iters) itersOverride=$2; shift 2;; --seed) seed=$2; shift 2;; --id-off) idoff=$2; shift 2;; *) echo "bad arg $1"; exit 1;; esac; done
read batch iters maxSec ablMaxSec mamba ckpt < <(python3 -c "import json; p=json.load(open('state/protocol.json')); print(p['batch'], p['iterations'], p['trainMaxSec'], p['ablMaxSec'], p.get('mamba', 0), int(bool(p.get('ckptGrad', True))))")
{ [ "$variant" != "base" ] || [ "$identity" != "1" ] || [ "$idoff" != "0" ]; } && maxSec=$ablMaxSec
[ -n "$maxSecOverride" ] && maxSec=$maxSecOverride
[ -n "$itersOverride" ] && iters=$itersOverride
cmd="python ext/train_short.py --upstream /kaggle/working/SaMam --vgg vgg_normalised.pth --data-tar data512.tar --extract-dir /kaggle/tmp/data512 --out /kaggle/working --iterations $iters --batch-size $batch --max-seconds $maxSec --seed $seed --num-workers 3 --variant $variant --identity $identity --identity-off-step $idoff --mamba $mamba --auto-resume 1"
[ "$ckpt" = "0" ] && cmd="$cmd --no-ckpt-grad"
kernels="oppenheimersith/st-r2-data-01"
if [ -n "$resume" ]; then
  cmd="$cmd --checkpoint last.ckpt --prev-results /kaggle/input/kernels/oppenheimersith/$resume/results"
  kernels="$kernels oppenheimersith/$resume"
fi
files="samam_ext.py train_short.py ablate/__init__.py"
# A 的评测脚本与评测集：优先本机 common/results/r1（A 目录），否则用 train/ext_a/ 里从 GitHub 取回的副本（12:17Z 沙箱重启后）
evalList=/data/samam/results/r1/eval_list.json; metricsPy=/data/samam/common/metrics.py; vendorPy=/data/samam/common/vendor/inception_artfid.py
[ -f "$evalList" ] || evalList=ext_a/eval_list.json
[ -f "$metricsPy" ] || metricsPy=ext_a/metrics.py
[ -f "$vendorPy" ] || vendorPy=ext_a/vendor/inception_artfid.py
# --no-eval：训练 kernel 只训练+存 ckpt/losses/样例（评测另起 kernel：bash mkeval.sh <slug> <trainSlug>），训练时间盒 + 收尾必须 ≤ kernel timeout 的 80%（st-r2-train-01 教训）
if [ "$noeval" = "0" ] && [ -f "$evalList" ] && [ -f "$metricsPy" ] && [ -f "$vendorPy" ]; then
  files="$files $evalList:eval_list.json $metricsPy:metrics.py $vendorPy:vendor/inception_artfid.py"
  cmd="$cmd --eval-list ext/eval_list.json --metrics-py ext/metrics.py --art-inception art_inception.pth --eval-res 256,512 --eval-nstyles512 4"
fi
python3 mkkernel.py --slug "$slug" --files $files --datasets oppenheimersith/st-assets awsaf49/coco-2017-dataset steubk/wikiart --kernels $kernels --pip einops pytorch-lightning lpips scikit-image --cmd "$cmd"
rg -n -i "nicholas|022400701|区梓灏" "kernels/$slug/" && { echo "anonymity grep failed"; exit 1; }
echo "mktrain ok: $slug seed=$seed variant=$variant identity=$identity idoff=$idoff mamba=$mamba ckpt=$ckpt iters=$iters batch=$batch maxSec=$maxSec resume=$resume noeval=$noeval"
