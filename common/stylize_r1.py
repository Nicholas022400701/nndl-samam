"""按 eval_list.json 风格化：每对 (content, style) → outDir/<contentStem>__<styleStem>.png，附 timing.json（每对秒数、峰值显存 MB）。
content/style 预处理：Resize(短边 res) + CenterCrop(res)（正方形，res 为 8 的倍数）。
python stylize_r1.py --ckpt SaMam_patchsize_x8.ckpt --patch 8 --mamba 0|1 --list eval_list.json --contentDir C --styleDir S --res 512 --outDir D [--nStyles k] [--nContents k]"""
import argparse
import json
import os
import sys
import time
import torch
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from samam_io import buildModel, loadCkpt, stylize, envInfo
from metrics import loadSq, findFile
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--patch', type=int, default=8)
    ap.add_argument('--mamba', type=int, default=0)
    ap.add_argument('--list', required=True)
    ap.add_argument('--contentDir', required=True)
    ap.add_argument('--styleDir', required=True)
    ap.add_argument('--res', type=int, default=512)
    ap.add_argument('--outDir', required=True)
    ap.add_argument('--nStyles', type=int, default=0)
    ap.add_argument('--nContents', type=int, default=0)
    ap.add_argument('--warmup', type=int, default=2)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = buildModel(patch=a.patch, mamba=a.mamba).to(dev).eval()
    loadCkpt(net, a.ckpt, dev)
    ev = json.load(open(a.list))
    conts = ev['content']['files'][:a.nContents or None]
    stys = ev['style']['files'][:a.nStyles or None]
    os.makedirs(a.outDir, exist_ok=True)
    from torchvision.utils import save_image
    tm = {}
    x = torch.rand(1, 3, a.res, a.res)
    for _ in range(a.warmup):
        stylize(net, x, x)
    t0 = time.time()
    for ci, cf in enumerate(conts):
        cs = os.path.splitext(os.path.basename(cf))[0]
        c = loadSq(os.path.join(a.contentDir, cf) if os.path.exists(os.path.join(a.contentDir, cf)) else findFile(a.contentDir, cs), a.res)
        for sf in stys:
            ss = os.path.splitext(os.path.basename(sf))[0]
            sp = os.path.join(a.styleDir, sf)
            s = loadSq(sp if os.path.exists(sp) else findFile(a.styleDir, ss), a.res)
            out, info = stylize(net, c, s, timing=True)
            save_image(out.cpu(), os.path.join(a.outDir, f'{cs}__{ss}.png'))
            tm[f'{cs}__{ss}'] = info
        print(f'{ci + 1}/{len(conts)} {cs} {time.time() - t0:.0f}s', flush=True)
    meta = {'ckpt': os.path.basename(a.ckpt), 'patch': a.patch, 'mamba': a.mamba, 'res': a.res, 'nPairs': len(tm), 'wallSec': round(time.time() - t0, 1), 'env': envInfo(), 'prep': 'Resize(short=res)+CenterCrop(res) for both content and style'}
    json.dump({**tm, '_meta': meta}, open(os.path.join(a.outDir, 'timing.json'), 'w'), indent=1)
    print(json.dumps(meta))
if __name__ == '__main__':
    main()
