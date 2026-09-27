"""有效感受野（ERF）：编码器输出中心位置特征（对通道求和）对输入图的梯度幅值图，对 N 张图取平均。
对象：SaMam x8 内容编码器（PatchEmbedNN+2×VSSM+LoE，官方权重）、SaMam x4 编码器、VGG-19 relu4_1（AdaIN 版 vgg_normalised.pth，与 torchvision 预训练版可选）；
--full 1 时另加整模型口径（论文 S.5 §3.1 / Fig.6 的做法：输出图中心像素对内容输入的梯度，风格图取配对的第 i 张），名字 samam_x8_full / samam_x4_full。
输出：out/erf_<res>.json（面积比等数字）、out/erf_<res>_<name>.npy（归一化梯度图）、figs/erf_<res>.png。
python erf.py --res 256 --n 20 --contentDir ../common/assets/eval_content --ckptDir ../common/assets [--tvVgg 1] [--device cpu] [--list eval_list.json --styleDir S --full 1]"""
import argparse
import glob
import json
import os
import sys
import time
import numpy as np
import torch
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(here), 'common'))
from samam_io import buildModel, loadCkpt
from metrics import VggFeat, loadSq, findFile
def resolve(d, rel):
    p = os.path.join(d, rel)
    return p if os.path.exists(p) else findFile(d, os.path.splitext(os.path.basename(rel))[0])
def gradMap(fn, x, s=None):
    x = x.clone().requires_grad_(True)
    f = fn(x) if s is None else fn(x, s)
    h, w = f.shape[-2:]
    f[:, :, h // 2, w // 2].sum().backward()
    return x.grad.detach().abs().sum(1)[0]
def areaRatio(g, ts=(0.2, 0.3, 0.5, 0.99)):
    """RepLKNet 口径：以中心为中心的最小正方形，其内梯度质量占比 ≥ t 时的边长占整图边长的比例（面积比 = 边长比²）。"""
    H, W = g.shape
    tot = g.sum()
    cy, cx = H // 2, W // 2
    out = {}
    for t in ts:
        for r in range(0, max(H, W)):
            m = g[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].sum()
            if m / tot >= t:
                out[str(t)] = {'side': 2 * r + 1, 'sideRatio': (2 * r + 1) / H, 'areaRatio': ((2 * r + 1) * (2 * r + 1)) / (H * W)}
                break
    return out
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', type=int, default=256)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--contentDir', default=os.path.join(os.path.dirname(here), 'common', 'assets', 'eval_content'))
    ap.add_argument('--ckptDir', default=os.path.join(os.path.dirname(here), 'common', 'assets'))
    ap.add_argument('--tvVgg', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--mamba', type=int, default=0)
    ap.add_argument('--outDir', default=here)
    ap.add_argument('--list', default=None, help='eval_list.json：content/style 文件按列表相对路径取，不扫目录')
    ap.add_argument('--styleDir', default=None)
    ap.add_argument('--full', type=int, default=0)
    ap.add_argument('--only', default='', help='逗号分隔，只跑这些名字')
    a = ap.parse_args()
    styFiles = []
    if a.list:
        ev = json.load(open(a.list))
        files = [resolve(a.contentDir, f) for f in ev['content']['files'][:a.n]]
        if a.styleDir:
            styFiles = [resolve(a.styleDir, f) for f in ev['style']['files'][:a.n]]
    else:
        files = sorted(glob.glob(os.path.join(a.contentDir, '*.jpg')))[:a.n]
    encs = {}
    for patch in (8, 4):
        net = buildModel(patch=patch, mamba=a.mamba).to(a.device).eval()
        loadCkpt(net, os.path.join(a.ckptDir, f'SaMam_patchsize_x{patch}.ckpt'), a.device)
        for p in net.parameters():
            p.requires_grad_(False)
        encs[f'samam_x{patch}_enc'] = net.content_encoder
        if a.full and styFiles:
            encs[f'samam_x{patch}_full'] = net
    vgg = VggFeat(os.path.join(a.ckptDir, 'vgg_normalised.pth')).to(a.device)
    encs['vgg19_relu4_1_adain'] = vgg.relu4_1
    if a.tvVgg:
        from torchvision.models import vgg19, VGG19_Weights
        tv = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:21].to(a.device).eval()
        for p in tv.parameters():
            p.requires_grad_(False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=a.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=a.device).view(1, 3, 1, 1)
        encs['vgg19_relu4_1_torchvision'] = lambda x: tv((x - mean) / std)
    res = {'res': a.res, 'n': len(files), 'device': a.device, 'mambaPath': a.mamba, 'files': [os.path.basename(f) for f in files], 'styleFiles': [os.path.basename(f) for f in styFiles], 'models': {}}
    tag = f'{a.res}' + ('_full' if a.full else '')
    os.makedirs(os.path.join(a.outDir, 'out'), exist_ok=True)
    os.makedirs(os.path.join(a.outDir, 'figs'), exist_ok=True)
    maps = {}
    only = [t for t in a.only.split(',') if t]
    for name, fn in encs.items():
        if only and name not in only:
            continue
        t0 = time.time()
        acc = torch.zeros(a.res, a.res, device=a.device)
        for i, f in enumerate(files):
            x = loadSq(f, a.res).to(a.device)
            if name.endswith('_full'):
                acc += gradMap(fn, x, loadSq(styFiles[i % len(styFiles)], a.res).to(a.device))
            else:
                acc += gradMap(fn, x)
        g = (acc / len(files)).cpu()
        gn = g / g.max()
        np.save(os.path.join(a.outDir, 'out', f'erf_{tag}_{name}.npy'), gn.numpy().astype(np.float32))
        maps[name] = gn
        res['models'][name] = {'areaRatio': areaRatio(g), 'sec': round(time.time() - t0, 1), 'centerFrac': float(g[a.res // 2 - 4:a.res // 2 + 4, a.res // 2 - 4:a.res // 2 + 4].sum() / g.sum())}
        print(name, json.dumps(res['models'][name]), flush=True)
    json.dump(res, open(os.path.join(a.outDir, 'out', f'erf_{tag}.json'), 'w'), indent=1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(maps)
    fig, axs = plt.subplots(1, len(names), figsize=(4 * len(names), 4.3))
    for ax, name in zip(np.atleast_1d(axs), names):
        ax.imshow(np.log1p(maps[name].numpy() * 100), cmap='inferno')
        ar = res['models'][name]['areaRatio']
        ax.set_title(f"{name}\nr(50%)={ar['0.5']['areaRatio']:.3f}  r(99%)={ar['0.99']['areaRatio']:.3f}", fontsize=9)
        ax.axis('off')
    fig.suptitle(f'ERF of encoder center output w.r.t. input, mean |grad| over {len(files)} COCO val images at {a.res}x{a.res} (log scale)', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.outDir, 'figs', f'erf_{tag}.png'), dpi=130)
    print('saved', os.path.join(a.outDir, 'figs', f'erf_{tag}.png'))
if __name__ == '__main__':
    main()
