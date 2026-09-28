"""本机重画 ERF 图（不需要 torch）：旧 SaMam/VGG 归一化梯度图（st-r1-eval-01 输出 .npy）+ StyTR-2（st-r1-erf-stytr2-01 输出 16-bit PNG / .npy）。
产出 mech/figs/erf_r256.{png,svg}、erf_r512.{png,svg}（SVG 供 GitHub：MCP 只能推文本）（2 行×4 列：上=编码器口径，下=整模型口径；最后一列 StyTR-2）、erf_cdf.png（累积质量曲线），并打印 results.md 用的表行。
python3 mech/erf_redraw.py [--old results/r1/raw/st-r1-eval-01/mech/out] [--new results/r1/raw/st-r1-erf-stytr2-01/mech/out]"""
import argparse, glob, json, os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['svg.fonttype'] = 'none'
here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--old', default=os.path.join(os.path.dirname(here), 'results', 'r1', 'raw', 'st-r1-eval-01', 'mech', 'out'))
ap.add_argument('--new', default=os.path.join(os.path.dirname(here), 'results', 'r1', 'raw', 'st-r1-erf-stytr2-01', 'mech', 'out'))
a = ap.parse_args()
GRID = [['vgg19_relu4_1_adain', 'samam_x8_enc', 'samam_x4_enc', 'stytr2_enc'], ['vgg19_relu4_1_torchvision', 'samam_x8_full', 'samam_x4_full', 'stytr2_full']]
LABEL = {'vgg19_relu4_1_adain': 'VGG-19 relu4_1 (AdaIN weights)', 'vgg19_relu4_1_torchvision': 'VGG-19 relu4_1 (torchvision)', 'samam_x8_enc': 'SaMam x8 encoder', 'samam_x4_enc': 'SaMam x4 encoder', 'stytr2_enc': 'StyTR-2 content encoder', 'samam_x8_full': 'SaMam x8 full (output centre)', 'samam_x4_full': 'SaMam x4 full (output centre)', 'stytr2_full': 'StyTR-2 full (output centre)', 'stytr2_emb': 'StyTR-2 patch embedding'}
def loadMap(res, name):
    p = os.path.join(a.old, f'erf_{res}_full_{name}.npy')
    if os.path.exists(p):
        return np.load(p).astype(np.float64)
    for q in (os.path.join(a.new, f'erf_stytr2_{res}_{name}.npy'), os.path.join(a.new, f'erf_stytr2_{res}_{name}_gn16.png')):
        if os.path.exists(q):
            return np.load(q).astype(np.float64) if q.endswith('.npy') else np.asarray(Image.open(q)).astype(np.float64) / 65535.0
    return None
def numbers(res):
    out = {}
    p = os.path.join(a.old, f'erf_{res}_full.json')
    if os.path.exists(p):
        out.update(json.load(open(p))['models'])
    p = os.path.join(a.new, f'erf_stytr2_{res}.json')
    if os.path.exists(p):
        out.update({k: v for k, v in json.load(open(p))['models'].items() if 'areaRatio' in v})
    return out
def shrink(g, k):
    """k×k 均值池化，只用于 SVG 内嵌显示（GitHub MCP 只能推文本，PNG 不能推；SVG 里 imshow 以 base64 PNG 内嵌，需控制体积）。"""
    if k <= 1:
        return g
    H, W = g.shape
    return g[:H - H % k, :W - W % k].reshape(H // k, k, W // k, k).mean(axis=(1, 3))
def massCurve(g):
    H, W = g.shape
    cy, cx = H // 2, W // 2
    tot = g.sum()
    sides, fr = [], []
    for r in range(0, H // 2 + 1):
        sides.append(2 * r + 1)
        fr.append(g[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].sum() / tot)
    return np.array(sides), np.array(fr)
os.makedirs(os.path.join(here, 'figs'), exist_ok=True)
rows = []
for res in (256, 512):
    num = numbers(res)
    fig, axs = plt.subplots(2, 4, figsize=(16, 8.6))
    for i, row in enumerate(GRID):
        for j, name in enumerate(row):
            ax = axs[i][j]
            g = loadMap(res, name)
            ax.axis('off')
            if g is None:
                ax.set_title(f'{LABEL[name]}\n(pending)', fontsize=9)
                continue
            ax.imshow(np.log1p(shrink(g, res // 256) * 100), cmap='inferno', interpolation='nearest')
            ar = num.get(name, {}).get('areaRatio')
            if ar:
                ax.set_title(f"{LABEL[name]}\nside@50%={ar['0.5']['side']} px   side@99%={ar['0.99']['side']} px", fontsize=9)
            else:
                ax.set_title(LABEL[name], fontsize=9)
    fig.suptitle(f'Effective receptive field: mean |d(centre output)/d(input)| over 20 COCO val2017 images at {res}x{res} (log colour scale; row 1 encoder-level taps, row 2 whole model incl. decoder)', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(here, 'figs', f'erf_r{res}.png'), dpi=110)
    fig.savefig(os.path.join(here, 'figs', f'erf_r{res}.svg'))
    plt.close(fig)
    for name, m in num.items():
        if name.startswith('stytr2'):
            ar = m['areaRatio']
            rows.append(f"| {res} | {name} | {ar['0.5']['side']} ({ar['0.5']['sideRatio']:.3f}) | {ar['0.99']['side']} ({ar['0.99']['sideRatio']:.3f}) | {m['centerFrac']:.3f} |")
# CDF figure
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, res in zip(axs, (256, 512)):
    for name in ['vgg19_relu4_1_adain', 'samam_x8_enc', 'samam_x4_enc', 'stytr2_enc', 'samam_x8_full', 'samam_x4_full', 'stytr2_full']:
        g = loadMap(res, name)
        if g is None:
            continue
        s, f = massCurve(g)
        ax.plot(s, f, label=LABEL[name], lw=1.6, ls='-' if name.endswith(('enc', 'adain')) else '--')
    for t in (0.5, 0.99):
        ax.axhline(t, color='grey', lw=0.6, ls=':')
    ax.set_xscale('log')
    ax.set_xlabel('side of centred square (px)')
    ax.set_ylabel('fraction of gradient mass inside')
    ax.set_title(f'{res}x{res}')
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=7, loc='lower right')
fig.suptitle('Cumulative gradient mass vs centred-square side (solid: encoder taps; dashed: whole model)', fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(here, 'figs', 'erf_cdf.png'), dpi=110)
fig.savefig(os.path.join(here, 'figs', 'erf_cdf.svg'))
print('\n'.join(rows) if rows else '(no stytr2 rows yet)')
print('saved figs')
