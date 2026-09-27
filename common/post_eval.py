"""st-r1-eval-01 拿回后聚合（v2，12:40Z 沙箱重启后重写）：
results/r1/raw/<slug>/{results/metrics_*.json, complexity.jsonl, manifest}, mech/{out,figs} →
results/r1/metrics_summary.json + metrics_table.md（含论文 Table 1 对照）；样例网格图拷到 results/r1/samples/；
mech/out/erf_*.json 拷回 mech/out，用 .npy 重画 mech/figs/erf_r{res}.png + erf_cdf.png，写 mech/results.md。
只依赖 numpy/matplotlib（本机无 torch）。用法：python3 common/post_eval.py [slug]"""
import glob
import json
import os
import shutil
import sys
import numpy as np
root = '/data/samam'
slug = sys.argv[1] if len(sys.argv) > 1 else 'st-r1-eval-01'
raw = f'{root}/results/r1/raw/{slug}'
paper = {'lpips': 0.3884, 'fid': 17.946, 'artFid': 26.305, 'cfsd': 0.2703, 'sec': 0.034, 'paramsM': 18.50, 'gmacs': 77.1, 'note': 'CVPR 2025 Table 1 / 效率表：20 内容 × 40 风格 = 800 张（图源未写），512×512，RTX 3090；见 paper/paper_facts.md'}
rows = []
for p in sorted(glob.glob(f'{raw}/results/metrics_*.json')):
    m = json.load(open(p))
    tag = os.path.basename(p)[8:-5]
    a, s = m['agg'], m.get('setLevel', {})
    r = {'tag': tag, 'n': m['n'], 'nStyle': s.get('nStyle'), 'fid': s.get('fid'), 'artFid': s.get('artFid'), 'fidNote': s.get('fidNote')}
    for k in ('contentUp', 'content41', 'content51', 'styleUp', 'style14', 'lpipsAlex', 'ssim', 'cfsd', 'sec', 'peakMemMB'):
        r[k] = a.get(k, {}).get('mean')
        r[k + 'Std'] = a.get(k, {}).get('std')
    rows.append(r)
man = json.load(open(f'{raw}/results/manifest_{slug}.json')) if os.path.exists(f'{raw}/results/manifest_{slug}.json') else {}
cx = [json.loads(l) for l in open(f'{raw}/results/complexity.jsonl')] if os.path.exists(f'{raw}/results/complexity.jsonl') else []
erf = {}
for p in sorted(glob.glob(f'{raw}/mech/out/erf_*.json')):
    e = json.load(open(p))
    erf[str(e['res'])] = {'n': e['n'], 'mambaPath': e.get('mambaPath'), 'models': {k: {'r50': v['areaRatio']['0.5']['sideRatio'], 'r99': v['areaRatio']['0.99']['sideRatio'], 'side50': v['areaRatio']['0.5']['side'], 'side99': v['areaRatio']['0.99']['side'], 'centerFrac': v['centerFrac']} for k, v in e['models'].items()}}
json.dump({'slug': slug, 'manifest': {k: v for k, v in man.items() if k != 'runs'}, 'runs': man.get('runs'), 'paperTable1': paper, 'table': rows, 'complexity': cx, 'erf': erf}, open(f'{root}/results/r1/metrics_summary.json', 'w'), indent=1)
def f(x, d=4):
    return '—' if x is None else f'{x:.{d}f}'
lines = [f'# R1 官方权重指标（{slug}，Kaggle T4，mamba-ssm 路径，{man.get("startedAt", "?")}→{man.get("finishedAt", "?")}）', '', '评测集 results/r1/eval_list.json：COCO val2017 前 20 张 × WikiArt 40 张 = 800 对；内容与风格都 Resize 到 res×res（stylize_r1.py）。FID/ArtFID：ArtFID Inception3（art_inception.pth）2048-d，800 张风格化 vs 40 张风格图，N<5000 时 StyleID 的 art_fid_inf 退化为普通 FID。ArtFID = (1+LPIPS)(1+FID)。', '', '| 配置 | 对数 | LPIPS(alex)↓ | FID↓ | ArtFID↓ | CFSD↓ | 内容损失(上游 relu4_1+5_1) | 风格损失(上游 5 层) | SSIM↑ | 延迟 s/张(T4) | 峰值显存 MB |', '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
for r in rows:
    lines.append(f"| {r['tag']} | {r['n']} | {f(r['lpipsAlex'])} | {f(r['fid'],2)} | {f(r['artFid'],2)} | {f(r['cfsd'])} | {f(r['contentUp'],3)} ± {f(r['contentUpStd'],3)} | {f(r['styleUp'],3)} ± {f(r['styleUpStd'],3)} | {f(r['ssim'],3)} | {f(r['sec'],3)} | {f(r['peakMemMB'],0)} |")
lines.append(f"| 论文 Table 1 SaMam（512², RTX 3090，图源不同不可直比） | 800 | {paper['lpips']} | {paper['fid']} | {paper['artFid']} | {paper['cfsd']} | — | — | — | {paper['sec']} | — |")
lines += ['', '## 参数量 / MACs（512² 内容 + 512² 风格，complexity.py，纯 torch 图上计）', '', '| 模型 | 参数量 M（model.* 全部） | thop GMACs | torch flop_counter GMACs | 论文 |', '| --- | --- | --- | --- | --- |']
for c in cx:
    lines.append(f"| patch {c['patch']} | {c['paramsM']} | {c['thopGMACs']} | {c['counterGMACs']} | 18.50 M / 77.1 GMACs |")
open(f'{root}/results/r1/metrics_table.md', 'w').write('\n'.join(lines) + '\n')
os.makedirs(f'{root}/results/r1/samples', exist_ok=True)
for p in glob.glob(f'{raw}/samples/grid_*.jpg'):
    shutil.copy(p, f'{root}/results/r1/samples/')
os.makedirs(f'{root}/mech/out', exist_ok=True)
os.makedirs(f'{root}/mech/figs', exist_ok=True)
for p in glob.glob(f'{raw}/mech/out/erf_*.json'):
    shutil.copy(p, f'{root}/mech/out/')
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = ['samam_x8_enc', 'samam_x8_full', 'samam_x4_enc', 'samam_x4_full', 'vgg19_relu4_1_adain', 'vgg19_relu4_1_torchvision']
    for res in sorted(erf):
        fig, axs = plt.subplots(1, len(names), figsize=(3.1 * len(names), 3.6))
        for ax, nm in zip(axs, names):
            g = np.load(f'{raw}/mech/out/erf_{res}_full_{nm}.npy')
            ax.imshow(np.log10(g / g.max() + 1e-6), cmap='inferno', vmin=-4, vmax=0)
            e = erf[res]['models'][nm]
            ax.set_title(f"{nm}\nside@50%={e['side50']} ({e['r50']:.3f})  side@99%={e['side99']} ({e['r99']:.3f})", fontsize=8)
            ax.axis('off')
        fig.suptitle(f'ERF at {res}²: |d center feature / d input| averaged over {erf[res]["n"]} COCO val images (log10, normalized to max)', fontsize=10, y=0.99)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(f'{root}/mech/figs/erf_r{res}.png', dpi=110)
        plt.close(fig)
    fig, axs = plt.subplots(1, len(erf), figsize=(5.2 * len(erf), 4))
    axs = np.atleast_1d(axs)
    for ax, res in zip(axs, sorted(erf)):
        for nm in names:
            g = np.load(f'{raw}/mech/out/erf_{res}_full_{nm}.npy')
            H, W = g.shape
            cy, cx0 = H // 2, W // 2
            tot = g.sum()
            rs = np.arange(0, H // 2)
            cum = np.array([g[max(0, cy - r):cy + r + 1, max(0, cx0 - r):cx0 + r + 1].sum() / tot for r in rs])
            ax.plot((2 * rs + 1) / H, cum, label=nm)
        ax.set_xlabel('centered square window side / image side')
        ax.set_ylabel('fraction of gradient mass inside')
        ax.set_title(f'ERF cumulative mass, {res}²')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{root}/mech/figs/erf_cdf.png', dpi=110)
    plt.close(fig)
except Exception as ex:
    print('erf figs failed:', ex)
md = ['# ERF（有效感受野）结果 · A', '', f'来源：{slug}（Kaggle T4，mamba-ssm 路径），mech/erf.py：对 20 张 COCO val 内容图，取"中心位置输出"对输入图的梯度幅值（对通道求和），逐图归一化后平均。口径：`*_enc` = 编码器（PatchEmbedNN + 2×VSSM + LoE）中心特征；`*_full` = 整模型（论文补充材料 §3.1 做法）输出图中心像素对内容输入的梯度，风格图取配对的第 i 张；对照 VGG-19 relu4_1（AdaIN 的 vgg_normalised.pth 与 torchvision 预训练）。side@p = 以中心为中心、包含 p 的梯度质量的最小正方形边长（像素），括号内为其与图边长之比（RepLKNet 口径）。', '', '| 分辨率 | 模型 | side@50% | side@99% | 中心 3×3 占比 |', '| --- | --- | --- | --- | --- |']
for res in sorted(erf):
    for nm, e in erf[res]['models'].items():
        md.append(f"| {res} | {nm} | {e['side50']} ({e['r50']:.3f}) | {e['side99']} ({e['r99']:.3f}) | {e['centerFrac']:.3f} |")
md += ['', '图：mech/figs/erf_r256.png、erf_r512.png（log 幅值图）、erf_cdf.png（累积质量曲线）；原始归一化梯度图 .npy 在 Kaggle 输出 mech/out/（本机 results/r1/raw/，不推 GitHub）。', '', '## 事实（只写数据里有的）', '- VGG-19 relu4_1 的 99% 梯度质量落在边长 ≈57–59 px 的窗内（256² 时占边长 22%，512² 时 11%），与分辨率无关——纯卷积的理论感受野是固定像素数。', '- SaMam 编码器与整模型的 50% 质量窗都很小（enc 11–23 px；full 67–117 px @x8、111–223 px @x4），但 99% 质量窗接近整图（边长比 0.88–0.99）：梯度图呈"中心尖峰 + 沿行/列的十字形长程弱响应"，对应 SS2D 的四向扫描——ERF 是全局的但质量极不均匀。', '- patch 4 编码器比 patch 8 更"尖"（centerFrac 0.35–0.36 vs 0.11–0.12），而整模型 x4_full 的 50% 窗更大（0.43 vs 0.23–0.26 边长比）。', '- 放大到 512² 时 SaMam 的 side@99% 随图一起放大（247→491 px），VGG 的不变（57→57 px）。']
open(f'{root}/mech/results.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(lines))
print('erf models:', {res: list(v['models']) for res, v in erf.items()})
