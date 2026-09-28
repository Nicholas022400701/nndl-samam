#!/usr/bin/env python3
"""overfit_test.py — CPU 核查 abl-e-01 的塌缩是否是 bug：同一固定 batch、同 seed，identity 0 vs 1 各跑 N 步，逐步打印 content/style 损失
与风格分支（style_encoder / global_embedder）、内容分支、解码器的梯度范数。真模型（embed 256 / patch 8）、小裁剪（默认 64² → L=64）以便 CPU 可跑。
用法: .venv-b/bin/python overfit_test.py --upstream /data/samam/upstream/SaMam --vgg /data/samam/assets/vgg_normalised.pth --steps 30 --crop 64 --batch 2"""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('--upstream', required=True)
ap.add_argument('--vgg', required=True)
ap.add_argument('--steps', type=int, default=30)
ap.add_argument('--crop', type=int, default=64)
ap.add_argument('--batch', type=int, default=2)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--content-dir', default=None)
ap.add_argument('--style-dir', default=None)
ap.add_argument('--out', default='state/overfit_test.json')
ap.add_argument('--identities', default='0,1', help='要跑的 identity 设置，逗号分隔（100 步 id1 单独重跑用 --identities 1）')
a = ap.parse_args()
sys.path.insert(0, a.upstream)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torchvision import transforms
import samam_ext, ablate
from TRAIN.lightning_module.lightningmodel import LightningModel
from TRAIN.lightning_module.dataset import files_in, load
samam_ext.install(checkpoint=True)
samam_ext.setMambaScan(False)
import LOSS.losses as LL
LL.vgg_ckp = a.vgg
cDir = a.content_dir or os.path.join(a.upstream, 'TRAIN', 'test_images', 'content')
sDir = a.style_dir or os.path.join(a.upstream, 'TRAIN', 'test_images', 'style')
tf = transforms.Compose([transforms.Resize((512, 512)), transforms.RandomCrop(a.crop), transforms.ToTensor()])
torch.manual_seed(0)
c = torch.stack([tf(load(f)) for f in files_in(cDir)[:a.batch]])
s = torch.stack([tf(load(f)) for f in files_in(sDir)[:a.batch]])
print('batch', c.shape, s.shape, flush=True)
groups = ['content_encoder', 'style_encoder', 'global_embedder', 'SAVSSGs', 'decoder']
def run(identity):
    torch.manual_seed(0)
    m = LightningModel(nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2., compress_ratio=8, squeeze_factor=8, mamba_from_trion=0, style_weight=7., content_weight=7., lambda1=70., lambda2=1., lr=a.lr)
    for mod in m.model.modules():
        if hasattr(mod, 'selective_scan'):
            mod.selective_scan = samam_ext.selectiveScan
    m.train()
    opt = torch.optim.Adam(m.model.parameters(), lr=a.lr)  # 上游 configure_optimizers 亦为 Adam(model.parameters(), lr)
    rows = []
    for step in range(a.steps):
        t = time.time()
        Ics = m.model(c, s)
        Icc, Iss = (m.model(c, c), m.model(s, s)) if identity else (None, None)
        lc, ls, l1, l2 = samam_ext.lossTerms(m.loss_func, Ics, c, s, Icc, Iss)
        loss = 7 * lc + 7 * ls + 70 * l1 + 1 * l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = {}
        for g in groups:
            ps = [p.grad for n, p in m.model.named_parameters() if n.startswith(g) and p.grad is not None]
            gn[g] = round(torch.sqrt(sum((p.float() ** 2).sum() for p in ps)).item(), 4) if ps else None
        nNoGrad = sum(1 for n, p in m.model.named_parameters() if p.requires_grad and p.grad is None)
        opt.step()
        outStd = round(Ics.detach().std(dim=(2, 3)).mean().item(), 4)  # 输出图的空间标准差（常数图 → 0）
        rows.append({'step': step, 'content7': round(7 * lc.item(), 3), 'style7': round(7 * ls.item(), 3), 'id1_70': round(70 * l1.item(), 3), 'id2': round(l2.item(), 3), 'gradNorm': gn, 'paramsNoGrad': nNoGrad, 'outSpatialStd': outStd, 'sec': round(time.time() - t, 1)})
        print(f"identity={identity} step {step:2d} content×7 {7 * lc.item():7.3f} style×7 {7 * ls.item():8.3f} id1×70 {70 * l1.item():7.3f} id2 {l2.item():6.3f} | grad {gn} noGrad {nNoGrad} | outStd {outStd} | {time.time() - t:.1f}s", flush=True)
    return rows
res = {'config': vars(a), 'runs': {}}
for ident in [int(x) for x in a.identities.split(',')]:
    res['runs'][str(ident)] = run(ident)
    json.dump(res, open(a.out, 'w'), indent=1)
for k, rows in res['runs'].items():
    print(f"identity={k}: style×7 first {rows[0]['style7']} → last {rows[-1]['style7']}; content×7 {rows[0]['content7']} → {rows[-1]['content7']}; outStd {rows[0]['outSpatialStd']} → {rows[-1]['outSpatialStd']}")
