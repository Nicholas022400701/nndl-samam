#!/usr/bin/env python3
"""collapse_test.py — H1/H2 判别（协调者 04:2xZ 方案）：{identity 0,1} × {本方 batched 路径, 上游逐样本路径}，同 seed、同固定 batch、lr 1e-4，
每 --log-every 步记 content×7 / style×7 / id 项 / 输出图像素 std（塌缩 = std→0）/ 各分支梯度范数。install() 是全局 monkeypatch，所以 upstream 路径必须另起进程。
用法: .venv-b/bin/python collapse_test.py --identity 0 --path batched|upstream --steps 150 --crop 64 --batch 2 [--tiny] --out state/collapse_i0_batched.json"""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('--upstream', default='/data/samam/upstream/SaMam')
ap.add_argument('--vgg', default='/data/samam/assets/vgg_normalised.pth')
ap.add_argument('--identity', type=int, required=True)
ap.add_argument('--path', choices=['batched', 'upstream'], required=True)
ap.add_argument('--steps', type=int, default=150)
ap.add_argument('--crop', type=int, default=64)
ap.add_argument('--batch', type=int, default=2)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--tiny', action='store_true')
ap.add_argument('--threads', type=int, default=1)
ap.add_argument('--log-every', type=int, default=10)
ap.add_argument('--out', required=True)
a = ap.parse_args()
sys.path.insert(0, a.upstream)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(a.threads)
from torchvision import transforms
import samam_ext
from TRAIN.lightning_module.lightningmodel import LightningModel
from TRAIN.lightning_module.dataset import files_in, load
if a.path == 'batched':
    samam_ext.install(checkpoint=True)
    samam_ext.setMambaScan(False)
import LOSS.losses as LL
LL.vgg_ckp = a.vgg
tf = transforms.Compose([transforms.Resize((512, 512)), transforms.RandomCrop(a.crop), transforms.ToTensor()])
torch.manual_seed(0)
c = torch.stack([tf(load(f)) for f in files_in(os.path.join(a.upstream, 'TRAIN', 'test_images', 'content'))[:a.batch]])
s = torch.stack([tf(load(f)) for f in files_in(os.path.join(a.upstream, 'TRAIN', 'test_images', 'style'))[:a.batch]])
mk = dict(nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2., compress_ratio=8, squeeze_factor=8, mamba_from_trion=0, style_weight=7., content_weight=7., lambda1=70., lambda2=1., lr=a.lr)
if a.tiny:
    mk.update(embed_dim=32, representation_dim=16, d_state=4)
torch.manual_seed(0)
m = LightningModel(**mk)
if a.path == 'batched':
    for mod in m.model.modules():
        if hasattr(mod, 'selective_scan'):
            mod.selective_scan = samam_ext.selectiveScan
    one = m.model
else:  # 上游逐样本前向 + 上游纯 torch selective_scan（与上游训练循环相同：每样本 batch=1）
    one = lambda x, y: torch.cat([m.model(x[i:i + 1], y[i:i + 1]) for i in range(len(x))])
m.train()
opt = torch.optim.Adam(m.model.parameters(), lr=a.lr)
groups = ['content_encoder', 'style_encoder', 'global_embedder', 'SAVSSGs', 'decoder']
rows, t0 = [], time.time()
for step in range(a.steps):
    Ics = one(c, s)
    Icc, Iss = (one(c, c), one(s, s)) if a.identity else (None, None)
    lc, ls, l1, l2 = samam_ext.lossTerms(m.loss_func, Ics, c, s, Icc, Iss)
    loss = 7 * lc + 7 * ls + 70 * l1 + 1 * l2
    opt.zero_grad(set_to_none=True)
    loss.backward()
    if step % a.log_every == 0 or step == a.steps - 1:
        gn = {g: round(torch.sqrt(sum((p.grad.float() ** 2).sum() for n, p in m.model.named_parameters() if n.startswith(g) and p.grad is not None)).item(), 3) for g in groups}
        o = Ics.detach()
        row = {'step': step, 'content7': round(7 * lc.item(), 3), 'style7': round(7 * ls.item(), 3), 'id1_70': round(70 * l1.item(), 3), 'id2': round(l2.item(), 3),
               'outPixelStd': round(o.std(dim=(2, 3)).mean().item(), 5), 'outMean': round(o.mean().item(), 4), 'outMin': round(o.min().item(), 3), 'outMax': round(o.max().item(), 3), 'gradNorm': gn, 'sec': round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        json.dump({'config': vars(a), 'rows': rows}, open(a.out, 'w'), indent=1)
    opt.step()
print('done', a.identity, a.path, f'{time.time() - t0:.0f}s')
