"""测速：一个完整训练 step（3 组前向 Ics/Icc/Iss + VGG 损失 + 反向 + Adam）的耗时与峰值显存。
configs 名: persample(上游逐样本, 上游 torch scan) / mamba(上游逐样本, mamba-ssm CUDA scan) / batched(本方批量 + torch scan + 梯度检查点) / batched_mamba(本方批量 + CUDA scan，batch 折进通道)；
后缀 _nockpt(关梯度检查点) _noid(无恒等损失) _amp(fp16 autocast) _p4(patch 4) 可叠加，如 batched_mamba_noid。batched_mamba 首次出现时与 batched 纯 torch 前向做一次数值核对（checkMaxAbs）。
用法: python speed_bench.py --upstream <dir> --out speed.json [--vgg path] [--tiny]"""
import argparse, json, os, sys, time
import torch
ap = argparse.ArgumentParser()
ap.add_argument('--upstream', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--vgg', default=None)
ap.add_argument('--size', type=int, default=256)
ap.add_argument('--warm', type=int, default=2)
ap.add_argument('--iters', type=int, default=3)
ap.add_argument('--maxSec', type=float, default=660)
ap.add_argument('--configs', default='batched_mamba:4,batched_mamba:8,batched_mamba_nockpt:8,mamba:4,batched:4,batched:8,batched_mamba_noid:4,batched_mamba_p4:4,mamba:8,batched_noid:4,batched_p4:4,persample:4,batched_amp:4,batched_nockpt:4')
ap.add_argument('--tiny', action='store_true')
ap.add_argument('--try-mamba', action='store_true')
a = ap.parse_args()
sys.path.insert(0, a.upstream)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import samam_ext
T0 = time.time()
if a.vgg:
    a.vgg = samam_ext.findInput(a.vgg)
    print('vgg', a.vgg, flush=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
mk = dict(nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2., compress_ratio=8, squeeze_factor=8)
if a.tiny:
    mk.update(embed_dim=32, representation_dim=16, d_state=4)
mambaInfo = {}
if a.try_mamba and dev == 'cuda':
    mambaOk, mambaInfo = samam_ext.tryMamba()
    print('mamba', mambaOk, mambaInfo, flush=True)
else:
    try:
        import mamba_ssm
        mambaOk = True
    except Exception as e:
        mambaOk = False
        mambaInfo = {'mamba': repr(e)[:200]}
def flags(mode):
    f = set(mode.split('_')[1:])
    return {'batched': mode.startswith('batched'), 'cuda': 'mamba' in f, 'ckpt': 'nockpt' not in f, 'noid': 'noid' in f, 'amp': 'amp' in f, 'p4': 'p4' in f}
def build(mode, patch):
    from MODEL.SaMam_model import SaMam
    torch.manual_seed(0)
    fl = flags(mode)
    kw = dict(mk, patch_size=patch, mamba_from_trion=1 if mode == 'mamba' else 0)
    if fl['batched']:
        samam_ext.install(checkpoint=fl['ckpt'])
        samam_ext.setMambaScan(fl['cuda'])
    net = SaMam(**kw).to(dev)
    if mode.startswith('batched'):
        for m in net.modules():
            if hasattr(m, 'selective_scan'):
                m.selective_scan = samam_ext.selectiveScan
    return net
def runStep(net, lf, opt, c, s, mode):
    opt.zero_grad(set_to_none=True)
    fl = flags(mode)
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(fl['amp'] and dev == 'cuda')):
        if mode in ('persample', 'mamba'):
            Ics = torch.cat([net(c[i:i + 1], s[i:i + 1]) for i in range(len(c))])
            Icc = torch.cat([net(c[i:i + 1], c[i:i + 1]) for i in range(len(c))])
            Iss = torch.cat([net(s[i:i + 1], s[i:i + 1]) for i in range(len(c))])
        elif fl['noid']:
            Ics, Icc, Iss = net(c, s), None, None
        else:
            Ics, Icc, Iss = net(c, s), net(c, c), net(s, s)
        lc, ls, l1, l2 = samam_ext.lossTerms(lf, Ics.float(), c, s, None if Icc is None else Icc.float(), None if Iss is None else Iss.float())
        loss = 7 * lc + 7 * ls + 70 * l1 + l2
    loss.backward()
    opt.step()
    return loss.item()
res = {'env': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu', 'mambaSsm': mambaOk, 'size': a.size, 'model': mk, 'vgg': 'real' if a.vgg else 'random(timing only)'}, 'runs': []}
res['env']['mambaInfo'] = mambaInfo
lf = samam_ext.makeLoss(a.vgg).to(dev)
checked = False
for spec in a.configs.split(','):
    mode, bs = spec.split(':')
    bs = int(bs)
    if time.time() - T0 > a.maxSec:
        res['runs'].append({'mode': mode, 'batch': bs, 'skipped': 'time budget'})
        continue
    if (mode == 'mamba' or flags(mode)['cuda']) and not mambaOk:
        res['runs'].append({'mode': mode, 'batch': bs, 'skipped': 'mamba_ssm not importable'})
        continue
    r = {'mode': mode, 'batch': bs, 'patch': 4 if flags(mode)['p4'] else mk['patch_size']}
    try:
        net = build(mode, r['patch'])
        if flags(mode)['cuda'] and not checked and dev == 'cuda':
            torch.manual_seed(2)
            c0, s0 = torch.rand(2, 3, a.size, a.size, device=dev), torch.rand(2, 3, a.size, a.size, device=dev)
            net.eval()
            with torch.no_grad():
                y1 = net(c0, s0).float()
                samam_ext.setMambaScan(False)
                y0 = net(c0, s0).float()
                samam_ext.setMambaScan(True)
            net.train()
            r['checkMaxAbs'] = round((y1 - y0).abs().max().item(), 6)
            r['checkMeanAbs'] = round(y0.abs().mean().item(), 4)
            res['env']['batchedMambaCheck'] = {'maxAbs': r['checkMaxAbs'], 'outMeanAbs': r['checkMeanAbs'], 'note': 'batched forward: CUDA scan vs pure torch scan, same weights/inputs, eval mode'}
            print('check batched_mamba vs batched', r['checkMaxAbs'], r['checkMeanAbs'], flush=True)
            checked = True
        r['paramsM'] = round(sum(p.numel() for p in net.parameters()) / 1e6, 3)
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
        torch.manual_seed(1)
        c = torch.rand(bs, 3, a.size, a.size, device=dev)
        s = torch.rand(bs, 3, a.size, a.size, device=dev)
        if dev == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        for _ in range(a.warm):
            runStep(net, lf, opt, c, s, mode)
        if dev == 'cuda':
            torch.cuda.synchronize()
        t = time.time()
        losses = [runStep(net, lf, opt, c, s, mode) for _ in range(a.iters)]
        if dev == 'cuda':
            torch.cuda.synchronize()
        dt = (time.time() - t) / a.iters
        r.update({'secPerStep': round(dt, 3), 'itPerSec': round(1 / dt, 4), 'pairsPerSec': round(bs / dt, 3), 'peakMemGB': round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev == 'cuda' else None, 'lossLast': round(losses[-1], 4), 'stepsPer8h': int(8 * 3600 / dt)})
        print(json.dumps(r), flush=True)
    except Exception as e:
        r['error'] = repr(e)[:300]
        print('ERR', spec, r['error'], flush=True)
    res['runs'].append(r)
    del net, opt
    if dev == 'cuda':
        torch.cuda.empty_cache()
res['totalSec'] = round(time.time() - T0, 1)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, 'w') as f:
    json.dump(res, f, indent=1)
print('done', res['totalSec'], 's')
