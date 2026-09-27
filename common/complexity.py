"""参数量与 MACs（对照论文 Table 1：SaMam 18.50 M 参数、77.1 GMACs @512×512；paper_facts.md §7、§9-4）。
两种计法：thop.profile（上游 MODEL/SaMam_model.py __main__ 的算法，只统计 Conv/Linear 等标准层，忽略 einsum/selective scan）；
torch.utils.flop_counter.FlopCounterMode（统计 aten 级 matmul/conv/bmm，含纯 torch 路径 selective scan 的 einsum；FLOPs/2 记为 MACs）。
python complexity.py --patch 8 --res 512 --styleRes 512 [--mamba 0] [--skipCounter] → 打印 JSON 并追加到 results/r1/complexity.jsonl"""
import argparse
import json
import os
import sys
import torch
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from samam_io import buildModel, envInfo
def params(net):
    tot = sum(p.numel() for p in net.parameters())
    per = {n: sum(p.numel() for p in m.parameters()) for n, m in net.named_children()}
    return tot, per
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--patch', type=int, default=8)
    ap.add_argument('--res', type=int, default=512)
    ap.add_argument('--styleRes', type=int, default=512)
    ap.add_argument('--mamba', type=int, default=0)
    ap.add_argument('--skipCounter', action='store_true')
    ap.add_argument('--skipThop', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(here), 'results', 'r1', 'complexity.jsonl'))
    a = ap.parse_args()
    net = buildModel(patch=a.patch, mamba=a.mamba).to(a.device).eval()
    tot, per = params(net)
    r = {'patch': a.patch, 'contentRes': a.res, 'styleRes': a.styleRes, 'mambaPath': a.mamba, 'paramsTotal': tot, 'paramsM': round(tot / 1e6, 3), 'paramsPerModule': per, 'env': envInfo()}
    c = torch.randn(1, 3, a.res, a.res, device=a.device)
    s = torch.randn(1, 3, a.styleRes, a.styleRes, device=a.device)
    with torch.no_grad():
        if not a.skipThop:
            from thop import profile
            macs, _ = profile(net, (c, s), verbose=False)
            r['thopMACs'] = macs
            r['thopGMACs'] = round(macs / 1e9, 2)
        if not a.skipCounter:
            from torch.utils.flop_counter import FlopCounterMode
            fc = FlopCounterMode(display=False)
            with fc:
                net(c, s)
            fl = fc.get_total_flops()
            r['counterFLOPs'] = fl
            r['counterGMACs'] = round(fl / 2e9, 2)
            byOp = {str(k).split('.')[-1]: v for k, v in fc.get_flop_counts().get('Global', {}).items()}
            r['counterGMACsByOp'] = {k: round(v / 2e9, 2) for k, v in sorted(byOp.items(), key=lambda x: -x[1])}
    print(json.dumps({k: v for k, v in r.items() if k != 'paramsPerModule'}, indent=1))
    print('per module (M):', {k: round(v / 1e6, 3) for k, v in per.items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'a') as f:
        f.write(json.dumps(r) + '\n')
if __name__ == '__main__':
    main()
