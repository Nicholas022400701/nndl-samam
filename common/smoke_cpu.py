"""CPU 冒烟：随机权重实例化 SaMam(x8/x4, 纯 torch)，前向一张 64×64 图，打印形状/参数量/耗时。"""
import json
import time
import torch
from samam_io import buildModel, envInfo, stylize
torch.manual_seed(0)
out = {'env': envInfo(), 'runs': []}
for patch in (8, 4):
    net = buildModel(patch=patch, mamba=0).eval()
    nParam = sum(p.numel() for p in net.parameters())
    c = torch.rand(1, 3, 64, 64)
    s = torch.rand(1, 3, 64, 64)
    t0 = time.perf_counter()
    y = stylize(net, c, s)
    out['runs'].append({'patch': patch, 'params': nParam, 'inShape': list(c.shape), 'outShape': list(y.shape), 'sec': round(time.perf_counter() - t0, 3)})
print(json.dumps(out, indent=1))
