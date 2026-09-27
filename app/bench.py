"""效率基准（R3b）：SaMam x8 / AdaIN / StyTR² 在 256/512/1024/2048 方形内容图上的延迟、峰值显存、MACs、参数量。
协议：风格图固定 512×512（风格分支只算一次并缓存，与视频逐帧推理一致）；延迟 = stylize(content) 一次前向，预热 warm 次后取 runs 次中位数，
CUDA 同步计时；峰值显存 = torch.cuda.max_memory_allocated（计时块前 reset）；MACs 两种口径同时给：
  macsTorch = torch.utils.flop_counter.FlopCounterMode 统计的 FLOPs / 2（按算子分派统计 matmul/conv/bmm 类，逐元素运算不计；
             上游纯 torch 选择性扫描里的递推是逐元素运算，基本不计入；mamba-ssm 的 CUDA 核是自定义算子，同样不计入）；
  macsThop  = thop.profile（按 nn.Module 钩子统计 Conv/Linear 等，上游 MODEL/SaMam_model.py __main__ 用的就是它，论文 Table 1 的 MACs 口径最可能是这个）。
另在 512 处给 full 口径（风格分支 + 内容分支一次前向，内容与风格都是 512²，对应上游 __main__ 与论文 "512×512 输出" 的算法），
参数量 = 推理用到的模块参数之和（StyTR² 不含只在训练损失里用的 VGG；SaMam 不含 VGG）。OOM 记录为 oom=true 并继续下一档。
论文 Table 1（512×512、RTX 3090）：SaMam 77.1 GMACs / 0.034 s / 18.50 M；StyTr² 1283.5 GMACs / 0.385 s / 35.39 M；AdaIN 论文未测，本表全部自测。
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
here = os.path.dirname(os.path.abspath(__file__))
if here not in sys.path:
    sys.path.insert(0, here)
import stwrap
T_START = 0.0
PAPER = {'protocol': 'Table 1: 512x512 output, single RTX 3090; MACs by thop-style module hooks (upstream MODEL/SaMam_model.py __main__)', 'samam': {'macsG': 77.1, 'sec': 0.034, 'paramsM': 18.50}, 'stytr2': {'macsG': 1283.5, 'sec': 0.385, 'paramsM': 35.39}, 'adain': None}
class Fwd(nn.Module):
    """给 thop 用的壳：把封装对象里推理用到的子模块挂成属性，forward = stylize（风格已缓存）或 full（含风格分支）。"""
    def __init__(self, m, full=False, style=None):
        super().__init__()
        self.m, self.full, self.style = m, full, style
        for k in ('net', 'vgg', 'dec', 'emb', 'trans'):
            if hasattr(m, k):
                setattr(self, 'sub_' + k, getattr(m, k))
    def forward(self, x):
        if self.full:
            self.m.setStyle(self.style)
        return self.m.stylize(x)
def countMacs(m, x, full=False, style=None):
    out = {}
    from torch.utils.flop_counter import FlopCounterMode
    fc = FlopCounterMode(display=False)
    with fc:
        Fwd(m, full, style)(x)
    out['macsTorchG'] = fc.get_total_flops() / 2 / 1e9
    try:
        import thop
        macs, _ = thop.profile(Fwd(m, full, style), inputs=(x,), verbose=False)
        out['macsThopG'] = float(macs) / 1e9
    except Exception as e:
        out['macsThopG'] = None
        out['thopError'] = repr(e)[:200]
    return out
def loadContent(path, R, dev):
    from PIL import Image
    from torchvision.transforms import functional as TF
    img = Image.open(path).convert('RGB')
    return TF.to_tensor(TF.center_crop(TF.resize(img, R, antialias=True), R)).unsqueeze(0).to(dev)
def timeIt(fn, dev, warm, runs, maxSec):
    # 自适应：第一次预热就计时，慢路径（单次 > maxSec/8）只预热 1 次、正式跑 3 次；极慢（> maxSec/2）只跑 1 次并标注
    s = time.perf_counter(); fn()
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    first = time.perf_counter() - s
    if first > maxSec / 2:
        warm, runs = 1, 1
    elif first > maxSec / 8:
        warm, runs = 1, 3
    for _ in range(warm - 1):
        fn()
    if dev.type == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ts = []
    t0 = time.perf_counter()
    for i in range(runs):
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        s = time.perf_counter(); fn()
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - s)
        if time.perf_counter() - t0 > maxSec and len(ts) >= 3:
            break
    mem = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == 'cuda' else None
    return {'sec': float(np.median(ts)), 'secAll': ts, 'runs': len(ts), 'peakMemMB': mem, 'firstCallSec': first}
def run(a):
    global T_START
    T_START = time.time()
    dev = torch.device(a.device if a.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    paths = json.load(open(a.paths)) if a.paths.endswith('.json') else stwrap.defaultPaths(a.paths)
    if paths['upstream'] not in sys.path:
        sys.path.insert(0, paths['upstream'])
    os.makedirs(a.out, exist_ok=True)
    resList = [int(r) for r in a.res.split(',')]
    style = loadContent(a.style, a.styleSize, dev)
    res = {'config': vars(a), 'env': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if dev.type == 'cuda' else None, 'python': sys.version.split()[0]}, 'paper': PAPER, 'methods': {}, 'upstream': {'SaMam': 'b0911ac655c208e8bcedff8d5a5c4e335c0f6577', 'StyTR-2': 'c11ea32913d16dbf2f9a1f82ac077dbf90f143c6', 'pytorch-AdaIN': '47950d0e6656a95a80a4b105c4c0f58d38ef785c'}}
    jsonPath = os.path.join(a.out, 'bench.json')
    for spec in a.methods.split(','):
        name, _, scan = spec.partition(':')
        kw = {}
        if name == 'samam':
            if scan == 'chunk':
                import fastscan
                fastscan.patch(a.chunk)
                kw['mamba'] = 0
            elif scan == 'loop':
                import importlib, ARCHI.selective_scan_torch as st
                importlib.reload(st)
                kw['mamba'] = 0
            elif scan == 'mamba':
                kw['mamba'] = 1
        key = spec
        try:
            m = stwrap.build(name, paths, dev, **kw)
        except Exception as e:
            res['methods'][key] = {'buildError': repr(e)[:300], 'res': {}}
            print(f'== {key} build FAILED: {repr(e)[:200]}', flush=True)
            with open(jsonPath, 'w') as f:
                json.dump(res, f, indent=1)
            continue
        entry = {'params': m.params(), 'paramsM': m.params() / 1e6, 'res': {}, 'scan': (scan or ('mamba' if getattr(m, 'mamba', 0) else 'loop')) if name == 'samam' else None}
        res['methods'][key] = entry
        print(f'== {key} params {entry["paramsM"]:.2f} M scan {entry["scan"]}', flush=True)
        for R in resList:
            r = {'oom': False}
            entry['res'][str(R)] = r
            if time.time() - T_START > a.maxTotalSec:
                r['skipped'] = f'time budget {a.maxTotalSec}s exhausted'
                print(f'  {R:5d} skipped (time budget)', flush=True)
                continue
            try:
                x = loadContent(a.content, R, dev)
                m.setStyle(style)
                r.update(timeIt(lambda: m.stylize(x), dev, a.warm, a.runs, a.maxSecPerRes))
                if a.macs:
                    r.update(countMacs(m, x))
                if R == a.styleSize:
                    r['full'] = {'note': 'style branch + content branch, content and style both %dx%d (paper / upstream __main__ protocol)' % (R, R)}
                    def full():
                        m.setStyle(style); m.stylize(x)
                    r['full'].update(timeIt(full, dev, min(a.warm, 2), min(a.runs, 5), a.maxSecPerRes))
                    if a.macs:
                        r['full'].update(countMacs(m, x, full=True, style=style))
                print(f'  {R:5d} sec {r["sec"]:.4f} (n={r["runs"]}) mem {r["peakMemMB"]} MB macsTorch {r.get("macsTorchG")} G thop {r.get("macsThopG")} G', flush=True)
            except torch.cuda.OutOfMemoryError as e:
                r['oom'] = True; r['error'] = str(e)[:300]
                print(f'  {R:5d} OOM', flush=True)
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    r['oom'] = True
                r['error'] = str(e)[:300]
                print(f'  {R:5d} error {str(e)[:120]}', flush=True)
            finally:
                x = None
                if dev.type == 'cuda':
                    torch.cuda.empty_cache()
            with open(jsonPath, 'w') as f:
                json.dump(res, f, indent=1)
        del m
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    sm = res['methods']
    def get(k, R, f):
        return sm.get(k, {}).get('res', {}).get(str(R), {}).get(f)
    keys = list(sm.keys())
    sKey = next((k for k in ['samam:mamba', 'samam', 'samam:chunk', 'samam:loop'] if k in keys and get(k, 512, 'sec')), None)
    tKey = next((k for k in keys if k.startswith('stytr2')), None)
    if sKey and tKey and get(sKey, 512, 'sec') and get(tKey, 512, 'sec'):
        res['ratio'] = {'secSamamOverStytr2At512': get(sKey, 512, 'sec') / get(tKey, 512, 'sec'), 'paperSecRatio': 0.034 / 0.385, 'macsThopSamamOverStytr2At512': (get(sKey, 512, 'macsThopG') / get(tKey, 512, 'macsThopG')) if get(sKey, 512, 'macsThopG') and get(tKey, 512, 'macsThopG') else None, 'paperMacsRatio': 77.1 / 1283.5}
    with open(jsonPath, 'w') as f:
        json.dump(res, f, indent=1)
    print('saved', jsonPath, flush=True)
    return res
def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--methods', default='samam,adain,stytr2', help='逗号分隔；samam 可带扫描实现后缀 samam:chunk / samam:loop / samam:mamba')
    p.add_argument('--res', default='256,512,1024,2048')
    p.add_argument('--content', required=True)
    p.add_argument('--style', required=True)
    p.add_argument('--styleSize', type=int, default=512)
    p.add_argument('--warm', type=int, default=3)
    p.add_argument('--runs', type=int, default=10)
    p.add_argument('--maxSecPerRes', type=float, default=150)
    p.add_argument('--maxTotalSec', type=float, default=1800, help='整个 bench 的软预算，超了以后剩余分辨率标 skipped')
    p.add_argument('--macs', type=int, default=1)
    p.add_argument('--chunk', type=int, default=64)
    p.add_argument('--paths', default='/data/samam')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='')
    return p.parse_args(argv)
if __name__ == '__main__':
    run(parse())
