"""高分辩率样例（R3c）：上游 TEST/test_images/content/autumn.jpg（4032×3024）按长边缩到 sizes 各档，三种方法各出图（风格 512²），
显存装不下的档记 oom 并继续；每档记录耗时与峰值显存。输出 out/hires/<method>_<style>_<long>.jpg 与 hires.json。
SaMam 走哪种扫描由调用方决定（kernel 里 loop / chunk / mamba），chunk 扫描显存有界，是 SaMam 能上 2048+ 的前提（见 fastscan.py）。"""
import argparse
import json
import os
import sys
import time
import torch
from PIL import Image
from torchvision.transforms import functional as TF
here = os.path.dirname(os.path.abspath(__file__))
if here not in sys.path:
    sys.path.insert(0, here)
import stwrap
def run(a):
    dev = torch.device(a.device if a.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    paths = json.load(open(a.paths)) if a.paths.endswith('.json') else stwrap.defaultPaths(a.paths)
    od = os.path.join(a.out, 'hires'); os.makedirs(od, exist_ok=True)
    img = Image.open(a.content).convert('RGB')
    W0, H0 = img.size
    res = {'content': a.content, 'contentSize': [W0, H0], 'runs': [], 'env': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0) if dev.type == 'cuda' else None}}
    styles = a.styles.split(',')
    tStart = time.time()
    for m in a.methods.split(','):
        try:
            mod = stwrap.build(m, paths, dev)
        except Exception as e:
            res['runs'].append({'method': m, 'buildError': repr(e)[:200]})
            print(f'{m} build FAILED {repr(e)[:120]}', flush=True)
            continue
        for sp in styles:
            sname = os.path.splitext(os.path.basename(sp))[0]
            sty = TF.to_tensor(TF.center_crop(TF.resize(Image.open(sp).convert('RGB'), a.styleSize, antialias=True), a.styleSize)).unsqueeze(0).to(dev)
            mod.setStyle(sty)
            for L in [int(x) for x in a.sizes.split(',')]:
                sc = L / max(W0, H0)
                W, H = max(8, int(round(W0 * sc / 8)) * 8), max(8, int(round(H0 * sc / 8)) * 8)
                r = {'method': m, 'style': sname, 'long': L, 'size': [W, H], 'oom': False}
                if time.time() - tStart > a.maxTotalSec:
                    r['skipped'] = f'time budget {a.maxTotalSec}s exhausted'
                    res['runs'].append(r)
                    print(f'{m} {sname} {L} skipped (time budget)', flush=True)
                    continue
                try:
                    x = TF.to_tensor(TF.resize(img, [H, W], antialias=True)).unsqueeze(0).to(dev)
                    if dev.type == 'cuda':
                        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter(); y = mod.stylize(x)
                    if dev.type == 'cuda':
                        torch.cuda.synchronize()
                    r['sec'] = time.perf_counter() - t0
                    r['peakMemMB'] = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == 'cuda' else None
                    fn = f'{m}_{sname}_{L}.jpg'
                    TF.to_pil_image(y[0].cpu()).save(os.path.join(od, fn), quality=90)
                    r['file'] = 'hires/' + fn
                    print(f'{m} {sname} {W}x{H} sec {r["sec"]:.2f} mem {r["peakMemMB"]}', flush=True)
                except Exception as e:
                    r['oom'] = 'out of memory' in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError)
                    r['error'] = str(e)[:200]
                    print(f'{m} {sname} {W}x{H} FAILED oom={r["oom"]} {str(e)[:100]}', flush=True)
                finally:
                    x = y = None
                    if dev.type == 'cuda':
                        torch.cuda.empty_cache()
                res['runs'].append(r)
                with open(os.path.join(a.out, 'hires.json'), 'w') as f:
                    json.dump(res, f, indent=1)
                if r['oom']:
                    break
        del mod
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    return res
def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--content', required=True)
    p.add_argument('--styles', required=True)
    p.add_argument('--styleSize', type=int, default=512)
    p.add_argument('--sizes', default='1024,2048,3072,4032')
    p.add_argument('--maxTotalSec', type=float, default=1200, help='软预算，超了以后剩余组合标 skipped')
    p.add_argument('--methods', default='samam,adain,stytr2')
    p.add_argument('--paths', default='/data/samam')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='')
    return p.parse_args(argv)
if __name__ == '__main__':
    run(parse())
