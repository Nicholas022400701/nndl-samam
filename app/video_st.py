"""视频风格迁移时序一致性基准（R3a）。逐帧风格化 SaMam x8 / AdaIN / StyTR²（官方权重），固定风格图，
时序一致性 = flowutil.py 定义的 warping error；另加两个推理期稳定化变体（不训练、不改权重）：
  +blend：像素级递推融合。Õ_t = O_t + α·M_t·(W_t(Õ_{t-1}) − O_t)，M_t 为非遮挡掩码，α 默认 0.5；对三种方法都做。
  +feat （只对 SaMam）：特征级递推融合。把上一帧解码器前的 token 特征图 r̃_{t-1}（1/8 分辩率，256 通道）用缩到 1/8 的光流 warp 到当前帧，
          r̃_t = r_t + α·M↓_t·(W↓_t(r̃_{t-1}) − r_t)，再过原解码器出图。编码器（Mamba 主体）只算一次，额外开销只有一次 warp 和一次解码。
  注：三种方法的"风格嵌入跨帧固定"在风格图固定时与逐帧重算完全等价（风格分支不依赖内容），只省算力，不算稳定化变体。
输出：metrics JSON（逐段/逐风格/逐流：warping error、内容/风格损失、LPIPS、每帧耗时）、每段一张对比图、一个 mp4、全部帧（JPEG，供 A 的 ArtFID/CFSD 脚本另算）。
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF
here = os.path.dirname(os.path.abspath(__file__))
if here not in sys.path:
    sys.path.insert(0, here)
import stwrap
import flowutil as fu
import vmetrics
def loadFrame(path, size):
    img = Image.open(path).convert('RGB')
    W0, H0 = img.size
    H = size
    W = max(8, int(round(W0 * size / H0 / 8)) * 8)
    return TF.to_tensor(TF.resize(img, [H, W], antialias=True)).unsqueeze(0)
def loadStyle(path, size):
    img = Image.open(path).convert('RGB')
    return TF.to_tensor(TF.center_crop(TF.resize(img, size, antialias=True), size)).unsqueeze(0)
def toPil(x):
    return Image.fromarray((x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
def saveJpg(x, path, q=92):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    toPil(x).save(path, quality=q)
def median(xs):
    return float(np.median(xs)) if len(xs) else float('nan')
def nanmean(xs):
    xs = [x for x in xs if x == x]
    return float(np.mean(xs)) if xs else float('nan')
def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()
def tile(images, labels, cols=4, tw=320):
    """images: [1,3,H,W] 列表 -> 带标签的网格 PIL 图。"""
    H, W = images[0].shape[-2:]
    th = int(round(H * tw / W))
    rows = (len(images) + cols - 1) // cols
    lab = 18
    canvas = Image.new('RGB', (cols * tw, rows * (th + lab)), 'black')
    d = ImageDraw.Draw(canvas)
    for i, (im, lb) in enumerate(zip(images, labels)):
        r, c = divmod(i, cols)
        p = toPil(im).resize((tw, th), Image.BILINEAR)
        canvas.paste(p, (c * tw, r * (th + lab) + lab))
        d.text((c * tw + 4, r * (th + lab) + 3), lb, fill='white')
    return canvas
def writeMp4(pngDir, outPath, fps=10):
    if shutil.which('ffmpeg'):
        r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(pngDir, '%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', outPath], capture_output=True, text=True)
        if r.returncode == 0:
            return 'ffmpeg'
        print('ffmpeg failed:', r.stderr[-300:])
    try:
        import imageio.v2 as imageio
        w = imageio.get_writer(outPath, fps=fps)
        for f in sorted(glob.glob(os.path.join(pngDir, '*.png'))):
            w.append_data(imageio.imread(f))
        w.close()
        return 'imageio'
    except Exception as e:
        print('mp4 failed:', repr(e)[:200])
        return None
def run(a):
    t0 = time.time()
    dev = torch.device(a.device if a.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    paths = json.load(open(a.paths)) if a.paths.endswith('.json') else stwrap.defaultPaths(a.paths)
    os.makedirs(a.out, exist_ok=True)
    seqs = a.seqs.split(',')
    styleFiles = a.styles.split(',')
    styleNames = [os.path.splitext(os.path.basename(s))[0] for s in styleFiles]
    styles = [loadStyle(s, a.styleSize).to(dev) for s in styleFiles]
    methods = a.methods.split(',')
    print('device', dev, 'methods', methods, 'seqs', seqs, 'styles', styleNames, flush=True)
    models = {m: stwrap.build(m, paths, dev) for m in methods}
    raft = fu.buildRaft(paths['raft'], dev)
    met = vmetrics.VggMetrics(paths['vgg'], dev, lpipsNet='alex' if a.lpips else None)
    env = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if dev.type == 'cuda' else None, 'python': sys.version.split()[0], 'samamMamba': getattr(models.get('samam'), 'mamba', None), 'params': {m: models[m].params() for m in methods}}
    res = {'config': vars(a), 'env': env, 'styles': styleNames, 'seqs': seqs, 'alpha': a.alpha, 'input': {}, 'runs': [], 'timing': {}, 'truncated': False, 'upstream': {'SaMam': 'b0911ac655c208e8bcedff8d5a5c4e335c0f6577', 'StyTR-2': 'c11ea32913d16dbf2f9a1f82ac077dbf90f143c6', 'pytorch-AdaIN': '47950d0e6656a95a80a4b105c4c0f58d38ef785c'}}
    timing = {m: [] for m in methods}
    extraTiming = {}
    for m in methods:
        timing[m + '+blend'] = []
    if 'samam' in methods:
        timing['samam+feat'] = []
    jsonPath = os.path.join(a.out, 'video_metrics.json')
    def dump():
        res['elapsedSec'] = round(time.time() - t0, 1)
        res['timing'] = {k: {'medianSec': median(v), 'meanSec': float(np.mean(v)) if v else float('nan'), 'n': len(v)} for k, v in timing.items()}
        summ = {}
        for r in res['runs']:
            s = summ.setdefault(r['stream'], {'warpErr': [], 'contentLoss': [], 'styleLoss': [], 'lpips': []})
            for k in s:
                s[k].append(r[k])
        res['summary'] = {k: {kk: nanmean(vv) for kk, vv in v.items()} for k, v in summ.items()}
        res['summary']['input'] = {'warpErr': nanmean([v['warpErr'] for v in res['input'].values()])}
        with open(jsonPath, 'w') as f:
            json.dump(res, f, indent=1)
    mp4Done = False
    for si, seq in enumerate(seqs):
        files = sorted(glob.glob(os.path.join(a.davis, seq, '*.jpg')))[:a.nFrames]
        if len(files) < 2:
            print('skip seq', seq, 'files', len(files)); continue
        frames = [loadFrame(f, a.size).to(dev) for f in files]
        n = len(frames)
        H, W = frames[0].shape[-2:]
        res['frameSize'] = [H, W]
        if a.saveFrames:
            for t, fr in enumerate(frames):
                saveJpg(fr, os.path.join(a.out, 'frames', 'input', seq, f'{t:05d}.jpg'))
        bwd, masks, inErr, ratio = [None], [None], [], []
        tf0 = time.time()
        for t in range(1, n):
            ff = fu.flow(raft, frames[t - 1], frames[t])
            fb = fu.flow(raft, frames[t], frames[t - 1])
            m = fu.occlusionMask(ff, fb)
            bwd.append(fb); masks.append(m)
            inErr.append(fu.warpError(frames[t], fu.warp(frames[t - 1], fb), m))
            ratio.append(m.mean().item())
        sync(dev)
        res['input'][seq] = {'nFrames': n, 'warpErr': nanmean(inErr), 'warpErrPerFrame': inErr, 'maskRatio': float(np.mean(ratio)), 'flowSec': round(time.time() - tf0, 2)}
        print(f'[{seq}] {n} frames {H}x{W} flow {time.time() - tf0:.1f}s inputWarpErr {nanmean(inErr):.5f} mask {np.mean(ratio):.3f}', flush=True)
        midFrame = n // 2
        for yi, (sty, styName) in enumerate(zip(styles, styleNames)):
            met.setStyle(sty)
            outs = {}
            for m in methods:
                mod = models[m]
                mod.setStyle(sty)
                streams = {m: [], m + '+blend': []}
                if m == 'samam':
                    streams['samam+feat'] = []
                prevB = prevF = None
                for t in range(n):
                    sync(dev); ts = time.perf_counter()
                    if m == 'samam':
                        r, hw = mod.encode(frames[t]); o = mod.decode(r, hw)
                    else:
                        o = mod.stylize(frames[t])
                    sync(dev); timing[m].append(time.perf_counter() - ts)
                    streams[m].append(o)
                    ts = time.perf_counter()
                    if t == 0:
                        ob = o
                    else:
                        ob = o + a.alpha * masks[t] * (fu.warp(prevB, bwd[t]) - o)
                    sync(dev); timing[m + '+blend'].append(time.perf_counter() - ts)
                    streams[m + '+blend'].append(ob.clamp(0, 1)); prevB = ob
                    if m == 'samam':
                        ts = time.perf_counter()
                        if t == 0:
                            rf = r
                        else:
                            rf = r + a.alpha * fu.downMask(masks[t], 8) * (fu.warp(prevF, fu.downFlow(bwd[t], 8)) - r)
                        of = mod.decode(rf, hw)
                        sync(dev); timing['samam+feat'].append(time.perf_counter() - ts)
                        streams['samam+feat'].append(of); prevF = rf
                for name, fr in streams.items():
                    we = [fu.warpError(fr[t], fu.warp(fr[t - 1], bwd[t]), masks[t]) for t in range(1, n)]
                    cl, sl, lp = [], [], []
                    for t in range(n):
                        d = met.all(fr[t], frames[t])
                        cl.append(d['contentLoss']); sl.append(d['styleLoss']); lp.append(d['lpips'])
                    res['runs'].append({'seq': seq, 'style': styName, 'stream': name, 'method': m, 'variant': name.split('+')[1] if '+' in name else 'plain', 'nFrames': n, 'warpErr': nanmean(we), 'warpErrPerFrame': we, 'contentLoss': nanmean(cl), 'styleLoss': nanmean(sl), 'lpips': nanmean(lp)})
                    if a.saveFrames:
                        for t in range(n):
                            saveJpg(fr[t], os.path.join(a.out, 'frames', name, seq, styName, f'{t:05d}.jpg'))
                    print(f'  {styName:>9s} {name:>13s} warpErr {nanmean(we):.5f} content {nanmean(cl):.3f} style {nanmean(sl):.3f} lpips {nanmean(lp):.3f} sec/frame {median(timing[name]):.3f}', flush=True)
                outs.update(streams)
            order = [k for k in ['samam', 'samam+feat', 'samam+blend', 'adain', 'adain+blend', 'stytr2', 'stytr2+blend'] if k in outs]
            if yi == 0:
                img = tile([frames[midFrame]] + [outs[k][midFrame] for k in order], ['input'] + order)
                os.makedirs(os.path.join(a.out, 'figs'), exist_ok=True)
                img.save(os.path.join(a.out, 'figs', f'compare_{seq}_{styName}_f{midFrame:03d}.png'))
            if not mp4Done:
                tmp = os.path.join(a.out, 'tmp_mp4'); os.makedirs(tmp, exist_ok=True)
                for t in range(n):
                    tile([frames[t]] + [outs[k][t] for k in order], ['input'] + order).save(os.path.join(tmp, f'{t:05d}.png'))
                tool = writeMp4(tmp, os.path.join(a.out, 'figs', f'video_{seq}_{styName}.mp4'), fps=a.fps)
                res['mp4'] = {'file': f'figs/video_{seq}_{styName}.mp4', 'tool': tool}
                shutil.rmtree(tmp, ignore_errors=True)
                mp4Done = True
            del outs
            dump()
            if time.time() - t0 > a.maxSec:
                res['truncated'] = True
                print('time budget hit, stopping after', seq, styName, flush=True)
                dump()
                return res
        del frames, bwd, masks
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    dump()
    print('done in %.1f s' % (time.time() - t0), flush=True)
    return res
def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--davis', required=True, help='DAVIS/JPEGImages/480p 目录')
    p.add_argument('--seqs', default='blackswan,camel,cows,dog,kite-surf')
    p.add_argument('--nFrames', type=int, default=30)
    p.add_argument('--size', type=int, default=360, help='帧短边；宽按比例取 8 的倍数')
    p.add_argument('--styles', required=True, help='逗号分隔的风格图路径')
    p.add_argument('--styleSize', type=int, default=512)
    p.add_argument('--methods', default='samam,adain,stytr2')
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--out', required=True)
    p.add_argument('--paths', default='/data/samam', help='权重路径 JSON 或本机根目录')
    p.add_argument('--maxSec', type=float, default=3000)
    p.add_argument('--saveFrames', type=int, default=1)
    p.add_argument('--lpips', type=int, default=1)
    p.add_argument('--fps', type=int, default=10)
    p.add_argument('--device', default='')
    return p.parse_args(argv)
if __name__ == '__main__':
    run(parse())
