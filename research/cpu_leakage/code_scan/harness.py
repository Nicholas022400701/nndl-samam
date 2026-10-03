"""CPU harness for the scan-boundary follow-up (2026-10-03). Same preprocessing, same bounded sequential scan and the same
upstream revision as the 2026-09-30 study (research/cpu_leakage @f37b0ec); inputs re-fetched from public sources:
official x8 checkpoint (upstream readme Google Drive link), DAVIS-2017-trainval-480p (sha256 matches the study manifest),
style paintings from uploads.wikiart.org (NOT the study's data512 copies; several are below 512 px and are upsampled)."""
import json, os, re, sys, time, pathlib
root = pathlib.Path('/data/cpu2'); up = root / 'downloads' / 'upstream'; common = root / 'common'
sys.path[:0] = [str(up), str(root / 'code')]
import torch, numpy as np
from PIL import Image
from torchvision.transforms import functional as tf
torch.set_num_threads(os.cpu_count() or 1); torch.set_num_interop_threads(1)
exec(open(root / 'code' / 'bounded_scan_src.txt').read())  # cpuScan + checkScan, verbatim from the study's cpu_entry.py
from ARCHI import selective_scan_torch as scan
scan.selective_scan_fn = cpuScan
from style_models import SamamModel, AdainModel
def loadSamam():
    return SamamModel(up, str(root / 'downloads' / 'SaMam_patchsize_x8.ckpt'), torch.device('cpu'), use_cuda_scan=False)
def loadAdain():
    return AdainModel(root / 'downloads' / 'pytorch-AdaIN', str(root / 'downloads' / 'vgg_normalised.pth'), str(root / 'downloads' / 'adain_decoder_remapped.pth'), torch.device('cpu'))
def content(seq, frame):
    img = Image.open(common / 'frames' / seq / f'{frame:05d}.jpg').convert('RGB')
    width = max(8, int(round(img.width * 480 / img.height / 8)) * 8)
    return tf.to_tensor(tf.resize(img, [480, width], antialias=True))[None]
def style(styleId):
    sImg = Image.open(common / 'styles' / (styleId + '.jpg')).convert('RGB')
    return tf.to_tensor(tf.center_crop(tf.resize(sImg, 512, antialias=True), 512))[None]
def save(t, p):
    Image.fromarray((t[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype('uint8')).save(p)
PAD = 64
def runCase(model, seq, frame, styleId, keys, outDir, tag):
    """keys: id | ch | cv | sh | sv | shv | padL | padR | padT | padB (reflect, one side, 64 px). Writes <key>_raw.png and
    <key>_aligned.png/.npy (aligned = flipped back / cropped back to the content frame)."""
    outDir = pathlib.Path(outDir); outDir.mkdir(parents=True, exist_ok=True)
    c, s = content(seq, frame), style(styleId)
    rows = []; styleCache = {}
    for key in keys:
        if (outDir / (key + '_aligned.npy')).exists(): continue
        sKey = key if key in ('sh', 'sv', 'shv') else 'id'
        if sKey not in styleCache:
            dims = [a for a, f in [(-2, 'v'), (-1, 'h')] if f in sKey[1:]] if sKey != 'id' else []
            t1 = time.perf_counter(); model.set_style(torch.flip(s, dims) if dims else s); styleCache[sKey] = time.perf_counter() - t1
        elif sKey != getattr(model, '_lastStyleKey', None):
            dims = [a for a, f in [(-2, 'v'), (-1, 'h')] if f in sKey[1:]] if sKey != 'id' else []
            model.set_style(torch.flip(s, dims) if dims else s)
        model._lastStyleKey = sKey
        pad = re.fullmatch(r'pad([LRTB])', key)
        if pad:
            side = pad[1]; p = {'L': (PAD, 0, 0, 0), 'R': (0, PAD, 0, 0), 'T': (0, 0, PAD, 0), 'B': (0, 0, 0, PAD)}[side]
            x = torch.nn.functional.pad(c, p, mode='reflect')
        else:
            dims = [a for a, f in [(-2, 'v'), (-1, 'h')] if f in key[1:]] if key[0] == 'c' else []
            x = torch.flip(c, dims) if dims else c
        t1 = time.perf_counter(); y = model.stylize(x); sec = time.perf_counter() - t1
        assert torch.isfinite(y).all()
        save(y, outDir / (key + '_raw.png'))
        if pad:
            H, W = c.shape[-2:]; l, r, t, b = p; aligned = y[..., t:t + H, l:l + W]
        else:
            aligned = torch.flip(y, dims) if dims else y
        save(aligned, outDir / (key + '_aligned.png')); np.save(outDir / (key + '_aligned.npy'), aligned[0].numpy(), allow_pickle=False)
        rows.append({'transform': key, 'seconds': sec, 'inferenceShape': list(x.shape), 'styleSeconds': styleCache.get(sKey)})
        log = outDir / 'timing.json'; prev = json.loads(log.read_text()) if log.exists() else []; log.write_text(json.dumps(prev + [rows[-1]], indent=1))
    save(c, outDir / 'input.png'); save(s, outDir / 'style.png')
    (outDir / 'case.json').write_text(json.dumps({'model': tag, 'sequence': seq, 'frame': frame, 'style': styleId, 'shape': list(c.shape), 'keys': keys, 'torch': torch.__version__}, indent=1))
    return rows
if __name__ == '__main__':
    print(json.dumps(checkScan()))
    t0 = time.perf_counter(); m = loadSamam(); print('load', round(time.perf_counter() - t0, 1), m.load_report, m.hyper_parameters.get('patch_size'))
    torch.manual_seed(0); x = torch.rand(1, 3, 480, 856); s = torch.rand(1, 3, 512, 512)
    import resource
    t1 = time.perf_counter(); m.set_style(s); print('style', round(time.perf_counter() - t1, 1))
    t1 = time.perf_counter(); y = m.stylize(x); print('forward', round(time.perf_counter() - t1, 1), tuple(y.shape), 'maxrss MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
