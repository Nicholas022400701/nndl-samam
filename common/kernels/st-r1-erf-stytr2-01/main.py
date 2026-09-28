# st-r1-erf-stytr2-01 -- effective receptive field (ERF) of StyTR-2 (official weights) on the same 20 COCO val2017
# images / 20 paired WikiArt styles used for the SaMam / VGG ERF run (mech/erf.py), RepLKNet-style centred-square
# gradient-mass ratio.  Taps: stytr2_emb (patch embedding), stytr2_enc (content transformer encoder output),
# stytr2_full (stylised image; style = paired WikiArt image).  Hard self-limit: BUDGET_SEC of compute.
import glob, json, os, subprocess, sys, time, types
T0 = time.time()
SLUG = 'st-r1-erf-stytr2-01'
BUDGET_SEC = 500
OUT = '/kaggle/working'
TP = f'{OUT}/third_party'
STYTR_URL, STYTR_SHA = 'https://github.com/diyiiyiii/StyTR-2', 'c11ea32913d16dbf2f9a1f82ac077dbf90f143c6'
RES = [256, 512]
THRESH = (0.2, 0.3, 0.5, 0.99)
CONTENT = ["000000000139.jpg", "000000000285.jpg", "000000000632.jpg", "000000000724.jpg", "000000000776.jpg", "000000000785.jpg", "000000000802.jpg", "000000000872.jpg", "000000000885.jpg", "000000001000.jpg", "000000001268.jpg", "000000001296.jpg", "000000001353.jpg", "000000001425.jpg", "000000001490.jpg", "000000001503.jpg", "000000001532.jpg", "000000001584.jpg", "000000001675.jpg", "000000001761.jpg"]
STYLE = ["Impressionism/max-liebermann_road-in-dutch-village-1885.jpg", "Post_Impressionism/henri-martin_saint-cirq-lapopie-over-the-roofs.jpg", "Realism/ivan-shishkin_forest-1893.jpg", "Mannerism_Late_Renaissance/andrea-del-sarto_assumption-of-the-virgin-1529.jpg", "Northern_Renaissance/mabuse_prince-hans-of-denmark-norway-and-sweden.jpg", "Pop_Art/hiro-yamagata_grand-prix-1981.jpg", "Expressionism/amedeo-modigliani_seated-nude-1917-2.jpg", "Rococo/louise-elisabeth-vigee-le-brun_giuseppina-grassini-in-the-role-of-zaire-1804.jpg", "Fauvism/georges-braque_antwerp-harbor-1905.jpg", "Art_Nouveau_Modern/raphael-kirchner_on-holiday-1.jpg", "Symbolism/gustav-klimt_pine-forest-ii.jpg", "Romanticism/konstantin-makovsky_sunday-evening-in-the-village.jpg", "Cubism/olexandr-archipenko_woman-with-umbrella-1919.jpg", "High_Renaissance/pinturicchio_madonna-with-writing-child-1498.jpg", "New_Realism/john-french-sloan_remember-the-spanish-leather-miner-self-caricature.jpg", "Ukiyo_e/kitagawa-utamaro_a-scene-on-the-bridge-and-beld-1.jpg", "Minimalism/martin-barre_76-77-c-147-5x140-1977.jpg", "Baroque/joseph-wright_dressing-the-kitten.jpg", "Naive_Art_Primitivism/arman-manookian_hawaiian-woman-1929.jpg", "Contemporary_Realism/jamie-wyeth_portrait-of-orca-bates-1989.jpg"]
def log(*a):
    print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)
def findIn(pat):
    for d in range(1, 5):
        c = sorted(glob.glob('/kaggle/input/' + '*/' * d + pat))
        if c:
            return c[0]
    raise SystemExit(f'not found under /kaggle/input: {pat}; inputs: {os.listdir("/kaggle/input")}')
os.makedirs(f'{OUT}/mech/out', exist_ok=True)
os.makedirs(f'{OUT}/mech/figs', exist_ok=True)
man = {'slug': SLUG, 'startedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'budgetSec': BUDGET_SEC, 'steps': {}, 'runs': {}}
def save():
    man['elapsedSec'] = round(time.time() - T0, 1)
    json.dump(man, open(f'{OUT}/mech/out/manifest_{SLUG}.json', 'w'), indent=1)
d = f'{TP}/StyTR-2'
r = subprocess.run(f'git clone -q {STYTR_URL} {d} && git -C {d} checkout -q {STYTR_SHA} && rm -rf {d}/.git', shell=True, capture_output=True, text=True)
man['steps']['clone'] = {'rc': r.returncode, 'err': (r.stdout + r.stderr)[-400:]}
log('clone rc', r.returncode)
if r.returncode != 0:
    man['abort'] = 'clone failed'
    save()
    raise SystemExit(1)
W = {k: findIn(f'stytr2_{k}_iter_160000.pth') for k in ('embedding', 'transformer', 'decoder')}
COCO = findIn('coco2017/val2017')
WIKI = os.path.dirname(findIn('Ukiyo_e'))
log('inputs', COCO, WIKI, [os.path.basename(v) for v in W.values()])
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
man.update({'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0) if dev.type == 'cuda' else None, 'device': dev.type})
if dev.type == 'cuda':
    torch.zeros(1, device=dev)
# StyTR-2 imports: util/misc.py breaks on new torchvision and ViT_helper uses the removed torch._six -> inject stubs
# (inference path never uses them); the repo is not modified.
six = types.ModuleType('torch._six')
import collections.abc
six.container_abcs = collections.abc
sys.modules['torch._six'] = six
util = types.ModuleType('util')
misc = types.ModuleType('util.misc')
for n in ('NestedTensor', 'nested_tensor_from_tensor_list', 'accuracy', 'get_world_size', 'interpolate', 'is_dist_avail_and_initialized'):
    setattr(misc, n, None)
box = types.ModuleType('util.box_ops')
util.misc, util.box_ops = misc, box
sys.modules['util'], sys.modules['util.misc'], sys.modules['util.box_ops'] = util, misc, box
cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
sys.path.insert(0, d)
import models.transformer as transformer
import models.StyTR as StyTR
if cvd is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = cvd
emb = StyTR.PatchEmbed()
emb.load_state_dict(torch.load(W['embedding'], map_location='cpu'))
trans = transformer.Transformer()
trans.load_state_dict(torch.load(W['transformer'], map_location='cpu'))
dec = StyTR.decoder
dec.load_state_dict(torch.load(W['decoder'], map_location='cpu'))
for m in (emb, trans, dec):
    m.to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
man['params'] = {'embedding': sum(p.numel() for p in emb.parameters()), 'transformer': sum(p.numel() for p in trans.parameters()), 'decoder': sum(p.numel() for p in dec.parameters())}
man['params']['total'] = sum(man['params'].values())
log('model loaded, params', man['params'])
save()
def loadSq(path, res):
    return T.Compose([T.Resize(res), T.CenterCrop(res), T.ToTensor()])(Image.open(path).convert('RGB')).unsqueeze(0)
def tokens(c):
    """PatchEmbed + content-aware positional encoding, exactly the call order of models/transformer.py Transformer.forward
    (pos interpolated to the content token grid; content and style are the same size here anyway)."""
    ct = emb(c)
    B, C, h, w = ct.shape
    pos = F.interpolate(trans.new_ps(trans.averagepooling(ct)), mode='bilinear', size=(h, w)).flatten(2).permute(2, 0, 1)
    return ct.flatten(2).permute(2, 0, 1), pos, (B, C, h, w)
def encC(c):
    tok, pos, (B, C, h, w) = tokens(c)
    ce = trans.encoder_c(tok, src_key_padding_mask=None, pos=pos)
    return ce.permute(1, 2, 0).reshape(B, C, h, w)
def full(c, s):
    with torch.no_grad():
        se = trans.encoder_s(emb(s).flatten(2).permute(2, 0, 1), src_key_padding_mask=None, pos=None)
    tok, pos, (B, C, h, w) = tokens(c)
    ce = trans.encoder_c(tok, src_key_padding_mask=None, pos=pos)
    hs = trans.decoder(ce, se, memory_key_padding_mask=None, pos=None, query_pos=pos)[0]
    return dec(hs.permute(1, 2, 0).reshape(B, C, h, w))
taps = {'stytr2_emb': lambda x: emb(x), 'stytr2_enc': encC, 'stytr2_full': full}
def gradMap(fn, x, s=None):
    x = x.clone().requires_grad_(True)
    f = fn(x) if s is None else fn(x, s)
    h, w = f.shape[-2:]
    f[:, :, h // 2, w // 2].sum().backward()
    return x.grad.detach().abs().sum(1)[0]
def areaRatio(g, ts=THRESH):
    """RepLKNet: smallest centred square holding >= t of the gradient mass; side in px, side ratio, area ratio."""
    H, W_ = g.shape
    tot = g.sum()
    cy, cx = H // 2, W_ // 2
    out = {}
    for t in ts:
        for r in range(0, max(H, W_)):
            m = g[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].sum()
            if m / tot >= t:
                out[str(t)] = {'side': 2 * r + 1, 'sideRatio': (2 * r + 1) / H, 'areaRatio': ((2 * r + 1) * (2 * r + 1)) / (H * W_)}
                break
    return out
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
truncated = False
for res in RES:
    files = [f'{COCO}/{f}' for f in CONTENT]
    sty = [f'{WIKI}/{f}' for f in STYLE]
    out = {'slug': SLUG, 'res': res, 'n': len(files), 'device': dev.type, 'gpu': man['gpu'], 'files': CONTENT, 'styleFiles': [os.path.basename(f) for f in STYLE], 'thresholds': list(THRESH), 'protocol': 'mean |d out_center / d input| over channels and images; centred-square mass ratio (RepLKNet)', 'models': {}}
    maps = {}
    for name, fn in taps.items():
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats() if dev.type == 'cuda' else None
        acc = torch.zeros(res, res, device=dev)
        done = 0
        err = ''
        for i, f in enumerate(files):
            if time.time() - T0 > BUDGET_SEC:
                truncated = True
                break
            try:
                x = loadSq(f, res).to(dev)
                acc += gradMap(fn, x, loadSq(sty[i], res).to(dev)) if name.endswith('_full') else gradMap(fn, x)
                done += 1
            except torch.cuda.OutOfMemoryError as e:
                err = f'OOM at image {i}: {str(e)[:200]}'
                torch.cuda.empty_cache()
                break
        if done == 0:
            out['models'][name] = {'error': err or 'no image processed (budget)', 'n': 0}
            log(res, name, out['models'][name])
            continue
        g = (acc / done).cpu()
        gn = g / g.max()
        np.save(f'{OUT}/mech/out/erf_stytr2_{res}_{name}.npy', gn.numpy().astype(np.float32))
        Image.fromarray((gn.numpy() * 65535).round().astype(np.uint16)).save(f'{OUT}/mech/out/erf_stytr2_{res}_{name}_gn16.png')
        maps[name] = gn
        out['models'][name] = {'areaRatio': areaRatio(g), 'n': done, 'sec': round(time.time() - t0, 1), 'centerFrac': float(g[res // 2 - 4:res // 2 + 4, res // 2 - 4:res // 2 + 4].sum() / g.sum()), 'peakMB': round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == 'cuda' else None, 'error': err}
        log(res, name, json.dumps(out['models'][name]))
        torch.cuda.empty_cache() if dev.type == 'cuda' else None
    out['truncated'] = truncated
    json.dump(out, open(f'{OUT}/mech/out/erf_stytr2_{res}.json', 'w'), indent=1)
    man['runs'][str(res)] = {k: (v.get('areaRatio', {}).get('0.5', {}).get('side'), v.get('areaRatio', {}).get('0.99', {}).get('side'), v.get('n')) for k, v in out['models'].items()}
    save()
    if maps:
        names = list(maps)
        fig, axs = plt.subplots(1, len(names), figsize=(4 * len(names), 4.3))
        for ax, name in zip(np.atleast_1d(axs), names):
            ax.imshow(np.log1p(maps[name].numpy() * 100), cmap='inferno')
            ar = out['models'][name]['areaRatio']
            ax.set_title(f"{name}\nside(50%)={ar['0.5']['side']}px  side(99%)={ar['0.99']['side']}px", fontsize=9)
            ax.axis('off')
        fig.suptitle(f'StyTR-2 ERF: mean |grad| of centre output w.r.t. input over {len(files)} COCO val images at {res}x{res} (log scale)', fontsize=9)
        fig.tight_layout()
        fig.savefig(f'{OUT}/mech/figs/erf_stytr2_r{res}.png', dpi=130)
        plt.close(fig)
man['truncated'] = truncated
man['finishedAt'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
save()
log('DONE', json.dumps(man['runs']))
