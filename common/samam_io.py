"""SaMam 加载/前向工具（不改 upstream；纯 torch 路径 mamba_from_trion=0 可在 CPU 跑）。
用法：
  from samam_io import upstreamPath, buildModel, loadCkpt, stylize
  net = buildModel(patch=8, mamba=0); loadCkpt(net, 'SaMam_patchsize_x8.ckpt')
"""
import os
import sys
import time
import torch
here = os.path.dirname(os.path.abspath(__file__))
upstreamPath = os.environ.get('SAMAM_UPSTREAM', os.path.join(os.path.dirname(here), 'upstream', 'SaMam'))
if upstreamPath not in sys.path:
    sys.path.insert(0, upstreamPath)
upstreamCommit = 'b0911ac655c208e8bcedff8d5a5c4e335c0f6577'
def buildModel(patch=8, mamba=0, **kw):
    from MODEL.SaMam_model import SaMam
    cfg = dict(nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=256, patch_size=patch, representation_dim=64, d_state=16, expand=2.0, compress_ratio=8, squeeze_factor=8, mamba_from_trion=mamba)
    cfg.update(kw)
    return SaMam(**cfg)
def loadCkpt(net, path, device='cpu'):
    """官方 Lightning ckpt：state_dict 键形如 model.xxx / loss_func.xxx；只取 model.* 去前缀。返回 (missing, unexpected)。"""
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck['state_dict'] if 'state_dict' in ck else ck
    sd = {k[6:]: v for k, v in sd.items() if k.startswith('model.')}
    r = net.load_state_dict(sd, strict=True)
    return r
def loadImg(path, size=None, crop=False):
    """按上游 test_utils：content 只 ToTensor；style Resize(短边=size)。size=None 不缩放。crop=True 时 Resize 后 CenterCrop 到 size×size。"""
    from PIL import Image
    from torchvision import transforms as T
    img = Image.open(path).convert('RGB')
    ts = []
    if size:
        ts.append(T.Resize(size))
        if crop:
            ts.append(T.CenterCrop(size))
    ts.append(T.ToTensor())
    return T.Compose(ts)(img).unsqueeze(0)
def padTo(x, m):
    """把 H,W 反射补到 m 的倍数（patch embed 需要整除），返回 (x, (H,W))。"""
    H, W = x.shape[-2:]
    ph, pw = (-H) % m, (-W) % m
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode='reflect')
    return x, (H, W)
@torch.no_grad()
def stylize(net, content, style, timing=False):
    dev = next(net.parameters()).device
    c, s = content.to(dev), style.to(dev)
    c, (H, W) = padTo(c, 8)
    s, _ = padTo(s, 8)
    if timing and dev.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out = net(c, s)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    out = out[..., :H, :W].clamp(0, 1)
    if timing:
        mem = torch.cuda.max_memory_allocated() / 2**20 if dev.type == 'cuda' else None
        return out, {'sec': dt, 'peakMemMB': mem}
    return out
def envInfo():
    info = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'python': sys.version.split()[0], 'upstreamCommit': upstreamCommit}
    try:
        import mamba_ssm
        info['mambaSsm'] = getattr(mamba_ssm, '__version__', 'yes')
    except Exception as e:
        info['mambaSsm'] = None
    return info
