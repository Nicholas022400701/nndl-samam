"""R1 指标（与上游 LOSS/losses.py 对齐）。
VGG：AdaIN 版 vgg_normalised.pth（首层 1×1 conv 3→3，reflect pad，ceil_mode maxpool），层切分与上游一致：
  enc_1 [:4] → relu1_1, enc_2 [4:11] → relu2_1, enc_3 [11:18] → relu3_1, enc_4 [18:31] → relu4_1, enc_5 [31:44] → relu5_1。
上游定义：content = MSE(normal(relu5_1)) + MSE(normal(relu4_1))（normal = 按通道减均值除标准差，eps 1e-5）；
          style = Σ_{relu1_1..relu5_1} MSE(mean)+MSE(std)。
差异说明：任务书写 "relu4_1 内容损失" 与 "relu1_1–relu4_1 风格损失"，上游实际多了 relu5_1。这里同时输出：
  contentUp（上游 2 层）、content41（只 relu4_1 归一化项）、styleUp（上游 5 层）、style14（relu1_1–relu4_1 四层，StyTR²/AdaIN 论文评测口径）。
另：lpipsAlex（content vs output，内容保持；StyleID 口径 lpips alex，输入 2x-1）、ssim（content vs output，RGB，data_range 1）。
论文协议（StyleID evaluation/eval_artfid.py，SaMam Table 1 沿用）：
  fid：ArtFID 的 Inception3（art_inception.pth，HF matthias-wright/art_inception，2048-d 特征，输入 Resize(短边 512)+ToTensor，不做 ImageNet 归一化），
       风格化结果集合 vs 风格图集合（论文里 800 vs 40）；StyleID 默认 mode art_fid_inf，但 N<5000 时它退化为普通 FID，这里直接算普通 FID。
  artFid = (1 + mean lpipsAlex) × (1 + fid)。
  cfsd：torchvision vgg19(ImageNet) features 到第 11 层（relu3_1）输出，ImageNet 归一化，不缩放；patch 自相似矩阵 (HW×HW，特征先 /C) 的
        softmax(content) 与 log_softmax(stylized) 之间的 KL（batchmean）。512 输入时矩阵 16384²，需要 GPU。
CLI：python metrics.py --outDir D --contentDir C --styleDir S --vgg vgg_normalised.pth --res 512 [--timing D/timing.json] [--list eval_list.json] [--artInception art_inception.pth] [--noCfsd] → D/metrics.json
outDir 文件名约定 <contentStem>__<styleStem>.(png|jpg)；content/style 按 Resize(短边 res)+CenterCrop(res) 预处理，与 stylize_r1.py 一致。"""
import argparse
import glob
import json
import os
import statistics
import torch
import torch.nn as nn
def vggLayers():
    return nn.Sequential(nn.Conv2d(3, 3, 1), nn.ReflectionPad2d(1), nn.Conv2d(3, 64, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(64, 64, 3), nn.ReLU(), nn.MaxPool2d(2, 2, 0, ceil_mode=True),
        nn.ReflectionPad2d(1), nn.Conv2d(64, 128, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(128, 128, 3), nn.ReLU(), nn.MaxPool2d(2, 2, 0, ceil_mode=True),
        nn.ReflectionPad2d(1), nn.Conv2d(128, 256, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(256, 256, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(256, 256, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(256, 256, 3), nn.ReLU(), nn.MaxPool2d(2, 2, 0, ceil_mode=True),
        nn.ReflectionPad2d(1), nn.Conv2d(256, 512, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(), nn.MaxPool2d(2, 2, 0, ceil_mode=True),
        nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU())
def meanStd(f, eps=1e-5):
    N, C = f.shape[:2]
    v = f.view(N, C, -1).var(dim=2) + eps
    return f.view(N, C, -1).mean(dim=2).view(N, C, 1, 1), v.sqrt().view(N, C, 1, 1)
def normal(f, eps=1e-5):
    m, s = meanStd(f, eps)
    return (f - m) / s
class VggFeat(nn.Module):
    cuts = [(0, 4), (4, 11), (11, 18), (18, 31), (31, 44)]
    def __init__(self, vggPath):
        super().__init__()
        enc = vggLayers()
        enc.load_state_dict(torch.load(vggPath, map_location='cpu'))
        layers = list(enc.children())[:44]
        self.encs = nn.ModuleList([nn.Sequential(*layers[a:b]) for a, b in self.cuts])
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
    def forward(self, x):
        out = []
        for e in self.encs:
            x = e(x)
            out.append(x)
        return out
    def relu4_1(self, x):
        for e in self.encs[:4]:
            x = e(x)
        return x
def styleTerms(fo, fs):
    t = []
    for a, b in zip(fo, fs):
        ma, sa = meanStd(a)
        mb, sb = meanStd(b)
        t.append((nn.functional.mse_loss(ma, mb) + nn.functional.mse_loss(sa, sb)).item())
    return t
@torch.no_grad()
def vggMetrics(vgg, out, content, style):
    """out/content/style: (1,3,H,W) in [0,1]；content 与 out 同尺寸。返回 dict。"""
    fo, fc, fs = vgg(out), vgg(content), vgg(style)
    c41 = nn.functional.mse_loss(normal(fo[3]), normal(fc[3])).item()
    c51 = nn.functional.mse_loss(normal(fo[4]), normal(fc[4])).item()
    st = styleTerms(fo, fs)
    return {'contentUp': c41 + c51, 'content41': c41, 'content51': c51, 'styleUp': sum(st), 'style14': sum(st[:4]), 'styleLayers': st}
class Lpips:
    def __init__(self, device):
        import lpips
        self.fn = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
    @torch.no_grad()
    def __call__(self, a, b):
        return self.fn(a * 2 - 1, b * 2 - 1).item()
def ssim(a, b):
    from skimage.metrics import structural_similarity
    x = a[0].permute(1, 2, 0).cpu().numpy()
    y = b[0].permute(1, 2, 0).cpu().numpy()
    return float(structural_similarity(x, y, channel_axis=2, data_range=1.0))
class Cfsd:
    """StyleID PatchSimi：vgg19 features[:12]（到 relu3_1），ImageNet 归一化。"""
    def __init__(self, device):
        from torchvision.models import vgg19, VGG19_Weights
        self.net = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:12].to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    def simi(self, f):
        b, c, h, w = f.shape
        x = f.permute(0, 3, 2, 1).reshape(b, h * w, c).div(c)
        return torch.bmm(x, x.transpose(1, 2))
    @torch.no_grad()
    def __call__(self, out, content):
        fo = self.net((out - self.mean) / self.std)
        fc = self.net((content - self.mean) / self.std)
        q = nn.functional.log_softmax(self.simi(fo), dim=-1).reshape(1, -1)
        p = nn.functional.softmax(self.simi(fc), dim=-1).reshape(1, -1)
        return nn.functional.kl_div(q, p, reduction='batchmean').item()
class ArtInception:
    """ArtFID 特征提取器（vendor/inception_artfid.py，来自 StyleID/art-fid，MIT）。"""
    def __init__(self, ckpt, device):
        import importlib.util
        spec = importlib.util.spec_from_file_location('inception_artfid', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vendor', 'inception_artfid.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.net = mod.Inception3().to(device)
        self.net.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
        self.net.eval()
        self.device = device
    @torch.no_grad()
    def feats(self, files, res=512):
        from PIL import Image
        from torchvision import transforms as T
        tf = T.Compose([T.Resize(res), T.ToTensor()])
        out = []
        for f in files:
            out.append(self.net(tf(Image.open(f).convert('RGB')).unsqueeze(0).to(self.device), return_features=True).cpu().double())
        return torch.cat(out).numpy()
def frechet(a, b, eps=1e-6):
    import numpy as np
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1.dot(s2))
    covmean = covmean[0] if isinstance(covmean, tuple) else covmean
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    d = mu1 - mu2
    return float(d.dot(d) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))
def loadSq(path, res):
    from PIL import Image
    from torchvision import transforms as T
    return T.Compose([T.Resize(res), T.CenterCrop(res), T.ToTensor()])(Image.open(path).convert('RGB')).unsqueeze(0)
def loadRaw(path):
    from PIL import Image
    from torchvision import transforms as T
    return T.ToTensor()(Image.open(path).convert('RGB')).unsqueeze(0)
relMap = {}
def loadList(listPath):
    """eval_list.json 里的相对路径 → stem 映射，避免在大数据集目录里递归 glob。"""
    ev = json.load(open(listPath))
    for k in ('content', 'style'):
        for f in ev[k]['files']:
            relMap[os.path.splitext(os.path.basename(f))[0]] = f
def findFile(d, stem):
    if stem in relMap and os.path.exists(os.path.join(d, relMap[stem])):
        return os.path.join(d, relMap[stem])
    c = glob.glob(os.path.join(d, stem + '.*'))
    if not c:
        c = glob.glob(os.path.join(d, '*', stem + '.*'))
    if not c:
        c = glob.glob(os.path.join(d, '**', stem + '.*'), recursive=True)
    return c[0]
def agg(rows, keys):
    r = {}
    for k in keys:
        v = [x[k] for x in rows if k in x and x[k] is not None]
        if v:
            r[k] = {'mean': statistics.fmean(v), 'std': statistics.pstdev(v) if len(v) > 1 else 0.0, 'n': len(v)}
    return r
def evalDir(outDir, contentDir, styleDir, vggPath, res, timing=None, device=None, artInception=None, cfsd=True):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    vgg = VggFeat(vggPath).to(device)
    lp = Lpips(device)
    cf = Cfsd(device) if cfsd else None
    files = sorted(glob.glob(os.path.join(outDir, '*.png')) + glob.glob(os.path.join(outDir, '*.jpg')))
    tm = json.load(open(timing)) if timing and os.path.exists(timing) else {}
    rows = []
    cache = {}
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0]
        if '__' not in stem:
            continue
        cs, ss = stem.split('__')[:2]
        if cs not in cache:
            cache[cs] = loadSq(findFile(contentDir, cs), res).to(device)
        if ss not in cache:
            cache[ss] = loadSq(findFile(styleDir, ss), res).to(device)
        out = loadRaw(p).to(device)
        c, s = cache[cs], cache[ss]
        if out.shape[-2:] != c.shape[-2:]:
            out = nn.functional.interpolate(out, size=c.shape[-2:], mode='bilinear', align_corners=False)
        row = {'content': cs, 'style': ss, 'file': os.path.basename(p)}
        row.update(vggMetrics(vgg, out, c, s))
        row['lpipsAlex'] = lp(out, c)
        row['ssim'] = ssim(out, c)
        if cf is not None:
            row['cfsd'] = cf(out, c)
        if stem in tm:
            row.update({k: tm[stem].get(k) for k in ('sec', 'peakMemMB')})
        rows.append(row)
    keys = ['contentUp', 'content41', 'content51', 'styleUp', 'style14', 'lpipsAlex', 'ssim', 'cfsd', 'sec', 'peakMemMB']
    res_ = {'outDir': outDir, 'res': res, 'n': len(rows), 'agg': agg(rows, keys), 'rows': rows}
    if artInception and rows:
        styFiles = [findFile(styleDir, ss) for ss in sorted({r['style'] for r in rows})]
        outFiles = [os.path.join(outDir, r['file']) for r in rows]
        inc = ArtInception(artInception, device)
        fid = frechet(inc.feats(outFiles), inc.feats(styFiles))
        lpMean = res_['agg']['lpipsAlex']['mean']
        res_['setLevel'] = {'fid': fid, 'artFid': (1 + lpMean) * (1 + fid), 'lpipsMean': lpMean, 'nStylized': len(outFiles), 'nStyle': len(styFiles), 'fidNote': 'ArtFID Inception3 (art_inception.pth) 2048-d, Resize(512)+ToTensor, plain FID (StyleID art_fid_inf degenerates to FID for N<5000)'}
    return res_
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--outDir', required=True)
    ap.add_argument('--contentDir', required=True)
    ap.add_argument('--styleDir', required=True)
    ap.add_argument('--vgg', required=True)
    ap.add_argument('--res', type=int, required=True)
    ap.add_argument('--timing', default=None)
    ap.add_argument('--save', default=None)
    ap.add_argument('--list', default=None, help='eval_list.json，用其相对路径定位 content/style 文件')
    ap.add_argument('--artInception', default=None, help='art_inception.pth 路径；给了就算 FID/ArtFID')
    ap.add_argument('--noCfsd', action='store_true')
    a = ap.parse_args()
    if a.list:
        loadList(a.list)
    r = evalDir(a.outDir, a.contentDir, a.styleDir, a.vgg, a.res, a.timing or os.path.join(a.outDir, 'timing.json'), artInception=a.artInception, cfsd=not a.noCfsd)
    with open(a.save or os.path.join(a.outDir, 'metrics.json'), 'w') as f:
        json.dump(r, f, indent=1)
    print(json.dumps({'n': r['n'], 'agg': {k: round(v['mean'], 5) for k, v in r['agg'].items()}, 'setLevel': r.get('setLevel')}))
