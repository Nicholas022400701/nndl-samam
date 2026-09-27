"""逐帧的内容/风格指标，定义照上游 LOSS/losses.py（也是 AdaIN/StyTr² 的训练损失定义），VGG 用 vgg_normalised.pth：
  内容损失 = MSE(normal(relu4_1(O)), normal(relu4_1(C))) + MSE(normal(relu5_1(O)), normal(relu5_1(C)))，normal = 按通道减均值除标准差
  风格损失 = Σ_{relu1_1,2_1,3_1,4_1,5_1} MSE(μ(O), μ(S)) + MSE(σ(O), σ(S))
  LPIPS(O, C)（AlexNet 版，lpips 包默认）作为内容保持指标；论文主指标 ArtFID/CFSD 由 A 的脚本对保存的帧另算。
"""
import torch
import torch.nn as nn
def vggSeq():
    r = lambda: nn.ReflectionPad2d((1, 1, 1, 1))
    mp = lambda: nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True)
    return nn.Sequential(nn.Conv2d(3, 3, (1, 1)), r(), nn.Conv2d(3, 64, (3, 3)), nn.ReLU(), r(), nn.Conv2d(64, 64, (3, 3)), nn.ReLU(), mp(),
        r(), nn.Conv2d(64, 128, (3, 3)), nn.ReLU(), r(), nn.Conv2d(128, 128, (3, 3)), nn.ReLU(), mp(),
        r(), nn.Conv2d(128, 256, (3, 3)), nn.ReLU(), r(), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(), r(), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(), r(), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(), mp(),
        r(), nn.Conv2d(256, 512, (3, 3)), nn.ReLU(), r(), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(), r(), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(), r(), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(), mp(),
        r(), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(), r(), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(), r(), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(), r(), nn.Conv2d(512, 512, (3, 3)), nn.ReLU())
def meanStd(f, eps=1e-5):
    N, C = f.shape[:2]
    v = f.reshape(N, C, -1).var(dim=2) + eps
    return f.reshape(N, C, -1).mean(dim=2).view(N, C, 1, 1), v.sqrt().view(N, C, 1, 1)
def normal(f):
    m, s = meanStd(f)
    return (f - m) / s
class VggMetrics:
    def __init__(self, vggPath, device, lpipsNet='alex'):
        vgg = vggSeq()
        vgg.load_state_dict(torch.load(vggPath, map_location='cpu'))
        layers = list(vgg.children())[:44]
        cuts = [(0, 4), (4, 11), (11, 18), (18, 31), (31, 44)]
        self.enc = nn.ModuleList([nn.Sequential(*layers[a:b]) for a, b in cuts]).to(device).eval()
        for p in self.enc.parameters():
            p.requires_grad = False
        self.mse = nn.MSELoss()
        self.device = device
        self.lp = None
        if lpipsNet:
            try:
                import lpips
                self.lp = lpips.LPIPS(net=lpipsNet, verbose=False).to(device).eval()
            except Exception as e:
                print('lpips unavailable:', repr(e)[:200])
        self.styleFeats = None
    @torch.no_grad()
    def feats(self, x):
        out = []
        h = x.to(self.device)
        for e in self.enc:
            h = e(h)
            out.append(h)
        return out
    @torch.no_grad()
    def setStyle(self, style):
        self.styleFeats = [meanStd(f) for f in self.feats(style)]
    @torch.no_grad()
    def contentLoss(self, out, content):
        fo, fc = self.feats(out), self.feats(content)
        return (self.mse(normal(fo[3]), normal(fc[3])) + self.mse(normal(fo[4]), normal(fc[4]))).item()
    @torch.no_grad()
    def styleLoss(self, out):
        tot = 0.0
        for f, (m, s) in zip(self.feats(out), self.styleFeats):
            mo, so = meanStd(f)
            tot += (self.mse(mo, m) + self.mse(so, s)).item()
        return tot
    @torch.no_grad()
    def lpips(self, out, content):
        if self.lp is None:
            return float('nan')
        return self.lp(out.to(self.device) * 2 - 1, content.to(self.device) * 2 - 1).item()
    def all(self, out, content):
        return {'contentLoss': self.contentLoss(out, content), 'styleLoss': self.styleLoss(out), 'lpips': self.lpips(out, content)}
