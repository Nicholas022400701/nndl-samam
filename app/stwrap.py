"""三种任意风格迁移方法的统一推理封装（只用官方权重，推理期不改权重）。
统一接口：
  m = build(name, paths, device)      name in {'samam', 'adain', 'stytr2'}
  m.setStyle(style)                    style: [1,3,h,w] in [0,1]，风格分支只算一次并缓存
  out = m.stylize(content)             content: [1,3,H,W] in [0,1] -> [1,3,H,W] in [0,1]（内部补到 8 的倍数再裁回）
SaMam 额外暴露 encode(content)->res（解码器前的 token 特征图，1/8 分辩率）与 decode(res)，供特征级时序融合。
说明：三种方法的风格分支都只依赖风格图，风格图固定时缓存与逐帧重算结果完全一致（不是稳定化手段，只是省算力）。
paths 键：upstream（SaMam 仓库）、samamCkpt、vgg、adainDecoder、stytrDir（StyTR-2 仓库）、stytrDecoder、stytrTrans、stytrEmbed。
"""
import os
import sys
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
def padTo(x, m=8):
    H, W = x.shape[-2:]
    ph, pw = (-H) % m, (-W) % m
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    return x, (H, W)
class _repoOnPath:
    """两个基线仓库都有顶层 function.py / net.py 等同名模块：导入期间把仓库放到 sys.path[0] 并清掉同名缓存，导入完恢复。"""
    names = ('function', 'net', 'models', 'models.transformer', 'models.StyTR', 'models.ViT_helper', 'sampler')
    def __init__(self, d):
        self.d = d
    def __enter__(self):
        for n in self.names:
            sys.modules.pop(n, None)
        sys.path.insert(0, self.d)
    def __exit__(self, *a):
        sys.path.remove(self.d)
        for n in self.names:
            sys.modules.pop(n, None)
def mambaAvailable():
    try:
        import mamba_ssm
        return True
    except Exception:
        return False
class SaMamWrap:
    name = 'samam'
    def __init__(self, paths, device, patch=8, mamba=None):
        up = paths['upstream']
        if up not in sys.path:
            sys.path.insert(0, up)
        from MODEL.SaMam_model import SaMam
        if mamba is None:
            env = os.environ.get('ST_SAMAM_MAMBA')
            mamba = int(env) if env in ('0', '1') else (1 if (device.type == 'cuda' and mambaAvailable()) else 0)
        self.mamba = mamba
        self.net = SaMam(nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=256, patch_size=patch, representation_dim=64, d_state=16, expand=2.0, compress_ratio=8, squeeze_factor=8, mamba_from_trion=mamba)
        ck = torch.load(paths['samamCkpt'], map_location='cpu', weights_only=False)
        sd = ck['state_dict'] if 'state_dict' in ck else ck
        sd = {k[6:]: v for k, v in sd.items() if k.startswith('model.')}
        self.net.load_state_dict(sd, strict=True)
        self.net.to(device).eval()
        self.device = device
        self.emb = None
    def params(self):
        return sum(p.numel() for p in self.net.parameters())
    @torch.no_grad()
    def setStyle(self, style):
        s, _ = padTo(style.to(self.device))
        self.emb = self.net.global_embedder(self.net.style_encoder(s))
    @torch.no_grad()
    def encode(self, content):
        c, hw = padTo(content.to(self.device))
        res = self.net.content_encoder(c)
        for g in self.net.SAVSSGs:
            res = g(res, self.emb)
        return res, hw
    @torch.no_grad()
    def decode(self, res, hw):
        H, W = hw
        return self.net.decoder(res)[..., :H, :W].clamp(0, 1)
    def stylize(self, content):
        res, hw = self.encode(content)
        return self.decode(res, hw)
class AdaINWrap:
    name = 'adain'
    def __init__(self, paths, device):
        with _repoOnPath(paths['adainDir']):
            import net as adainNet
            from function import adaptive_instance_normalization
        self.adain = adaptive_instance_normalization
        vgg = adainNet.vgg
        vgg.load_state_dict(torch.load(paths['vgg'], map_location='cpu'))
        self.vgg = nn.Sequential(*list(vgg.children())[:31]).to(device).eval()
        self.dec = adainNet.decoder
        self.dec.load_state_dict(torch.load(paths['adainDecoder'], map_location='cpu'))
        self.dec.to(device).eval()
        self.device = device
        self.styleF = None
    def params(self):
        return sum(p.numel() for p in self.vgg.parameters()) + sum(p.numel() for p in self.dec.parameters())
    @torch.no_grad()
    def setStyle(self, style):
        s, _ = padTo(style.to(self.device))
        self.styleF = self.vgg(s)
    @torch.no_grad()
    def stylize(self, content):
        c, (H, W) = padTo(content.to(self.device))
        f = self.adain(self.vgg(c), self.styleF)
        return self.dec(f)[..., :H, :W].clamp(0, 1)
def _stubDetrUtil():
    """StyTR-2 的 util/misc.py 在 torchvision>=0.10 上 import 失败（版本字串比较 bug），models/ViT_helper.py 引用已删除的 torch._six；
    推理路径都用不到，注入空壳模块（不改第三方仓库文件）。"""
    if 'torch._six' not in sys.modules:
        import collections.abc
        six = types.ModuleType('torch._six')
        six.container_abcs = collections.abc
        sys.modules['torch._six'] = six
    if 'util.misc' in sys.modules:
        return
    util = types.ModuleType('util')
    misc = types.ModuleType('util.misc')
    for n in ('NestedTensor', 'nested_tensor_from_tensor_list', 'accuracy', 'get_world_size', 'interpolate', 'is_dist_avail_and_initialized'):
        setattr(misc, n, None)
    box = types.ModuleType('util.box_ops')
    util.misc, util.box_ops = misc, box
    sys.modules['util'], sys.modules['util.misc'], sys.modules['util.box_ops'] = util, misc, box
class StyTR2Wrap:
    name = 'stytr2'
    def __init__(self, paths, device):
        _stubDetrUtil()
        cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
        if device.type == 'cuda':
            torch.zeros(1, device=device)
        with _repoOnPath(paths['stytrDir']):
            import models.transformer as transformer
            import models.StyTR as StyTR
        if cvd is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = cvd
        self.emb = StyTR.PatchEmbed()
        self.emb.load_state_dict(torch.load(paths['stytrEmbed'], map_location='cpu'))
        self.trans = transformer.Transformer()
        self.trans.load_state_dict(torch.load(paths['stytrTrans'], map_location='cpu'))
        self.dec = StyTR.decoder
        self.dec.load_state_dict(torch.load(paths['stytrDecoder'], map_location='cpu'))
        for m in (self.emb, self.trans, self.dec):
            m.to(device).eval()
        self.device = device
        self.styleE = None
    def params(self):
        return sum(p.numel() for m in (self.emb, self.trans, self.dec) for p in m.parameters())
    @torch.no_grad()
    def setStyle(self, style):
        s, _ = padTo(style.to(self.device))
        tok = self.emb(s).flatten(2).permute(2, 0, 1)
        self.styleE = self.trans.encoder_s(tok, src_key_padding_mask=None, pos=None)
    @torch.no_grad()
    def stylize(self, content):
        """复刻 models/transformer.py Transformer.forward 的调用顺序，只改两处形状处理：
        内容位置编码插值到内容自身 token 网格（原码插值到风格图网格，隐含要求内容/风格同尺寸）；
        输出按真实 (h,w) 还原（原码按 sqrt(N) 假定正方形）。数学运算与权重不变。"""
        c, (H, W) = padTo(content.to(self.device))
        ct = self.emb(c)
        B, C, h, w = ct.shape
        pos = F.interpolate(self.trans.new_ps(self.trans.averagepooling(ct)), mode='bilinear', size=(h, w))
        pos = pos.flatten(2).permute(2, 0, 1)
        tok = ct.flatten(2).permute(2, 0, 1)
        ce = self.trans.encoder_c(tok, src_key_padding_mask=None, pos=pos)
        hs = self.trans.decoder(ce, self.styleE, memory_key_padding_mask=None, pos=None, query_pos=pos)[0]
        hs = hs.permute(1, 2, 0).reshape(B, C, h, w)
        return self.dec(hs)[..., :H, :W].clamp(0, 1)
def build(name, paths, device, **kw):
    return {'samam': SaMamWrap, 'adain': AdaINWrap, 'stytr2': StyTR2Wrap}[name](paths, device, **kw)
def defaultPaths(root):
    """本机布局：root=/data/samam；Kaggle 布局由 kernel 主脚本另行拼装。"""
    a = os.path.join(root, 'app', 'assets', 'up')
    return {'upstream': os.path.join(root, 'upstream', 'SaMam'), 'samamCkpt': os.path.join(root, 'common', 'assets', 'SaMam_patchsize_x8.ckpt'), 'vgg': os.path.join(a, 'vgg_normalised.pth'), 'adainDir': os.path.join(root, 'app', 'third_party', 'pytorch-AdaIN'), 'adainDecoder': os.path.join(a, 'adain_decoder.pth'), 'stytrDir': os.path.join(root, 'app', 'third_party', 'StyTR-2'), 'stytrDecoder': os.path.join(a, 'stytr2_decoder_iter_160000.pth'), 'stytrTrans': os.path.join(a, 'stytr2_transformer_iter_160000.pth'), 'stytrEmbed': os.path.join(a, 'stytr2_embedding_iter_160000.pth'), 'raft': os.path.join(a, 'raft_large_C_T_SKHT_V2-ff5fadd5.pth')}
