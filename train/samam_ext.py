"""SaMam 训练扩展（agent B）。不改 upstream：批量化 SS2D 解码器扫描 + per-batch A/D 的纯 torch selective scan + 可选梯度检查点。
用法：先 sys.path 加上 upstream/SaMam 根目录，再 `import samam_ext; samam_ext.install(checkpoint=True)`，之后再构造 SaMam/LightningModel。
数学上与上游逐样本(batch=1)前向完全等价（无 BatchNorm；IN/池化/SConv/SCM 都逐样本），`selfTest()` 在 CPU 上核对。"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckptFn
useCkpt = False
mambaScan = None
def setMambaScan(on):
    """on=True：selectiveScan 在 CUDA 上改走 mamba-ssm 的 CUDA selective_scan_fn（batch 折进通道维，见 scanCuda）；需要 mamba_ssm 可导入。返回是否已启用。"""
    global mambaScan
    if not on:
        mambaScan = None
        return False
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    mambaScan = selective_scan_fn
    return True
def scanCuda(u, delta, A, Bm, Cm, D=None, delta_bias=None, delta_softplus=True):
    """mamba-ssm 的 CUDA scan 要求 A/D 无 batch 维，但支持分组 B/C（B:(b,G,N,L)，dim%G==0）。把 batch 折进通道：u→(1,B·KC,L)，A→(B·KC,N)，B/C→(1,B·K,N,L)，D/bias→(B·KC)；
    通道 b·KC+k·Cd+j 落在组 b·K+k，恰好对应样本 b 的第 k 个扫描方向，所以一次 CUDA 调用就算完整个 batch，且 per-batch A/D 天然支持。fwd+bwd 都是 mamba 的 CUDA 实现。"""
    Bn, K, N, L = Bm.shape
    KC = u.shape[1]
    A2 = (A if A.dim() == 3 else A.unsqueeze(0).expand(Bn, KC, N)).reshape(Bn * KC, N)
    D2 = None if D is None else (D if D.dim() == 2 else D.unsqueeze(0).expand(Bn, KC)).reshape(Bn * KC)
    bias2 = None if delta_bias is None else delta_bias.reshape(-1).repeat(Bn)
    y = mambaScan(u.reshape(1, Bn * KC, L).float().contiguous(), delta.reshape(1, Bn * KC, L).float().contiguous(), A2.float().contiguous(), Bm.reshape(1, Bn * K, N, L).float().contiguous(), Cm.reshape(1, Bn * K, N, L).float().contiguous(), None if D2 is None else D2.float().contiguous(), None, None if bias2 is None else bias2.float().contiguous(), delta_softplus, False)
    return y.view(Bn, KC, L)
def selectiveScan(u, delta, A, Bm, Cm, D=None, z=None, delta_bias=None, delta_softplus=True, return_last_state=False, **_):
    """u,delta:(B,KC,L)  A:(KC,N) 或 (B,KC,N)  Bm,Cm:(B,K,N,L)  D:(KC) 或 (B,KC)。与 ARCHI/selective_scan_torch.py 同算法（顺序循环，fp32），只是允许 A、D 带 batch 维。
    mambaScan 已启用且输入在 CUDA 上时走 scanCuda（同一数学，CUDA 核）。"""
    if mambaScan is not None and u.is_cuda:
        return scanCuda(u, delta, A, Bm, Cm, D, delta_bias, delta_softplus)
    Bn, K, N, L = Bm.shape
    KC = u.shape[1]
    Cd = KC // K
    if delta_bias is not None:
        delta = delta + delta_bias[..., None]
    if delta_softplus:
        delta = F.softplus(delta)
    u, delta, A, Bm, Cm = u.float(), delta.float(), A.float(), Bm.float(), Cm.float()
    if A.dim() == 2:
        A = A.unsqueeze(0).expand(Bn, KC, N)
    Bm = Bm.view(Bn, K, 1, N, L).expand(Bn, K, Cd, N, L).reshape(Bn, KC, N, L)
    Cm = Cm.view(Bn, K, 1, N, L).expand(Bn, K, Cd, N, L).reshape(Bn, KC, N, L)
    dA = torch.exp(torch.einsum('bdl,bdn->bdln', delta, A))
    dBu = torch.einsum('bdl,bdnl,bdl->bdln', delta, Bm, u)
    x = A.new_zeros((Bn, KC, N))
    ys = []
    for i in range(L):
        x = torch.addcmul(dBu[:, :, i, :], dA[:, :, i, :], x)
        ys.append((x * Cm[:, :, :, i]).sum(-1))
    y = torch.stack(ys, dim=2)
    if D is not None:
        y = y + u * (D.unsqueeze(-1) if D.dim() == 2 else D.view(1, KC, 1))
    return y
def coreS7Batched(self, x, representation):
    """替换 ARCHI/SAVSSM/SS2D_Decoder.SS2D.forward_core_S7：As/Ds 保留 batch 维。"""
    import ARCHI.SAVSSM.SS2D_Decoder as dec
    B, C, H, W = x.shape
    L = H * W
    K = 4
    x = x.view(B, C, -1).contiguous()
    (o1, o2, o3, o4), (i1, i2, i3, i4), _ = dec.get_permute_order(H, W)
    xs = torch.stack([x[:, :, o1], x[:, :, o2], x[:, :, o3], x[:, :, o4]], dim=1)
    x_dbl = torch.einsum('b k d l, k c d -> b k c l', xs.view(B, K, -1, L), self.x_proj_weight)
    dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
    dts = torch.einsum('b k r l, k d r -> b k d l', dts.view(B, K, -1, L), self.dt_projs_weight)
    xs = xs.float().view(B, -1, L)
    dts = dts.contiguous().float().view(B, -1, L)
    Bs = Bs.float().view(B, K, -1, L)
    Cs = Cs.float().view(B, K, -1, L)
    Ds = self.Ds_generate(representation).view(B, -1)
    As = -torch.exp(self.A_logs_generate(representation).float()).view(B, -1, self.d_state)
    bias = self.dt_projs_bias.float().view(-1)
    outY = selectiveScan(xs, dts, As, Bs, Cs, Ds, delta_bias=bias, delta_softplus=True).view(B, K, -1, L)
    return outY[:, 0, :, i1], outY[:, 1, :, i2], outY[:, 2, :, i3], outY[:, 3, :, i4]
def wrapCkpt(fn):
    def inner(self, *args):
        if useCkpt and torch.is_grad_enabled() and self.training:
            return ckptFn(fn, self, *args, use_reentrant=False)
        return fn(self, *args)
    return inner
def install(checkpoint=True):
    """猴子补丁：torch 版 selective_scan_fn → 本文件实现（编码器 A/D 无 batch 维也兼容）；解码器 forward_core_S7 → 批量版；两者按需包梯度检查点。"""
    global useCkpt
    useCkpt = checkpoint
    import ARCHI.selective_scan_torch as sst
    import ARCHI.SS2D_Encoder as enc
    import ARCHI.SAVSSM.SS2D_Decoder as dec
    sst.selective_scan_fn = selectiveScan
    if not getattr(enc.SS2D_encoder, '_extPatched', False):
        enc.SS2D_encoder.forward_core_S6 = wrapCkpt(enc.SS2D_encoder.forward_core_S6)
        enc.SS2D_encoder._extPatched = True
    if not getattr(dec.SS2D, '_extPatched', False):
        dec.SS2D.forward_core_S7 = wrapCkpt(coreS7Batched)
        dec.SS2D._extPatched = True
def selfTest(embed=32, patch=8, size=64, bs=3, seed=0):
    """CPU 等价性检查：批量前向 vs 逐样本前向（上游原始类，未打补丁），返回最大绝对差。"""
    import importlib
    from MODEL.SaMam_model import SaMam
    torch.manual_seed(seed)
    net = SaMam(embed_dim=embed, patch_size=patch, representation_dim=16, d_state=4, expand=2., compress_ratio=8, squeeze_factor=8, mamba_from_trion=0).eval()
    c = torch.rand(bs, 3, size, size)
    s = torch.rand(bs, 3, size, size)
    with torch.no_grad():
        ref = torch.cat([net(c[i:i + 1], s[i:i + 1]) for i in range(bs)])
        install(checkpoint=False)
        for m in net.modules():
            if hasattr(m, 'selective_scan'):
                m.selective_scan = selectiveScan
        out = net(c, s)
    return (out - ref).abs().max().item(), ref.abs().mean().item()
if __name__ == '__main__':
    import sys
    sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '/data/samam/upstream/SaMam')
    d, m = selfTest()
    print(f'maxAbsDiff={d:.3e} refMeanAbs={m:.3f}')
def lossTerms(lf, Ics, c, s, Icc=None, Iss=None):
    """与 LOSS/losses.py Integration_loss.forward 同数学，但恒等项可选（Icc/Iss 为 None 时返回 0）。返回未加权的 (L_c, L_s, L_id1, L_id2)。"""
    from LOSS.loss_util import normal
    Icf = lf.encode_with_intermediate(c)
    Isf = lf.encode_with_intermediate(s)
    Icsf = lf.encode_with_intermediate(Ics)
    lc = lf.calc_content_loss(normal(Icsf[-1]), normal(Icf[-1])) + lf.calc_content_loss(normal(Icsf[-2]), normal(Icf[-2]))
    ls = sum(lf.calc_style_loss(Icsf[i], Isf[i]) for i in range(5))
    z = Ics.new_zeros(())
    if Icc is None:
        return lc, ls, z, z
    l1 = lf.calc_content_loss(Icc, c) + lf.calc_content_loss(Iss, s)
    Iccf = lf.encode_with_intermediate(Icc)
    Issf = lf.encode_with_intermediate(Iss)
    l2 = sum(lf.calc_content_loss(Iccf[i], Icf[i]) + lf.calc_content_loss(Issf[i], Isf[i]) for i in range(5))
    return lc, ls, l1, l2
def makeLoss(vggPath=None):
    """构造上游 Integration_loss。vggPath 为 None 时先用随机初始化的同结构 VGG 存一份临时权重再载入（只用于测速，数值无意义）。"""
    import os, tempfile
    import LOSS.losses as L
    if vggPath is None:
        import torch.nn as nn
        src = open(L.__file__, encoding='utf-8').read()
        body = src[src.index('encoder = nn.Sequential('):src.index('encoder.load_state_dict')]
        ns = {'nn': nn}
        exec(body, ns)
        vggPath = os.path.join(tempfile.gettempdir(), 'vgg_random.pth')
        torch.save(ns['encoder'].state_dict(), vggPath)
    L.vgg_ckp = vggPath
    return L.Integration_loss()
def findInput(name, root='/kaggle/input'):
    """Kaggle 输入挂载在 /kaggle/input/datasets/<owner>/<slug>/ 或 /kaggle/input/kernels/<owner>/<slug>/ 或旧式 /kaggle/input/<slug>/。先试固定层级，再递归兜底；找不到返回 None。"""
    import glob, os
    if os.path.exists(name):
        return name
    base = os.path.basename(name)
    for pat in (f'{root}/*/*/*/{base}', f'{root}/*/{base}', f'{root}/*/*/{base}', f'{root}/*/*/*/*/{base}'):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    hits = sorted(glob.glob(os.path.join(root, '**', base), recursive=True))
    return hits[0] if hits else None
def tryMamba(timeout=900):
    """按官方 release 命名尝试装 mamba-ssm 2.3.2.post1 + causal-conv1d 1.7.0 的预编译 wheel（与 A 的 common/gen_eval.py 同一 URL 模板，A 实测 Kaggle 上 32 s 装好），返回 (ok, info)。装不上或导入失败即 False，不编译源码。"""
    import subprocess, sys, time
    t = time.time()
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        return True, {'mamba': 'already installed', 'sec': 0}
    except Exception:
        pass
    abi = 'TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE'
    tv = '.'.join(torch.__version__.split('+')[0].split('.')[:2])
    py = f'cp{sys.version_info.major}{sys.version_info.minor}'
    cc = f'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch{tv}cxx11abi{abi}-{py}-{py}-linux_x86_64.whl'
    ms = f'https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1+cu12torch{tv}cxx11abi{abi}-{py}-{py}-linux_x86_64.whl'
    try:
        r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', cc, ms], capture_output=True, text=True, timeout=timeout)
        tail = (r.stdout + r.stderr).strip().splitlines()[-2:]
    except subprocess.TimeoutExpired:
        return False, {'mamba': 'pip timeout', 'sec': round(time.time() - t)}
    try:
        import importlib
        importlib.invalidate_caches()
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        return True, {'mamba': 'installed', 'wheels': [cc, ms], 'sec': round(time.time() - t)}
    except Exception as e:
        return False, {'mamba': f'import failed: {repr(e)[:200]}', 'pipTail': tail, 'sec': round(time.time() - t)}
