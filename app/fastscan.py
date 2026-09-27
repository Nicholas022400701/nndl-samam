"""纯 torch 选择性扫描的分块闭式实现（推理加速 + 显存有界），与上游 ARCHI/selective_scan_torch.py 数学等价。
上游实现把 exp(Δ·A) 与 Δ·B·u 整体物化成 (B, K·C, L, N)，再用 Python 循环 L 步；L=65536（2048² 输入、patch 8）时两张量各 8.6 GB，T4 直接 OOM，
且 L 步串行每步只做几个小核，GPU 大部分时间在等核启动。
这里把序列切成长度 T 的块：块内 x_t = exp(S_t)·x_0 + Σ_{s≤t} exp(S_t − S_s)·(Δ_s B_s u_s)，S_t = Σ_{r≤t} Δ_r A（块内前缀和，A<0 故指数 ≤ 0 不会上溢），
用一个 (T×T) 下三角矩阵乘法一次算完块内所有 x_t，块间只传递末状态 x_T。块数 L/T 次矩阵乘代替 L 次小核循环。
用法：import fastscan; fastscan.patch()  # 必须在构造 SaMam 之前调用；之后 mamba_from_trion=0 的模型全部走这里。
patch() 会把 ARCHI.selective_scan_torch.selective_scan_fn 换掉（上游 SS2D 在 __init__ 里 from ... import，取的是模块属性），不改上游文件。
"""
import torch
def selective_scan_chunked(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True, oflex=True, chunk=64, *args, **kwargs):
    dtype_in = u.dtype
    Batch, K, N, L = B.shape
    KCdim = u.shape[1]
    Cdim = KCdim // K
    if delta_bias is not None:
        delta = delta + delta_bias[..., None]
    if delta_softplus:
        delta = torch.nn.functional.softplus(delta)
    u, delta, A, B, C = u.float(), delta.float(), A.float(), B.float(), C.float()
    B = B.view(Batch, K, 1, N, L).expand(Batch, K, Cdim, N, L).reshape(Batch, KCdim, N, L)
    C = C.view(Batch, K, 1, N, L).expand(Batch, K, Cdim, N, L).reshape(Batch, KCdim, N, L)
    x = u.new_zeros(Batch, KCdim, N)
    ys = []
    for l0 in range(0, L, chunk):
        l1 = min(L, l0 + chunk)
        T = l1 - l0
        d = delta[:, :, l0:l1]
        dA = d.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(2)
        S = torch.cumsum(dA, dim=2)
        dBu = (d * u[:, :, l0:l1]).unsqueeze(-1) * B[:, :, :, l0:l1].permute(0, 1, 3, 2)
        St = S.permute(0, 1, 3, 2)
        M = St.unsqueeze(-1) - St.unsqueeze(-2)
        M.clamp_(max=0.0).exp_()
        M.mul_(torch.ones(T, T, device=u.device, dtype=u.dtype).tril().view(1, 1, 1, T, T))
        xs = torch.matmul(M, dBu.permute(0, 1, 3, 2).unsqueeze(-1)).squeeze(-1)
        del M
        xs = xs + torch.exp(St) * x.unsqueeze(-1)
        ys.append((xs * C[:, :, :, l0:l1]).sum(2))
        x = xs[..., -1]
    y = torch.cat(ys, dim=2)
    out = y if D is None else y + u * D.unsqueeze(-1)
    return out if oflex else out.to(dtype=dtype_in)
def patch(chunk=64):
    import functools
    import ARCHI.selective_scan_torch as st
    st.selective_scan_fn = functools.partial(selective_scan_chunked, chunk=chunk)
    return st.selective_scan_fn
