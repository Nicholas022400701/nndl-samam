"""RAFT 光流、反向 warp、遮挡掩码与 warping error。
定义（写进论文时照抄）：
  设相邻帧 I_{t-1}, I_t（[0,1] RGB，尺寸 H×W 且为 8 的倍数）。用 torchvision RAFT-Large（C_T_SKHT_V2 权重，12 次迭代）估计
  前向光流 F_f = flow(I_{t-1}→I_t) 与后向光流 F_b = flow(I_t→I_{t-1})。
  warp：W_t(X)(p) = X(p + F_b(p))，双线性采样，越界取 0；把上一帧的任何图 X（原帧或风格化结果）对齐到当前帧 t 的像素网格。
  掩码 M_t ∈ {0,1}^{H×W}，按 Ruder et al. 2016（沿 Sundaram et al. 2010）两条准则，任一成立则 M_t(p)=0：
    (1) 前后向不一致（遮挡/去遮挡）：|F_b(p) + F_f(p + F_b(p))|² > 0.01·(|F_b(p)|² + |F_f(p + F_b(p))|²) + 0.5
    (2) 运动边界：|∇u|² + |∇v|² > 0.01·|F_b(p)|² + 0.002，(u,v)=F_b，梯度用中心差分（像素单位）
    另外 p + F_b(p) 落在图外的像素也置 0。
  warping error：E_t = Σ_p M_t(p)·||O_t(p) − W_t(O_{t-1})(p)||²₂ / (3·Σ_p M_t(p))，即非遮挡像素上 RGB 平方差的均值（[0,1] 值域）。
  报告时对每段的 t=1..T-1 取平均，再对段/风格取平均；同时给原始输入帧的 E_t 作为下限参考（含光流误差本身）。
  与 Ruder 2016 的差别：Ruder 的 L_temporal 用同样的 warp 与掩码，但按全部像素数 D 归一化（掩掉的位置计 0），我们按掩码内像素数归一化（同 Lai et al. 2018 的 E_warp）；
  Ruder 用 DeepFlow，我们用 RAFT。与 ReCoNet 2018 的差别：ReCoNet 评测用 MPI Sintel 的真值光流与遮挡掩码，我们在 DAVIS 上没有真值，用估计光流，
  所以把输入帧自身的 E_t 一并报出作为光流误差参考。
"""
import torch
import torch.nn.functional as F
def buildRaft(weightPath, device):
    from torchvision.models.optical_flow import raft_large
    net = raft_large(weights=None, progress=False)
    net.load_state_dict(torch.load(weightPath, map_location='cpu'))
    return net.to(device).eval()
@torch.no_grad()
def flow(raft, a, b, iters=12):
    """a,b: [1,3,H,W] in [0,1] -> flow a→b [1,2,H,W]（像素单位，通道 0 为 x 方向 dx，通道 1 为 y 方向 dy）。"""
    return raft(a * 2 - 1, b * 2 - 1, num_flow_updates=iters)[-1]
def _grid(fl):
    B, _, H, W = fl.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=fl.device, dtype=fl.dtype), torch.arange(W, device=fl.device, dtype=fl.dtype), indexing='ij')
    x = xs[None] + fl[:, 0]
    y = ys[None] + fl[:, 1]
    gx = 2 * x / max(W - 1, 1) - 1
    gy = 2 * y / max(H - 1, 1) - 1
    inside = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    return torch.stack([gx, gy], -1), inside[:, None]
def warp(x, flBack):
    """x: 上一帧的图/特征 [B,C,H,W]；flBack: 当前帧→上一帧的光流 [B,2,H,W]。返回对齐到当前帧的 x。"""
    g, _ = _grid(flBack)
    return F.grid_sample(x, g, mode='bilinear', padding_mode='zeros', align_corners=True)
def occlusionMask(flFwd, flBack):
    """flFwd: t-1→t；flBack: t→t-1。返回 [B,1,H,W] 的 {0,1} 掩码，1 = 可比较像素。"""
    g, inside = _grid(flBack)
    fwdAt = F.grid_sample(flFwd, g, mode='bilinear', padding_mode='zeros', align_corners=True)
    sq = lambda v: (v ** 2).sum(1, keepdim=True)
    disocc = sq(flBack + fwdAt) > 0.01 * (sq(flBack) + sq(fwdAt)) + 0.5
    u, v = flBack[:, 0:1], flBack[:, 1:2]
    du = torch.zeros_like(u); dv = torch.zeros_like(v)
    du[..., 1:-1] = (u[..., 2:] - u[..., :-2]) / 2
    dv[..., 1:-1, :] = (v[..., 2:, :] - v[..., :-2, :]) / 2
    duy = torch.zeros_like(u); dvx = torch.zeros_like(v)
    duy[..., 1:-1, :] = (u[..., 2:, :] - u[..., :-2, :]) / 2
    dvx[..., 1:-1] = (v[..., 2:] - v[..., :-2]) / 2
    grad = du ** 2 + duy ** 2 + dv ** 2 + dvx ** 2
    boundary = grad > 0.01 * sq(flBack) + 0.002
    return ((~disocc) & (~boundary) & inside).float()
def warpError(cur, prevWarped, mask):
    """非遮挡像素上的 RGB 平方差均值；返回 python float。mask 全 0 时返回 nan。"""
    m = mask.sum()
    if m.item() == 0:
        return float('nan')
    return (((cur - prevWarped) ** 2) * mask).sum().item() / (3 * m.item())
def downFlow(flBack, factor):
    """把像素单位的光流缩到 1/factor 分辩率（双线性，数值同除 factor），给特征级 warp 用。"""
    B, _, H, W = flBack.shape
    return F.interpolate(flBack, size=(H // factor, W // factor), mode='bilinear', align_corners=False) / factor
def downMask(mask, factor):
    """掩码按块平均后取 ≥0.5 为 1。"""
    return (F.avg_pool2d(mask, factor) >= 0.5).float()
