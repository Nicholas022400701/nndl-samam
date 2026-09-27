"""消融变体开关（不改 upstream）：raster / noloe / plainin 以猴子补丁或模块替换实现；patch 4 与去恒等损失是 train_short.py 的参数。
applyPre(variant) 在构造模型前调用；applyPost(variant, model) 在构造后调用。"""
import torch.nn as nn
def rasterOrder(h, w):
    """(a) zigzag(蛇形，行末折返) → 普通光栅：4 方向 = 行主序正/反、列主序正/反（即 VMamba cross-scan）。返回结构与 archi_utils.get_permute_order 相同。"""
    L = h * w
    o1 = list(range(L))
    o2 = o1[::-1]
    o3 = [i * w + j for j in range(w) for i in range(h)]
    o4 = o3[::-1]
    def inv(o):
        r = [0] * L
        for k, idx in enumerate(o):
            r[idx] = k
        return tuple(r)
    d = tuple([0] * L)
    return (tuple(o1), tuple(o2), tuple(o3), tuple(o4)), (inv(o1), inv(o2), inv(o3), inv(o4)), (d, d, d, d)
class PlainIN(nn.Module):
    """(c) SAIN(SRAdaIN: IN 后乘/加由风格向量生成的 gamma/beta) → 普通 IN(affine 可学，忽略风格向量)。"""
    def __init__(self, c):
        super().__init__()
        self.inn = nn.InstanceNorm2d(c, affine=True)
    def forward(self, x, representation=None):
        return self.inn(x)
def applyPre(variant):
    if variant == 'raster':
        import ARCHI.SS2D_Encoder as enc
        import ARCHI.SAVSSM.SS2D_Decoder as dec
        enc.get_permute_order = rasterOrder
        dec.get_permute_order = rasterOrder
def applyPost(variant, model):
    n = 0
    if variant == 'noloe':
        from ARCHI.LoE import LoE
        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, LoE):
                    setattr(parent, name, nn.Identity())
                    n += 1
    elif variant == 'plainin':
        from ARCHI.SAVSSM.common.SAIN import SRAdaIN
        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, SRAdaIN):
                    setattr(parent, name, PlainIN(child.inns.num_features))
                    n += 1
    return n
