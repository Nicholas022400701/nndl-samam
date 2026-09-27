"""pytest：metrics.py 与上游 LOSS/losses.py 数值一致；CFSD/FID/LPIPS/SSIM 冒烟。运行：cd common && ../.venv/bin/python -m pytest -q test_metrics.py"""
import os
import shutil
import sys
import torch
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(root, 'upstream', 'SaMam'))
from metrics import VggFeat, vggMetrics, loadSq, Lpips, ssim, Cfsd
assets = os.path.join(here, 'assets')
vggPath = os.path.join(assets, 'vgg_normalised.pth')
def pair(res=96):
    c = loadSq(os.path.join(assets, 'eval_content', '000000000139.jpg'), res)
    s = loadSq(os.path.join(assets, 'eval_styles', 'gustav-klimt_pine-forest-ii.jpg'), res)
    return c, s, (0.7 * c + 0.3 * s).clamp(0, 1)
def test_matches_upstream_loss():
    dst = os.path.join(root, 'upstream', 'SaMam', 'LOSS', 'vgg_ckp', 'vgg_normalised.pth')
    if not os.path.exists(dst):
        shutil.copy(vggPath, dst)
    from LOSS.losses import Integration_loss
    up = Integration_loss().eval()
    vgg = VggFeat(vggPath)
    c, s, o = pair()
    with torch.no_grad():
        lc, ls, _, _ = up(o, c, s, c, s)
        m = vggMetrics(vgg, o, c, s)
    assert abs(lc.item() - m['contentUp']) < 1e-5 * max(1, lc.item())
    assert abs(ls.item() - m['styleUp']) < 1e-5 * max(1, ls.item())
    assert abs(sum(m['styleLayers'][:4]) - m['style14']) < 1e-6
def test_identity_is_zero():
    vgg = VggFeat(vggPath)
    c, s, _ = pair()
    with torch.no_grad():
        m = vggMetrics(vgg, c, c, s)
    assert m['contentUp'] < 1e-8 and m['content41'] < 1e-8
    assert ssim(c, c) > 0.999
    assert Lpips('cpu')(c, c) < 1e-6
def test_cfsd_zero_for_identity_and_positive_otherwise():
    cf = Cfsd('cpu')
    c, s, o = pair()
    assert cf(c, c) < 1e-6
    assert cf(o, c) > 0
