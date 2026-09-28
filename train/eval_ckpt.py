"""eval_ckpt.py — 独立评测 kernel 主体（st-r2-eval-01 等）：载入短程训练 ckpt（优先 model_only.pt，退路 Lightning last.ckpt），显式 .cuda()，
在 R1 评测集（20 内容 × 40 风格 = 800 对）上按分辩率风格化并调 A 的 metrics.py（LPIPS/FID/ArtFID/CFSD/内容/风格损失），
每个分辩率完成即落盘（results/metrics_<tag>_r<res>.json + results/eval_report.json），硬时间预算 --max-seconds（循环内检查，metrics 子进程带 timeout）。
教训（st-r2-train-01）：trainer.fit() 结束后 Lightning 把模型搬回 CPU，train_short.py 的评测在 CPU 纯 torch 扫描上跑（~16 s/张），在 kernel 超时前只出了部分图。"""
import argparse, glob, json, os, subprocess, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('--upstream', required=True)
ap.add_argument('--vgg', required=True)
ap.add_argument('--ckpt', default='model_only.pt', help='文件名（在 /kaggle/input 下找）或路径；找不到退路 last.ckpt。两种格式都行：model_only.pt（state_dict 键 model.*）或 Lightning last.ckpt（多 loss_func.* 键，过滤掉）')
ap.add_argument('--out', required=True)
ap.add_argument('--eval-list', required=True)
ap.add_argument('--eval-res', default='512,256', help='先跑的先落盘；论文主分辩率 512 放前面')
ap.add_argument('--eval-nstyles', type=int, default=0, help='0=全部 40 个风格')
ap.add_argument('--eval-content-dir', default=None)
ap.add_argument('--eval-style-dir', default=None)
ap.add_argument('--metrics-py', default=None)
ap.add_argument('--art-inception', default='art_inception.pth')
ap.add_argument('--max-seconds', type=float, default=2700)
ap.add_argument('--metrics-timeout', type=float, default=1200)
ap.add_argument('--reserve', type=float, default=150, help='风格化循环内剩余时间低于此值就中止（留给落盘）')
ap.add_argument('--mamba', type=int, default=2, help='2: 本方批量前向 + mamba-ssm CUDA scan；0: 纯 torch（慢，仅测试）')
ap.add_argument('--tag', default='short')
ap.add_argument('--grid', type=int, default=6, help='样例网格取前 N 个内容 × 前 N 个风格（256）')
ap.add_argument('--device', default=None)
a = ap.parse_args()
T0 = time.time()
left = lambda: a.max_seconds - (time.time() - T0)
sys.path.insert(0, a.upstream)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torchvision import transforms
from torchvision.utils import save_image
import samam_ext, ablate
outDir, resDir, smpDir = a.out, os.path.join(a.out, 'results'), os.path.join(a.out, 'samples')
for d in (resDir, smpDir):
    os.makedirs(d, exist_ok=True)
dev = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
report = {'config': vars(a), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'device': dev, 'stages': {}, 'status': 'running'}
def dump():
    report['elapsedSec'] = round(time.time() - T0, 1)
    with open(os.path.join(resDir, 'eval_report.json'), 'w') as f:
        json.dump(report, f, indent=1)
dump()
# ---- 输入挂载诊断（st-r2-eval-01 教训：kernel_sources 指向的 st-r2-train-01 版本是 CANCEL 态，Kaggle 没有挂载它的输出，ckpt "not found"；改为把 ckpt 做成 dataset 挂载）
if os.path.isdir('/kaggle/input'):
    ents = sorted(glob.glob('/kaggle/input/*') + glob.glob('/kaggle/input/*/*') + glob.glob('/kaggle/input/*/*/*'))
    ents = [e for e in ents if not any(seg in e for seg in ('/coco2017/', '/wikiart/'))]
    print('input mounts', len(ents), ents[:60], flush=True)
    report['inputMounts'] = ents[:60]
# ---- ckpt
def findCkpt(name):
    if os.path.isfile(name):
        return name
    fast = samam_ext.findInput(name)  # 先按固定层级找（/kaggle/input/notebooks/<u>/<slug>/ckpt/x），避免递归遍历整个 /kaggle/input（coco+wikiart 20 万文件）
    if fast:
        return fast
    hits = sorted(glob.glob(f'/kaggle/input/**/{os.path.basename(name)}', recursive=True))
    if not hits and os.path.basename(name) != 'last.ckpt':
        hits = sorted(glob.glob('/kaggle/input/**/last.ckpt', recursive=True))
    if len(hits) > 1:
        def step(p):
            try:
                return int(torch.load(p, map_location='cpu', weights_only=False).get('global_step', -1))
            except Exception:
                return -1
        hits.sort(key=step)
    return hits[-1] if hits else None
ckPath = findCkpt(a.ckpt)
assert ckPath, f'ckpt not found: {a.ckpt}'
ck = torch.load(ckPath, map_location='cpu', weights_only=False)
hp = dict(ck.get('hyper_parameters', {}))
sd = {k[6:]: v for k, v in ck['state_dict'].items() if k.startswith('model.')}
gstep = ck.get('global_step', None)
report.update({'ckpt': ckPath, 'globalStep': gstep, 'hyperParameters': {k: v for k, v in hp.items() if isinstance(v, (int, float, str, bool))}})
print('ckpt', ckPath, 'step', gstep, 'keys', len(sd), flush=True)
# ---- model (与 train_short.py 同一条路径：samam_ext.install + 批量 scan；mamba 2 时 CUDA 上走 scanCuda)
mambaInfo = {}
if a.mamba and dev == 'cuda':
    ok, mambaInfo = samam_ext.tryMamba()
    print('mamba', ok, mambaInfo, flush=True)
    a.mamba = a.mamba if ok else 0
else:
    a.mamba = 0
samam_ext.install(checkpoint=False)
samam_ext.setMambaScan(a.mamba == 2)
variant = hp.get('variant', 'base')
ablate.applyPre(variant)
from MODEL.SaMam_model import SaMam
from TRAIN.lightning_module.dataset import load
mk = {k: hp.get(k, d) for k, d in dict(nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2., compress_ratio=8, squeeze_factor=8).items()}
mk['mamba_from_trion'] = 0
net = SaMam(**mk)
for m in net.modules():
    if hasattr(m, 'selective_scan'):
        m.selective_scan = samam_ext.selectiveScan
nRep = ablate.applyPost(variant, net)
missing, unexpected = net.load_state_dict(sd, strict=False)
report.update({'model': mk, 'variant': variant, 'nReplaced': nRep, 'missingKeys': list(missing)[:20], 'unexpectedKeys': list(unexpected)[:20], 'paramsM': round(sum(p.numel() for p in net.parameters()) / 1e6, 3), 'mamba': a.mamba, 'mambaInfo': mambaInfo})
assert not missing, f'missing keys: {list(missing)[:5]}'
net = net.to(dev).eval()
del ck, sd
print('model on', dev, 'params', report['paramsM'], 'M', flush=True)
dump()
# ---- eval set
def findDir(cands, pattern):
    for c in cands:
        if os.path.isdir(c):
            return c
    hits = sorted(glob.glob(pattern, recursive=True))
    return hits[0] if hits else None
ev = json.load(open(a.eval_list))
cDir = a.eval_content_dir or findDir(['/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/val2017', '/kaggle/input/coco-2017-dataset/coco2017/val2017'], '/kaggle/input/**/coco2017/val2017')
sDir = a.eval_style_dir or findDir(['/kaggle/input/datasets/steubk/wikiart', '/kaggle/input/wikiart'], '/kaggle/input/**/Abstract_Expressionism')
if sDir and os.path.basename(sDir) == 'Abstract_Expressionism':
    sDir = os.path.dirname(sDir)
a.vgg = samam_ext.findInput(a.vgg)
artInc = samam_ext.findInput(a.art_inception) if a.art_inception else None
report.update({'contentDir': cDir, 'styleDir': sDir, 'vgg': a.vgg, 'artInception': artInc})
print('eval dirs', cDir, sDir, 'vgg', a.vgg, 'artInception', artInc, flush=True)
assert cDir and sDir, 'eval dirs not found'
def pathOf(d, rel):
    p = os.path.join(d, rel)
    if os.path.exists(p):
        return p
    hits = glob.glob(os.path.join(d, os.path.splitext(os.path.basename(rel))[0] + '.*')) or glob.glob(os.path.join(d, '*', os.path.splitext(os.path.basename(rel))[0] + '.*'))
    return hits[0] if hits else None
def loadSq(path, res):
    return transforms.Compose([transforms.Resize(res), transforms.CenterCrop(res), transforms.ToTensor()])(load(path)).unsqueeze(0)
conts = [(os.path.splitext(os.path.basename(f))[0], pathOf(cDir, f)) for f in ev['content']['files']]
stys = [(os.path.splitext(os.path.basename(f))[0], pathOf(sDir, f)) for f in ev['style']['files'][:a.eval_nstyles or None]]
report['missingContent'] = [s for s, p in conts if not p]
report['missingStyle'] = [s for s, p in stys if not p]
conts, stys = [x for x in conts if x[1]], [x for x in stys if x[1]]
print('pairs', len(conts), 'x', len(stys), 'missing', report['missingContent'], report['missingStyle'], flush=True)
# ---- stages
for res in [int(x) for x in a.eval_res.split(',')]:
    tag = f'{a.tag}_r{res}'
    st = {'res': res, 'nContent': len(conts), 'nStyles': len(stys), 'n': 0, 'partial': False}
    report['stages'][tag] = st
    if left() < a.reserve + 60:
        st['skipped'] = 'out of time'
        dump()
        continue
    od = os.path.join(outDir, 'eval', tag)
    os.makedirs(od, exist_ok=True)
    t = time.time()
    sCache = {}
    grid = []
    try:
      with torch.no_grad():
          for ci, (cs, cp) in enumerate(conts):
              c = loadSq(cp, res).to(dev)
              for si, (ss, sp) in enumerate(stys):
                  if left() < a.reserve:
                      st['partial'] = True
                      break
                  if ss not in sCache:
                      sCache[ss] = loadSq(sp, res).to(dev)
                  o = net(c, sCache[ss]).clamp(0, 1)
                  save_image(o.cpu(), os.path.join(od, f'{cs}__{ss}.png'))
                  st['n'] += 1
                  if res <= 256 and ci < a.grid and si < a.grid:
                      grid.append(torch.cat([c, sCache[ss], o], 0).cpu())
              if st['partial']:
                  break
              if (ci + 1) % 5 == 0:
                  print(f'  {tag} {ci + 1}/{len(conts)} contents, {st["n"]} pairs, {time.time() - t:.0f}s, left {left():.0f}s', flush=True)
    except Exception as e:  # 单个分辩率出错不影响其余分辩率与落盘
        st['error'] = repr(e)[:500]
        report['status'] = 'error'
        print('stage error', tag, st['error'], flush=True)
    st['stylizeSec'] = round(time.time() - t, 1)
    st['secPerPair'] = round(st['stylizeSec'] / max(1, st['n']), 4)
    st['peakMemGB'] = round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev == 'cuda' else None
    if grid:
        save_image(torch.cat(grid, 0), os.path.join(smpDir, f'eval_grid_{tag}.jpg'), nrow=3 * a.grid, padding=2)
    print('stylized', tag, st, flush=True)
    dump()
    if a.metrics_py and os.path.isfile(a.metrics_py) and st['n']:
        to = max(60, min(a.metrics_timeout, left() - 30))
        cmd = [sys.executable, a.metrics_py, '--outDir', od, '--contentDir', cDir, '--styleDir', sDir, '--vgg', a.vgg, '--res', str(res), '--save', os.path.join(resDir, f'metrics_{tag}.json'), '--list', a.eval_list] + (['--artInception', artInc] if artInc else [])
        t = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=to)
            st['metricsRc'] = r.returncode
            lines = (r.stdout + r.stderr).strip().splitlines()
            st['metricsTail'] = lines[-3:]
            try:
                st['metrics'] = json.loads(lines[-1])
            except Exception:
                pass
        except subprocess.TimeoutExpired:
            st['metricsRc'] = 'timeout'
        st['metricsSec'] = round(time.time() - t, 1)
        print('metrics', tag, st.get('metricsRc'), st.get('metricsTail'), flush=True)
        dump()
if report['status'] == 'running':
    report['status'] = 'done'
dump()
print('done', json.dumps({k: {kk: v.get(kk) for kk in ('n', 'partial', 'stylizeSec', 'secPerPair', 'metricsRc', 'metrics')} for k, v in report['stages'].items()}), flush=True)
