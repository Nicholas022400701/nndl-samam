"""st-r1-env-01: (1) mamba-ssm/causal-conv1d install trial within a 20 min budget; (2) selective_scan CUDA vs torch equivalence;
(3) official TEST/test_image.py on TEST/test_images with x8/x4 ckpts, pure-torch path and (if available) mamba-ssm path, outputs compared."""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
T0 = time.time()
SLUG = 'st-r1-env-01'
OUT = '/kaggle/working'
RES = f'{OUT}/results'
def findIn(*names):
    for n in names:
        for d in range(1, 5):
            c = sorted(glob.glob('/kaggle/input/' + '*/' * d + n))
            if c:
                return c[0]
    raise SystemExit(f'not found under /kaggle/input: {names}; inputs: {os.listdir("/kaggle/input")}')
ASSETS = os.path.dirname(findIn('SaMam_patchsize_x8.ckpt'))
print('ASSETS', ASSETS, flush=True)
REPO = f'{OUT}/SaMam'
COMMIT = 'b0911ac655c208e8bcedff8d5a5c4e335c0f6577'
BUDGET = 1200
os.makedirs(RES, exist_ok=True)
log = {'slug': SLUG, 'startedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'commit': COMMIT, 'steps': {}}
def save():
    log['elapsedSec'] = round(time.time() - T0, 1)
    with open(f'{RES}/env_{SLUG}.json', 'w') as f:
        json.dump(log, f, indent=1)
def sh(cmd, timeout=None, env=None, cwd=None, tail=40):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
        rc, out = r.returncode, (r.stdout + '\n' + r.stderr)
    except subprocess.TimeoutExpired as e:
        rc, out = 'timeout', ((e.stdout or b'').decode('utf-8', 'replace') if isinstance(e.stdout, bytes) else (e.stdout or '')) + '\n' + ((e.stderr or b'').decode('utf-8', 'replace') if isinstance(e.stderr, bytes) else (e.stderr or ''))
    dt = round(time.time() - t0, 1)
    lines = out.strip().splitlines()
    print(f'$ {cmd[:120]}\n  rc={rc} {dt}s', flush=True)
    for ln in lines[-tail:]:
        print('  |', ln[:200], flush=True)
    return rc, dt, '\n'.join(lines[-tail:])
import torch
abi = torch._C._GLIBCXX_USE_CXX11_ABI
tv = '.'.join(torch.__version__.split('+')[0].split('.')[:2])
py = f'cp{sys.version_info.major}{sys.version_info.minor}'
log['env'] = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': sys.version.split()[0], 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'nGpu': torch.cuda.device_count(), 'cxx11abi': abi}
rc, dt, o = sh(f'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; nvcc --version | tail -1; which nvcc; gcc --version | head -1; nproc; free -g | head -2; {sys.executable} -m pip list 2>/dev/null | grep -i -E "^(torch|torchvision|triton|transformers|einops|pytorch-lightning|lightning|numpy|scipy) "')
log['env']['sysInfo'] = o
save()
rc, dt, o = sh(f'git clone -q https://github.com/Chernobyllight/SaMam {REPO} && cd {REPO} && git checkout -q {COMMIT} && git log -1 --format=%H')
log['steps']['clone'] = {'rc': rc, 'sec': dt, 'head': o.strip()[-40:]}
os.makedirs(f'{REPO}/LOSS/vgg_ckp', exist_ok=True)
shutil.copy(f'{ASSETS}/vgg_normalised.pth', f'{REPO}/LOSS/vgg_ckp/vgg_normalised.pth')
rc, dt, o = sh(f'{sys.executable} -m pip install -q pytorch-lightning einops 2>&1 | tail -3')
log['steps']['pipBase'] = {'rc': rc, 'sec': dt}
save()
tM = time.time()
attempts = []
def mambaOk():
    rc, dt, o = sh(f'{sys.executable} -c "import mamba_ssm, causal_conv1d; from mamba_ssm.ops.selective_scan_interface import selective_scan_fn; print(mamba_ssm.__version__, causal_conv1d.__version__)"', timeout=120)
    return rc == 0, o.strip().splitlines()[-1] if o.strip() else ''
ccUrl = f'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch{tv}cxx11abi{"TRUE" if abi else "FALSE"}-{py}-{py}-linux_x86_64.whl'
msUrl = f'https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1+cu12torch{tv}cxx11abi{"TRUE" if abi else "FALSE"}-{py}-{py}-linux_x86_64.whl'
rem = BUDGET - (time.time() - tM)
rc, dt, o = sh(f'{sys.executable} -m pip install -q "{ccUrl}" "{msUrl}" 2>&1 | tail -5', timeout=min(600, rem))
ok, ver = mambaOk()
attempts.append({'method': 'release wheel (torch-matched url)', 'urls': [ccUrl, msUrl], 'rc': rc, 'sec': dt, 'importOk': ok, 'version': ver, 'tail': o[-800:]})
if not ok:
    rem = BUDGET - (time.time() - tM)
    if rem > 60:
        env = dict(os.environ, MAX_JOBS='4')
        rc, dt, o = sh(f'{sys.executable} -m pip install -q --no-build-isolation causal-conv1d mamba-ssm 2>&1 | tail -15', timeout=rem, env=env)
        ok, ver = mambaOk()
        attempts.append({'method': 'pip sdist (auto wheel download or source build), --no-build-isolation', 'rc': rc, 'sec': dt, 'importOk': ok, 'version': ver, 'tail': o[-1500:]})
log['mamba'] = {'ok': ok, 'version': ver, 'totalSec': round(time.time() - tM, 1), 'attempts': attempts}
print('MAMBA OK' if ok else 'MAMBA FAILED', ver, flush=True)
save()
sys.path.insert(0, REPO)
if ok:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as ssCuda
    from ARCHI.selective_scan_torch import selective_scan_fn as ssTorch
    torch.manual_seed(0)
    Bn, K, C, N, L = 1, 4, 512, 16, 1024
    u = torch.randn(Bn, K * C, L, device='cuda')
    delta = torch.randn(Bn, K * C, L, device='cuda') * 0.5
    A = -torch.exp(torch.randn(K * C, N, device='cuda'))
    Bm = torch.randn(Bn, K, N, L, device='cuda')
    Cm = torch.randn(Bn, K, N, L, device='cuda')
    D = torch.randn(K * C, device='cuda')
    db = torch.randn(K * C, device='cuda')
    with torch.no_grad():
        y1 = ssCuda(u, delta, A, Bm, Cm, D, z=None, delta_bias=db, delta_softplus=True, return_last_state=False)
        y2 = ssTorch(u, delta, A, Bm, Cm, D, delta_bias=db, delta_softplus=True)
        torch.cuda.synchronize()
        d = (y1 - y2).abs()
        log['scanEquiv'] = {'shape': list(y1.shape), 'maxAbs': d.max().item(), 'meanAbs': d.mean().item(), 'refAbsMean': y2.abs().mean().item()}
        for name, fn, kw in (('cuda', ssCuda, dict(z=None, return_last_state=False)), ('torch', ssTorch, {})):
            for _ in range(2):
                fn(u, delta, A, Bm, Cm, D, delta_bias=db, delta_softplus=True, **kw)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                fn(u, delta, A, Bm, Cm, D, delta_bias=db, delta_softplus=True, **kw)
            torch.cuda.synchronize()
            log['scanEquiv'][f'{name}MsPerCall_L{L}'] = round((time.perf_counter() - t0) / 5 * 1000, 2)
    print('scanEquiv', log['scanEquiv'], flush=True)
    save()
from PIL import Image
srcC = f'{REPO}/TEST/test_images/content'
srcS = f'{REPO}/TEST/test_images/style'
cdir = f'{OUT}/content_prep'
os.makedirs(cdir, exist_ok=True)
prep = {}
for p in sorted(glob.glob(f'{srcC}/*')):
    im = Image.open(p).convert('RGB')
    w, h = im.size
    if max(w, h) > 800:
        s = 512 / max(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
        prep[os.path.basename(p)] = {'orig': [w, h], 'resized': list(im.size)}
    else:
        prep[os.path.basename(p)] = {'orig': [w, h]}
    im.save(f'{cdir}/{os.path.basename(p)}')
log['contentPrep'] = prep
save()
def runOfficial(patch, mamba):
    tag = f'x{patch}_{"mamba" if mamba else "torch"}'
    ck = f'{ASSETS}/SaMam_patchsize_x{patch}.ckpt'
    runs = {}
    for p in sorted(glob.glob(f'{cdir}/*')):
        name = os.path.splitext(os.path.basename(p))[0]
        one = f'{OUT}/one/{name}'
        os.makedirs(one, exist_ok=True)
        shutil.copy(p, one)
        od = f'{OUT}/official/{tag}/{name}'
        cmd = f'{sys.executable} test_image.py --content-dir {one}/ --style-dir {srcS}/ --output-dir {od} --model_ckpt {ck} --patch-size {patch} --mamba-from-trion {1 if mamba else 0}'
        rc, dt, o = sh(cmd, timeout=1500, cwd=f'{REPO}/TEST', tail=6)
        runs[name] = {'rc': rc, 'sec': dt, 'nOut': len(glob.glob(f'{od}/*.png')), 'err': '' if rc == 0 else o[-600:]}
        save()
    return tag, runs
log['official'] = {}
for patch in (8, 4):
    tag, runs = runOfficial(patch, False)
    log['official'][tag] = runs
    if ok:
        tag, runs = runOfficial(patch, True)
        log['official'][tag] = runs
save()
if ok:
    import numpy as np
    cmp = {}
    for patch in (8, 4):
        rows = []
        for p in sorted(glob.glob(f'{OUT}/official/x{patch}_torch/*/*.png')):
            q = p.replace(f'x{patch}_torch', f'x{patch}_mamba')
            if not os.path.exists(q):
                continue
            a = np.asarray(Image.open(p)).astype(np.float32) / 255
            b = np.asarray(Image.open(q)).astype(np.float32) / 255
            if a.shape != b.shape:
                rows.append({'file': p.split('/official/')[1], 'shapeMismatch': [a.shape, b.shape]})
                continue
            mse = float(((a - b) ** 2).mean())
            rows.append({'file': p.split('/official/')[1], 'maxAbs': float(np.abs(a - b).max()), 'meanAbs': float(np.abs(a - b).mean()), 'psnr': float(10 * np.log10(1 / mse)) if mse > 0 else float('inf')})
        cmp[f'x{patch}'] = rows
    log['torchVsMamba'] = cmp
    save()
sh(f'rm -rf {OUT}/one {REPO}/.git; du -sh {OUT}/official')
log['finishedAt'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
save()
print('DONE', json.dumps({k: log[k] for k in ('env', 'mamba', 'elapsedSec') if k in log})[:2000], flush=True)
