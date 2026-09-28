"""SaMam 短程训练（agent B）。基于上游 LightningModel 子类，不改 upstream。
python train_short.py --upstream <SaMam根> --vgg <vgg_normalised.pth> --data-tar <data512.tar> --out <dir> --iterations N --batch-size 4 [--variant base|raster|noloe|plainin] [--patch-size 8] [--identity 1] [--checkpoint last.ckpt] [--max-seconds S]
输出: <out>/ckpt/last.ckpt(每 ckpt-every 步覆盖) + step_XXXXXX.ckpt(每 milestone-every 步) ; <out>/results/losses.json(每步 4 项损失) ; <out>/results/run.json ; <out>/samples/step_XXXXXX.jpg(固定 5 对)。"""
import argparse, glob, json, os, sys, tarfile, time
ap = argparse.ArgumentParser()
ap.add_argument('--upstream', required=True)
ap.add_argument('--vgg', required=True)
ap.add_argument('--data-tar', default=None)
ap.add_argument('--content-dir', default=None)
ap.add_argument('--style-dir', default=None)
ap.add_argument('--extract-dir', default='/kaggle/tmp/data512')
ap.add_argument('--out', required=True)
ap.add_argument('--iterations', type=int, default=10000)
ap.add_argument('--batch-size', type=int, default=4)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--num-workers', type=int, default=3)
ap.add_argument('--ckpt-every', type=int, default=500)
ap.add_argument('--milestone-every', type=int, default=2000)
ap.add_argument('--sample-every', type=int, default=1000)
ap.add_argument('--max-seconds', type=float, default=8 * 3600)
ap.add_argument('--checkpoint', default=None)
ap.add_argument('--auto-resume', type=int, default=0, help='1: 未给 --checkpoint 时在 /kaggle/input 下找上一版本(同 slug 失败后由 kag-sched 生成的 <slug>-r1 会把旧输出挂进来)的 ckpt/last.ckpt，取 global_step 最大者续训，并接上其 results/losses.json')
ap.add_argument('--prev-results', default=None, help='续训时上一段的 results 目录（接上 losses.json）')
ap.add_argument('--variant', default='base', choices=['base', 'raster', 'noloe', 'plainin'])
ap.add_argument('--patch-size', type=int, default=8)
ap.add_argument('--identity', type=int, default=1)
ap.add_argument('--identity-off-step', type=int, default=0, help='>0: global_step < N 时 identity 开（λ1/λ2 照常），从第 N+1 步（global_step>=N）起关（两项恒为 0）；(e′) 用 500。0 = 不切换')
ap.add_argument('--style-weight', type=float, default=7.0)
ap.add_argument('--content-weight', type=float, default=7.0)
ap.add_argument('--lambda1', type=float, default=70.0)
ap.add_argument('--lambda2', type=float, default=1.0)
ap.add_argument('--embed-dim', type=int, default=256)
ap.add_argument('--d-state', type=int, default=16)
ap.add_argument('--no-ckpt-grad', action='store_true', help='关闭 SS2D 梯度检查点')
ap.add_argument('--tiny', action='store_true', help='CPU 冒烟：小模型小图')
ap.add_argument('--crop', type=int, default=256)
ap.add_argument('--mamba', type=int, default=0, help='0: 纯 torch 批量路径；1: mamba-ssm CUDA scan + 上游逐样本前向；2: 本方批量前向 + mamba-ssm CUDA scan（samam_ext.scanCuda）。1/2 装 wheel 失败都回退 0')
ap.add_argument('--eval-list', default=None, help="A 的 results/r1/eval_list.json：{'content':{'files':[...]},'style':{'files':[...]}}")
ap.add_argument('--eval-res', default='256,512')
ap.add_argument('--eval-nstyles512', type=int, default=4)
ap.add_argument('--eval-content-dir', default=None)
ap.add_argument('--eval-style-dir', default=None)
ap.add_argument('--metrics-py', default=None)
ap.add_argument('--art-inception', default='art_inception.pth', help='ArtFID Inception 权重（在 /kaggle/input 下找；找不到就不算 FID/ArtFID）')
a = ap.parse_args()
sys.path.insert(0, a.upstream)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
import samam_ext, ablate
from TRAIN.lightning_module.lightningmodel import LightningModel
from TRAIN.lightning_module.dataset import EndlessDataset, StylizationDataset, files_in, style_transforms, content_transforms, load
T0 = time.time()
a.vgg = samam_ext.findInput(a.vgg)
if a.data_tar:
    a.data_tar = samam_ext.findInput(a.data_tar)
    os.makedirs(a.extract_dir, exist_ok=True)
    if not os.path.isdir(os.path.join(a.extract_dir, 'content')):
        with tarfile.open(a.data_tar) as tar:
            tar.extractall(a.extract_dir)
    a.content_dir, a.style_dir = os.path.join(a.extract_dir, 'content'), os.path.join(a.extract_dir, 'style')
outDir, ckDir, resDir, smpDir = a.out, os.path.join(a.out, 'ckpt'), os.path.join(a.out, 'results'), os.path.join(a.out, 'samples')
for d in (ckDir, resDir, smpDir):
    os.makedirs(d, exist_ok=True)
pl.seed_everything(a.seed, workers=True)
torch.backends.cudnn.benchmark = True
mambaInfo = {}
if a.mamba:
    ok, mambaInfo = samam_ext.tryMamba()
    print('mamba', ok, mambaInfo, flush=True)
    a.mamba = a.mamba if ok else 0
if a.mamba != 1:
    samam_ext.install(checkpoint=not a.no_ckpt_grad)
    samam_ext.setMambaScan(a.mamba == 2)
ablate.applyPre(a.variant)
class ShortModel(LightningModel):
    def __init__(self, identity=1, variant='base', **kw):
        super().__init__(**kw)
        self.save_hyperparameters()
        self.identity = identity
        if a.mamba != 1:
            for m in self.model.modules():
                if hasattr(m, 'selective_scan'):
                    m.selective_scan = samam_ext.selectiveScan
        self.nReplaced = ablate.applyPost(variant, self.model)
        self.hist = []
    def shared_step(self, batch, step):
        c, s = batch['content'], batch['style']
        if a.mamba == 1:
            one = lambda x, y: torch.cat([self.model(x[i:i + 1], y[i:i + 1]) for i in range(len(x))])
        else:
            one = self.model
        Ics = one(c, s)
        useId = bool(self.identity) and (a.identity_off_step <= 0 or self.global_step < a.identity_off_step)
        Icc, Iss = (one(c, c), one(s, s)) if useId else (None, None)
        lc, ls, l1, l2 = samam_ext.lossTerms(self.loss_func, Ics, c, s, Icc, Iss)
        lc, ls, l1, l2 = self.content_weight * lc, self.style_weight * ls, self.lambda1 * l1, self.lambda2 * l2
        loss = lc + ls + l1 + l2
        outStd = Ics.detach().flatten(1).std(1).mean().item()  # 输出像素 std（每样本 C×H×W 上的 std，批均值）；常数图 ≈ 0
        self.hist.append([self.global_step, round(lc.item(), 5), round(ls.item(), 5), round(l1.item(), 5), round(l2.item(), 5), round(outStd, 6), int(useId)])
        self.log_dict({'loss_content': lc, 'loss_style': ls, 'id_loss1': l1, 'id_loss2': l2, 'loss': loss}, prog_bar=True)
        return loss
mk = dict(nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=a.embed_dim, patch_size=a.patch_size, representation_dim=64, d_state=a.d_state, expand=2., compress_ratio=8, squeeze_factor=8, mamba_from_trion=int(a.mamba == 1), style_weight=a.style_weight, content_weight=a.content_weight, lambda1=a.lambda1, lambda2=a.lambda2, lr=a.lr, identity=a.identity, variant=a.variant)
if a.tiny:
    mk.update(embed_dim=32, representation_dim=16, d_state=4)
import LOSS.losses as LL
LL.vgg_ckp = a.vgg
model = ShortModel(**mk)
trainTf = transforms.Compose([transforms.Resize((512, 512)), transforms.RandomCrop(a.crop), transforms.ToTensor()])
cFiles, sFiles = files_in(a.content_dir), files_in(a.style_dir)
ds = EndlessDataset(cFiles, sFiles, content_transform=trainTf, style_transform=trainTf)
dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.num_workers, pin_memory=True, persistent_workers=a.num_workers > 0)
testC = files_in(os.path.join(a.upstream, 'TRAIN/test_images/content'))
testS = files_in(os.path.join(a.upstream, 'TRAIN/test_images/style'))
pairs = [(testC[i % len(testC)], testS[i % len(testS)]) for i in range(5)]
cTf = transforms.Compose([transforms.Resize(512), transforms.CenterCrop(a.crop), transforms.ToTensor()])
sTf = style_transforms(a.crop)
def samples(tag):
    model.eval()
    rows = []
    with torch.no_grad():
        for cf, sf in pairs:
            c = cTf(load(cf)).unsqueeze(0).to(model.device)
            s = sTf(load(sf)).unsqueeze(0).to(model.device)
            o = model.model(c, s).clamp(0, 1)
            rows.append(torch.cat([c, s, o], 0))
    save_image(torch.cat(rows, 0).cpu(), os.path.join(smpDir, f'{tag}.jpg'), nrow=3, padding=2)
    model.train()
def stripped(sd):
    return {k: v for k, v in sd.items() if not k.startswith('loss_func.')}
class Periodic(pl.Callback):
    def __init__(self):
        self.t0 = time.time()
        self.stopReason = None
    def save(self, trainer, name):
        p = os.path.join(ckDir, name)
        trainer.save_checkpoint(p + '.tmp')
        os.replace(p + '.tmp', p)
    def flush(self):
        with open(os.path.join(resDir, 'losses.json'), 'w') as f:
            json.dump({'columns': ['step', 'loss_content', 'loss_style', 'id_loss1', 'id_loss2', 'out_std', 'identity_on'], 'rows': prevHist + model.hist}, f)
    def on_train_batch_end(self, trainer, plm, outputs, batch, batch_idx):
        g = trainer.global_step
        if g % 100 == 0:
            self.flush()
            print(f'step {g} {time.time()-self.t0:.0f}s ' + json.dumps(model.hist[-1][1:]), flush=True)
        if g % a.sample_every == 0:
            samples(f'step_{g:06d}')
        if g % a.milestone_every == 0:
            self.save(trainer, f'step_{g:06d}.ckpt')
        if g % a.ckpt_every == 0:
            self.save(trainer, 'last.ckpt')
        if time.time() - T0 > a.max_seconds:
            self.stopReason = 'max_seconds'
            trainer.should_stop = True
def autoResume():
    """在 /kaggle/input 各层级找 ckpt/last.ckpt（st-assets 的官方权重不叫 last.ckpt，不会误挂）；返回 (ckptPath, resultsDir) 或 (None, None)。"""
    kin = os.environ.get('KAGGLE_INPUT', '/kaggle/input')
    hits = []
    for depth in range(1, 5):
        hits += glob.glob(os.path.join(kin, *(['*'] * depth), 'ckpt', 'last.ckpt'))
    best, bestStep = None, -1
    for h in sorted(set(hits)):
        try:
            step = torch.load(h, map_location='cpu', weights_only=False).get('global_step', 0)
        except Exception as e:
            print('auto-resume: cannot read', h, repr(e)[:120], flush=True)
            continue
        print('auto-resume candidate', h, 'step', step, flush=True)
        if step > bestStep:
            best, bestStep = h, step
    if best is None:
        return None, None
    return best, os.path.join(os.path.dirname(os.path.dirname(best)), 'results')
if a.auto_resume and not a.checkpoint:
    ck, rd = autoResume()
    if ck:
        a.checkpoint, a.prev_results = ck, (a.prev_results or rd)
        print('auto-resume from', ck, 'prev results', a.prev_results, flush=True)
    else:
        print('auto-resume: no previous last.ckpt under /kaggle/input, fresh start', flush=True)
prevHist = []
if a.prev_results:
    pj = os.path.join(a.prev_results, 'losses.json')
    if not os.path.isfile(pj):
        hits = sorted(glob.glob('/kaggle/input/**/results/losses.json', recursive=True))
        pj = hits[0] if hits else pj
    if os.path.isfile(pj):
        prevHist = json.load(open(pj))['rows']
    print(f'prev losses {pj} rows {len(prevHist)}', flush=True)
if a.checkpoint:
    a.checkpoint = samam_ext.findInput(a.checkpoint)
    resumeStep = torch.load(a.checkpoint, map_location='cpu', weights_only=False).get('global_step', 0)
    pl.seed_everything(a.seed + resumeStep, workers=True)
    print(f'resume from step {resumeStep}, data seed {a.seed + resumeStep}', flush=True)
cb = Periodic()
trainer = pl.Trainer(accelerator='gpu' if torch.cuda.is_available() else 'cpu', devices=1, max_epochs=-1, max_steps=a.iterations, logger=False, enable_checkpointing=False, callbacks=[cb], enable_progress_bar=False, log_every_n_steps=100, num_sanity_val_steps=0)
print(f'params {sum(p.numel() for p in model.model.parameters())/1e6:.3f}M replaced {model.nReplaced} data {len(cFiles)}x{len(sFiles)} setup {time.time()-T0:.0f}s', flush=True)
tTrain = time.time()
trainer.fit(model, train_dataloaders=dl, ckpt_path=a.checkpoint)
trainSec = time.time() - tTrain
if torch.cuda.is_available():
    model.cuda()  # Lightning 在 fit() 结束的 teardown 里把模型搬回 CPU；不搬回 GPU 的话下面的样例/评测会在 CPU 纯 torch 扫描上跑（st-r2-train-01 教训：~16 s/张，评测在 kernel 超时前没跑完）
g = trainer.global_step
cb.save(trainer, 'last.ckpt')
cb.flush()
samples(f'step_{g:06d}')
torch.save({'state_dict': stripped(model.state_dict()), 'hyper_parameters': dict(model.hparams), 'global_step': g}, os.path.join(ckDir, 'model_only.pt'))
run = {'config': vars(a), 'model': mk, 'paramsM': round(sum(p.numel() for p in model.model.parameters()) / 1e6, 3), 'upstreamCommit': 'b0911ac655c208e8bcedff8d5a5c4e335c0f6577', 'mamba': a.mamba, 'mambaInfo': mambaInfo, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'stepsDone': g, 'stopReason': cb.stopReason or ('max_steps' if g >= a.iterations else 'unknown'), 'trainSec': round(trainSec, 1), 'secPerStep': round(trainSec / max(1, g - (prevHist[-1][0] + 1 if prevHist else 0)), 3), 'peakMemGB': round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None, 'lastLoss': model.hist[-1] if model.hist else None, 'nContent': len(cFiles), 'nStyle': len(sFiles), 'totalSec': round(time.time() - T0, 1)}
with open(os.path.join(resDir, 'run.json'), 'w') as f:
    json.dump(run, f, indent=1)
def findDir(cands, pattern):
    for c in cands:
        if os.path.isdir(c):
            return c
    hits = sorted(glob.glob(pattern, recursive=True))
    return hits[0] if hits else None
def evalR1():
    from PIL import Image
    ev = json.load(open(a.eval_list))
    cDir = a.eval_content_dir or findDir(['/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/val2017', '/kaggle/input/coco-2017-dataset/coco2017/val2017'], '/kaggle/input/**/coco2017/val2017')
    sDir = a.eval_style_dir or findDir(['/kaggle/input/datasets/steubk/wikiart', '/kaggle/input/wikiart'], '/kaggle/input/**/Abstract_Expressionism')
    if sDir and os.path.basename(sDir) == 'Abstract_Expressionism':
        sDir = os.path.dirname(sDir)
    print('eval dirs', cDir, sDir, flush=True)
    sIndex = {}
    for r, _, fs in os.walk(sDir):
        for f in fs:
            sIndex.setdefault(os.path.splitext(f)[0], os.path.join(r, f))
    def find(d, stem, idx=None):
        if idx and stem in idx:
            return idx[stem]
        hits = glob.glob(os.path.join(d, stem + '.*'))
        return hits[0] if hits else None
    def loadSq(path, res):
        return transforms.Compose([transforms.Resize(res), transforms.CenterCrop(res), transforms.ToTensor()])(load(path)).unsqueeze(0)
    model.eval()
    report = {}
    for res in [int(x) for x in a.eval_res.split(',')]:
        stys = ev['style']['files'][:a.eval_nstyles512 or None] if res > 256 else ev['style']['files']
        tag = f'short_r{res}'
        od = os.path.join(outDir, 'eval', tag)
        os.makedirs(od, exist_ok=True)
        t = time.time()
        n = 0
        with torch.no_grad():
            for cf in ev['content']['files']:
                cs = os.path.splitext(os.path.basename(cf))[0]
                cp = find(cDir, cs)
                if not cp:
                    continue
                c = loadSq(cp, res).to(model.device)
                for sf in stys:
                    ss = os.path.splitext(os.path.basename(sf))[0]
                    sp = find(sDir, ss, sIndex)
                    if not sp:
                        continue
                    o = model.model(c, loadSq(sp, res).to(model.device)).clamp(0, 1)
                    save_image(o.cpu(), os.path.join(od, f'{cs}__{ss}.png'))
                    n += 1
        report[tag] = {'n': n, 'sec': round(time.time() - t, 1), 'res': res, 'nStyles': len(stys)}
        print('eval', tag, report[tag], flush=True)
        if a.metrics_py and os.path.isfile(a.metrics_py) and n:
            import subprocess
            artInc = samam_ext.findInput(a.art_inception) if a.art_inception else None
            r = subprocess.run([sys.executable, a.metrics_py, '--outDir', od, '--contentDir', cDir, '--styleDir', sDir, '--vgg', a.vgg, '--res', str(res), '--save', os.path.join(resDir, f'metrics_{tag}.json'), '--list', a.eval_list] + (['--artInception', artInc] if artInc else []), capture_output=True, text=True)
            report[tag]['artInception'] = artInc
            report[tag]['metricsRc'] = r.returncode
            report[tag]['metricsTail'] = (r.stdout + r.stderr).strip().splitlines()[-3:]
            print('metrics', tag, r.returncode, report[tag]['metricsTail'], flush=True)
    return report
if a.eval_list and os.path.isfile(a.eval_list):
    try:
        run['evalR1'] = evalR1()
    except Exception as e:
        run['evalR1'] = {'error': repr(e)[:500]}
        print('eval failed', run['evalR1'], flush=True)
    with open(os.path.join(resDir, 'run.json'), 'w') as f:
        json.dump(run, f, indent=1)
print('done', json.dumps({k: run[k] for k in ('stepsDone', 'stopReason', 'trainSec', 'secPerStep', 'peakMemGB', 'lastLoss')}), flush=True)
