# st-r2-data-01: build fixed 10k/10k content/style subsets (seed 0) from mounted COCO train2017 + WikiArt,
# measure mounted-read throughput, and write 512x512 (squashed, same as upstream Resize((512,512))) JPEG q95 copies into one tar.
import glob, io, json, os, random, sys, tarfile, time
from multiprocessing import Pool
from PIL import Image, ImageFile
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
T0 = time.time()
SEED = 0
N_C = int(os.environ.get('N_C', 10000))
N_S = int(os.environ.get('N_S', 10000))
SIDE = 512
KIN = os.environ.get('KIN', '/kaggle/input')
OUT = os.environ.get('KOUT', '/kaggle/working')
RES = os.path.join(OUT, 'results')
os.makedirs(RES, exist_ok=True)
def findDir(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        tree = [os.path.join(r, d) for r, ds, _ in os.walk(KIN) for d in ds if r.count('/') - KIN.count('/') < 4]
        sys.exit(f'not found: {pattern}; tree: {tree[:60]}')
    return hits[0]
cocoDir = findDir(f'{KIN}/**/coco2017/train2017')
wikiRoot = os.path.dirname(findDir(f'{KIN}/**/Abstract_Expressionism'))
print('coco', cocoDir, 'wikiart', wikiRoot, flush=True)
t = time.time()
cFiles = sorted(f for f in os.listdir(cocoDir) if f.lower().endswith('.jpg'))
print(f'coco train2017 files {len(cFiles)} listed in {time.time()-t:.1f}s', flush=True)
t = time.time()
sFiles = []
for g in sorted(os.listdir(wikiRoot)):
    gd = os.path.join(wikiRoot, g)
    if os.path.isdir(gd):
        sFiles += [f'{g}/{f}' for f in sorted(os.listdir(gd)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
print(f'wikiart files {len(sFiles)} in {len(os.listdir(wikiRoot))} entries, listed in {time.time()-t:.1f}s', flush=True)
rng = random.Random(SEED)
cSub = rng.sample(cFiles, N_C)
sSub = rng.sample(sFiles, N_S)
with open(os.path.join(RES, 'subset_content.txt'), 'w') as f:
    f.write('\n'.join(f'train2017/{x}' for x in cSub) + '\n')
with open(os.path.join(RES, 'subset_style.txt'), 'w') as f:
    f.write('\n'.join(sSub) + '\n')
def readBytes(p):
    with open(p, 'rb') as f:
        return f.read()
def throughput(paths, n=100):
    t = time.time()
    nb = 0
    paths = paths[:n]
    n = len(paths)
    for p in paths:
        b = readBytes(p)
        nb += len(b)
        Image.open(io.BytesIO(b)).convert('RGB')
    dt = time.time() - t
    return {'files': n, 'MB': round(nb / 1e6, 1), 'sec': round(dt, 2), 'imgPerSec': round(n / dt, 2), 'MBps': round(nb / 1e6 / dt, 2)}
tp = {'content': throughput([os.path.join(cocoDir, x) for x in cSub]), 'style': throughput([os.path.join(wikiRoot, x) for x in sSub])}
print('throughput', json.dumps(tp), flush=True)
def work(args):
    src, name = args
    try:
        img = Image.open(src).convert('RGB')
        w, h = img.size
        img = img.resize((SIDE, SIDE), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=95)
        return name, buf.getvalue(), (w, h), None
    except Exception as e:
        return name, None, None, repr(e)[:200]
jobs = [(os.path.join(cocoDir, x), f'content/{x}') for x in cSub] + [(os.path.join(wikiRoot, x), 'style/' + x.replace('/', '__')) for x in sSub]
tarPath = os.path.join(OUT, 'data512.tar')
fails, sizes, done = [], [], 0
t = time.time()
with tarfile.open(tarPath, 'w') as tar, Pool(4) as pool:
    for name, data, wh, err in pool.imap_unordered(work, jobs, chunksize=16):
        done += 1
        if err:
            fails.append({'file': name, 'err': err})
            continue
        ti = tarfile.TarInfo(name)
        ti.size = len(data)
        ti.mtime = 0
        tar.addfile(ti, io.BytesIO(data))
        sizes.append(wh)
        if done % 1000 == 0:
            print(f'{done}/{len(jobs)} {time.time()-t:.0f}s tar {os.path.getsize(tarPath)/1e9:.2f} GB', flush=True)
man = {'seed': SEED, 'nContentPool': len(cFiles), 'nStylePool': len(sFiles), 'nContent': N_C, 'nStyle': N_S, 'side': SIDE, 'resize': 'PIL BILINEAR to (512,512), aspect not kept (matches upstream Resize((512,512)))', 'jpegQuality': 95, 'fails': fails, 'nFail': len(fails), 'throughputMounted': tp, 'resizeSec': round(time.time() - t, 1), 'tarGB': round(os.path.getsize(tarPath) / 1e9, 3), 'totalSec': round(time.time() - T0, 1), 'origSizeStats': {'minW': min(s[0] for s in sizes), 'maxW': max(s[0] for s in sizes), 'minH': min(s[1] for s in sizes), 'maxH': max(s[1] for s in sizes)}}
with open(os.path.join(RES, 'manifest_data.json'), 'w') as f:
    json.dump(man, f, indent=1)
print(json.dumps({k: v for k, v in man.items() if k != 'fails'}), flush=True)
print('done', round(time.time() - T0), 's')
