"""st-r1-env-01 拿回后整理：official/<tag>/<content>/00--0j.png → results/r1/official_samples/<content>__<style>__<tag>.png；写 results/r1/env_summary.json；拼一张样例总览图。"""
import glob
import json
import os
import shutil
root = '/data/samam'
raw = f'{root}/results/r1/raw/st-r1-env-01'
dst = f'{root}/results/r1/official_samples'
os.makedirs(dst, exist_ok=True)
styles = sorted(os.path.basename(p) for p in glob.glob(f'{root}/upstream/SaMam/TEST/test_images/style/*'))
styles = [os.path.splitext(s)[0] for s in styles]
n = 0
for p in sorted(glob.glob(f'{raw}/official/*/*/*.png')):
    tag, content, fn = p.split('/')[-3:]
    j = int(fn.split('--')[1].split('.')[0])
    shutil.copy(p, f'{dst}/{content}__{styles[j]}__{tag}.png')
    n += 1
env = json.load(open(f'{raw}/results/env_st-r1-env-01.json'))
summ = {'env': env.get('env'), 'mamba': {k: v for k, v in env.get('mamba', {}).items() if k != 'attempts'}, 'mambaAttempts': [{k: v for k, v in a.items() if k != 'tail'} for a in env.get('mamba', {}).get('attempts', [])], 'scanEquiv': env.get('scanEquiv'), 'contentPrep': env.get('contentPrep'), 'official': {t: {c: {k: v for k, v in r.items() if k != 'err'} for c, r in runs.items()} for t, runs in env.get('official', {}).items()}, 'torchVsMamba': env.get('torchVsMamba'), 'elapsedSec': env.get('elapsedSec'), 'nSamples': n}
json.dump(summ, open(f'{root}/results/r1/env_summary.json', 'w'), indent=1)
print('samples', n, 'mamba', summ['mamba'])
try:
    from PIL import Image
    tag = 'x8_mamba' if os.path.isdir(f'{raw}/official/x8_mamba') else 'x8_torch'
    conts = sorted(os.listdir(f'{raw}/official/{tag}'))
    tile = 192
    im = Image.new('RGB', (tile * (len(styles) + 1), tile * (len(conts) + 1)), 'white')
    for j, s in enumerate(styles):
        im.paste(Image.open(glob.glob(f'{root}/upstream/SaMam/TEST/test_images/style/{s}.*')[0]).convert('RGB').resize((tile, tile)), (tile * (j + 1), 0))
    for i, c in enumerate(conts):
        im.paste(Image.open(f'{raw}/content_prep/{c}.jpg').convert('RGB').resize((tile, tile)), (0, tile * (i + 1)))
        for j in range(len(styles)):
            p = f'{raw}/official/{tag}/{c}/00--{j:02}.png'
            if os.path.exists(p):
                im.paste(Image.open(p).convert('RGB').resize((tile, tile)), (tile * (j + 1), tile * (i + 1)))
    im.save(f'{root}/results/r1/official_samples_grid_{tag}.jpg', quality=88)
    print('grid saved', tag)
except Exception as e:
    print('grid failed', e)
