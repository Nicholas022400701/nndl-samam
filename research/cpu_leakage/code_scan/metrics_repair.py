"""Metrics for PROTOCOL_scan_repair.md (@d645aa1): upstream style distance D_s (LOSS/losses.py calc_style_loss over relu1_1..relu5_1 of
vgg_normalised.pth, size assertion lifted), upstream content distance D_c (calc_content_loss on normal() relu5_1 + relu4_1), pixel bands
vs id, forward seconds from logs/repair.log. Writes out/repair/metrics_repair.csv and out/repair/summary_repair.md."""
import sys, re, csv, json, pathlib, statistics as st
sys.path.insert(0, '/data/cpu2/code')
import torch, numpy as np
import harness as H
from LOSS.losses import Integration_loss
from LOSS.loss_util import normal, calc_mean_std
import repair_scan as R
root = pathlib.Path('/data/cpu2'); out = root / 'out' / 'repair'; torch.set_num_threads(2)
net = Integration_loss().eval()
def feats(t):
    with torch.no_grad(): return net.encode_with_intermediate(t)
def styleDist(fo, fs):
    tot = 0.0
    for a, b in zip(fo, fs):
        ma, sa = calc_mean_std(a); mb, sb = calc_mean_std(b); tot += float(torch.nn.functional.mse_loss(ma, mb) + torch.nn.functional.mse_loss(sa, sb))
    return tot
def contentDist(fo, fc): return float(torch.nn.functional.mse_loss(normal(fo[-1]), normal(fc[-1])) + torch.nn.functional.mse_loss(normal(fo[-2]), normal(fc[-2])))
def bands(d, B=64):
    Hh, Ww = d.shape[-2:]; return {'dLeft': float(d[..., :B].mean()), 'dRight': float(d[..., Ww - B:].mean()), 'dTop': float(d[:, :B, :].mean()), 'dBottom': float(d[:, Hh - B:, :].mean()), 'dInterior': float(d[:, B:Hh - B, B:Ww - B].mean())}
secs = {}
for line in (root / 'logs' / 'repair.log').read_text().splitlines():
    m = re.match(r'\S+ (\S+) (s\d\d) (\w+) ([\d.]+) s', line)
    if m: secs[(m[1], m[2], m[3])] = float(m[4])
rows = []
for seq, sid in R.CASES:
    d = out / f'{seq}_f0_{sid}'
    if not all((d / (v + '_raw.npy')).exists() for v in R.VARIANTS): print('skip', seq, sid); continue
    c, s = H.content(seq, 0), H.style(sid); fc, fs = feats(c), feats(s); idImg = torch.from_numpy(np.load(d / 'id_raw.npy'))[None]
    ref = {}
    for v in R.VARIANTS:
        y = torch.from_numpy(np.load(d / (v + '_raw.npy')))[None]; assert y.shape == c.shape, (v, y.shape, c.shape); fo = feats(y.clamp(0, 1))
        r = {'case': f'{seq}_f0_{sid}', 'seq': seq, 'style': sid, 'face': int((seq, sid) in R.FACES), 'variant': v, 'Ds': styleDist(fo, fs), 'Dc': contentDist(fo, fc), 'seconds': secs.get((seq, sid, v))}
        r.update(bands((y - idImg).abs()[0]))
        if v == 'id': ref = dict(r)
        r['DsRel'] = r['Ds'] / ref['Ds'] - 1; r['DcRel'] = r['Dc'] / ref['Dc'] - 1; rows.append(r); print(seq, sid, v, round(r['Ds'], 4), f"{100 * r['DsRel']:+.2f}%", round(r['dInterior'], 4), flush=True)
cols = ['case', 'seq', 'style', 'face', 'variant', 'Ds', 'DsRel', 'Dc', 'DcRel', 'dLeft', 'dRight', 'dTop', 'dBottom', 'dInterior', 'seconds']
with open(out / 'metrics_repair.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow({k: r[k] for k in cols}) for r in rows]
def med(xs): xs = [x for x in xs if x is not None]; return st.median(xs) if xs else float('nan')
def mean(xs): xs = [x for x in xs if x is not None]; return sum(xs) / len(xs) if xs else float('nan')
lines = ['| variant | cases | D_s rel. change median | mean | face-9 median | other-20 median | D_c rel. median | |ΔRGB| left | right | top | bottom | interior | seconds median |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for v in R.VARIANTS[1:]:
    rs = [r for r in rows if r['variant'] == v]; f9 = [r for r in rs if r['face']]; o20 = [r for r in rs if not r['face']]
    lines.append(f"| {v} | {len(rs)} | {100 * med([r['DsRel'] for r in rs]):+.2f}% | {100 * mean([r['DsRel'] for r in rs]):+.2f}% | {100 * med([r['DsRel'] for r in f9]):+.2f}% | {100 * med([r['DsRel'] for r in o20]):+.2f}% | {100 * med([r['DcRel'] for r in rs]):+.2f}% | " + ' | '.join(f"{med([r[k] for r in rs]):.4f}" for k in ['dLeft', 'dRight', 'dTop', 'dBottom', 'dInterior']) + f" | {med([r['seconds'] for r in rs]):.1f} |")
rs = [r for r in rows if r['variant'] == 'id']; lines.append(f"| id | {len(rs)} | — | — | — | — | — | 0 | 0 | 0 | 0 | 0 | {med([r['seconds'] for r in rs]):.1f} |")
lines.append(''); lines.append(f"D_s(id) median {med([r['Ds'] for r in rs]):.4f} (range {min(r['Ds'] for r in rs):.4f}–{max(r['Ds'] for r in rs):.4f}); D_c(id) median {med([r['Dc'] for r in rs]):.4f}.")
(out / 'summary_repair.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))
