"""Metrics for the scan-boundary follow-up (pre-registered in PROTOCOL_scan_boundary.md @7fb77bb). Bands are 64 px; values are mean
absolute RGB differences in [0, 1] on the aligned (content-frame) arrays."""
import json, pathlib, sys, csv
import numpy as np
root = pathlib.Path('/data/cpu2'); B = 64
def load(d, key):
    p = d / (key + '_aligned.npy'); return np.load(p) if p.exists() else None
def bands(shape):
    H, W = shape[-2:]; m = {}
    yy, xx = np.mgrid[0:H, 0:W]
    m['left'] = xx < B; m['right'] = xx >= W - B; m['top'] = yy < B; m['bottom'] = yy >= H - B
    m['interior'] = (xx >= B) & (xx < W - B) & (yy >= B) & (yy < H - B)
    return m
def mad(a, b, mask): return float(np.abs(a - b).mean(axis=0)[mask].mean())
def analyzeCase(d):
    arrs = {k: load(d, k) for k in ['id', 'ch', 'cv', 'sh', 'sv', 'padL', 'padR', 'padT', 'padB']}
    y = arrs['id']; m = bands(y.shape); r = {'case': d.name}
    for k in ['sh', 'sv', 'ch', 'cv', 'padL', 'padR', 'padT', 'padB']:
        if arrs[k] is None: continue
        for band in ['left', 'right', 'top', 'bottom', 'interior']:
            r[f'{k}_{band}'] = mad(y, arrs[k], m[band])
    if 'sh_left' in r: r['rho_h'] = r['sh_left'] / r['sh_interior']
    if 'sv_left' in r: r['rho_v'] = r['sv_left'] / r['sv_interior']
    if 'sh_right' in r: r['rho_h_right'] = r['sh_right'] / r['sh_interior']  # post-hoc (not pre-registered): would a mirrored leak appear on the right?
    if 'padL_left' in r and 'padR_left' in r: r['dL_over_dR_leftband'] = r['padL_left'] / r['padR_left']
    if 'padT_top' in r and 'padB_top' in r: r['dT_over_dB_topband'] = r['padT_top'] / r['padB_top']
    if 'ch_left' in r:
        bandAll = (m['left'] | m['right'] | m['top'] | m['bottom']); r['Dh_band'] = mad(y, arrs['ch'], bandAll); r['Dh_band_over_interior'] = r['Dh_band'] / r['ch_interior']
    if 'cv_left' in r:
        bandAll = (m['left'] | m['right'] | m['top'] | m['bottom']); r['Dv_band'] = mad(y, arrs['cv'], bandAll); r['Dv_band_over_interior'] = r['Dv_band'] / r['cv_interior']
    return r
if __name__ == '__main__':
    which = sys.argv[1]
    rows = [analyzeCase(d) for d in sorted((root / 'out' / which).iterdir()) if (d / 'id_aligned.npy').exists()]
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'case', k))
    with open(root / 'out' / f'metrics_{which}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
    for r in rows:
        print(r['case'], ' '.join(f"{k}={r[k]:.3f}" for k in ['rho_h', 'rho_v', 'dL_over_dR_leftband', 'dT_over_dB_topband', 'Dh_band_over_interior', 'Dv_band_over_interior'] if k in r))
