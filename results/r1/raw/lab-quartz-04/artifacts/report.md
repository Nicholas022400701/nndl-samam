# Four networks on the public 20 x 40 evaluation images

Image source: https://github.com/jiwoogit/StyleID @ d4ea655dc1f7, counts {'content': 20, 'style': 40}, all 512 x 512: True.

## Criteria (fixed before the run)

- (i) samam_x8 lands within tolerance of the published state-space row (LPIPS 0.3884, FID 17.946, ArtFID 26.305)
- (ii) stytr2 lands within tolerance of the published transformer row (LPIPS 0.4992, FID 25.204, ArtFID 39.285)
- (iii) the sign of (ours - published) is the same for samam_x8 and stytr2 on each of LPIPS, FID and ArtFID
- tolerance: {'lpips_alex': 0.02, 'fid': 2.0, 'art_fid': 3.0}

## Result

- (i) samam_x8 close: False
- (ii) stytr2 close: False
- (iii) sign consistent per metric: {'lpips_alex': True, 'fid': False, 'art_fid': False}
- reading: {'case': 'neither_close', 'text': 'another protocol detail remains'}
- samam_x4 close to the same published row: False

- samam_x8 vs published: deltas {lpips_alex: +0.0961, fid: +3.3861, art_fid: +6.8479, cfsd: +0.0177}
- stytr2 vs published: deltas {lpips_alex: +0.0453, fid: -6.0527, art_fid: -8.1614, cfsd: -0.1215}
- samam_x4 vs published: deltas {lpips_alex: +0.1616, fid: +1.8755, art_fid: +5.9692, cfsd: +0.0548}
- stytr2 vs image-source table: deltas {lpips_alex: -0.0000, fid: +0.2613, art_fid: +0.4036, cfsd: -0.0000}

## Table

| network | LPIPS | FID | ArtFID | CFSD | SSIM | content | style | forward s | peak MB | params M | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| samam_x8 | 0.4845 | 21.33 | 33.15 | 0.2880 | 0.543 | 1.187 | 1.219 | 0.131 | 259 | 19.772 | 800 |
| stytr2 | 0.5445 | 19.15 | 31.12 | 0.3011 | 0.478 | 1.587 | 0.938 | 0.304 | 1290 | 35.394 | 800 |
| adain | 0.6076 | 18.51 | 31.37 | 0.3155 | 0.295 | 1.932 | 1.198 | 0.051 | 208 | 7.011 | 800 |
| samam_x4 | 0.5500 | 19.82 | 32.27 | 0.3251 | 0.459 | 1.334 | 1.293 | 0.406 | 751 | 20.141 | 800 |
| published samam | 0.3884 | 17.946 | 26.305 | 0.2703 | - | - | - | - | - | - | 800 |
| published stytr2 | 0.4992 | 25.204 | 39.285 | 0.4226 | - | - | - | - | - | - | 800 |
| image-source table stytr2 | 0.5445 | 18.890 | 30.720 | 0.3011 | - | - | - | - | - | - | 800 |

