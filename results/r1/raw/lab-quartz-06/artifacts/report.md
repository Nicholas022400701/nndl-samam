# Four networks under the content-256 variant on the public 20 x 40 set

Image source: https://github.com/jiwoogit/StyleID @ d4ea655dc1f7, counts {'content': 20, 'style': 40}, all 512 x 512: True.
Variant: content-256 variant of the previous notebook: content Resize(256) + CenterCrop(256) (all sources are 512 squares), style Resize(256) on the shorter side with no crop, network output at its own size (256 for every network here), 8-bit PNG, metrics at 256 (LPIPS AlexNet, SSIM, CFSD, VGG content / style), FID / ArtFID set-level

## Questions and tolerance (fixed before the run)

- (i) at 256 the paired LPIPS advantage of samam_x8 over stytr2 and over adain is kept: the mean paired difference (samam_x8 minus baseline) is below zero by more than 1.96 standard errors and the win rate is above one half (at 512 on the same images: -0.0599 / 91.8 percent against stytr2, -0.1230 / 96.9 percent against adain)
- (ii) at 256 the FID / ArtFID order of the four networks, judged with FID against the paintings as files (the reading that was within tolerance in the previous notebook) and reported also against the paintings as the networks saw them: is samam_x8 the lowest of the four (the published claim), or still the highest (as at 512)?
- (iii) stytr2 at 256 lands within tolerance of the published transformer row (LPIPS 0.4992, FID 25.204, ArtFID 39.285); each of the two FID references is judged, any close reading counts as close
- tolerance: {'lpips_alex': 0.02, 'fid': 2.0, 'art_fid': 3.0}

## Result

- reading: {'i': 'kept_both', 'ii': 'x8_middle', 'iii': 'not_close', 'finished': ['adain', 'samam_x4', 'samam_x8', 'stytr2']}
- (i) kept_both: the content-fidelity advantage of the patch-8 weights over both baselines does not depend on the evaluation resolution
- (ii) x8_middle: the order changes at 256 but the patch-8 weights are not the lowest
- (iii) not_close: the 256 variant does not bring the transformer baseline near its published row; that statement is now measured, not extrapolated

### Paired differences (samam_x8 minus the other network; mean, SE, win rate, paintings won)

- samam_x8_minus_stytr2 / lpips_alex: -0.0788 (SE 0.0014), win rate 0.984, paintings 40/40, n 800, x8 better and significant: True
- samam_x8_minus_stytr2 / cfsd: -0.0067 (SE 0.0006), win rate 0.789, paintings 34/40, n 800, x8 better and significant: True
- samam_x8_minus_stytr2 / ssim: +0.0874 (SE 0.0014), win rate 0.984, paintings 40/40, n 800, x8 better and significant: True
- samam_x8_minus_stytr2 / content_upstream: -0.5107 (SE 0.0058), win rate 1.000, paintings 40/40, n 800, x8 better and significant: True
- samam_x8_minus_stytr2 / style_upstream: +0.3205 (SE 0.0088), win rate 0.080, paintings 1/40, n 800, x8 better and significant: False
- samam_x8_minus_adain / lpips_alex: -0.1431 (SE 0.0022), win rate 0.996, paintings 40/40, n 800, x8 better and significant: True
- samam_x8_minus_adain / cfsd: -0.0192 (SE 0.0007), win rate 0.902, paintings 37/40, n 800, x8 better and significant: True
- samam_x8_minus_adain / ssim: +0.3043 (SE 0.0033), win rate 1.000, paintings 40/40, n 800, x8 better and significant: True
- samam_x8_minus_adain / content_upstream: -0.8888 (SE 0.0113), win rate 1.000, paintings 40/40, n 800, x8 better and significant: True
- samam_x8_minus_adain / style_upstream: +0.1311 (SE 0.0585), win rate 0.134, paintings 5/40, n 800, x8 better and significant: False
- samam_x8_minus_samam_x4 / lpips_alex: -0.0592 (SE 0.0012), win rate 0.974, paintings 40/40, n 800, x8 better and significant: True
- samam_x8_minus_samam_x4 / cfsd: -0.0120 (SE 0.0007), win rate 0.891, paintings 39/40, n 800, x8 better and significant: True
- samam_x8_minus_samam_x4 / ssim: +0.0597 (SE 0.0012), win rate 0.971, paintings 40/40, n 800, x8 better and significant: True
- samam_x8_minus_samam_x4 / content_upstream: -0.1872 (SE 0.0048), win rate 0.917, paintings 40/40, n 800, x8 better and significant: True
- samam_x8_minus_samam_x4 / style_upstream: +0.5914 (SE 0.0114), win rate 0.000, paintings 0/40, n 800, x8 better and significant: False

### Set-level order at 256 (low to high)

- fid: ['adain', 'stytr2', 'samam_x8', 'samam_x4'] (samam_x8 rank 3 of 4)
- art_fid: ['stytr2', 'samam_x8', 'adain', 'samam_x4'] (samam_x8 rank 2 of 4)
- fid_inputs: ['stytr2', 'adain', 'samam_x8', 'samam_x4'] (samam_x8 rank 3 of 4)
- art_fid_inputs: ['stytr2', 'samam_x8', 'adain', 'samam_x4'] (samam_x8 rank 2 of 4)
- fid at 512 (reference): ['adain', 'stytr2', 'samam_x4', 'samam_x8'] (samam_x8 rank 4)
- art_fid at 512 (reference): ['stytr2', 'adain', 'samam_x4', 'samam_x8'] (samam_x8 rank 4)

### Against the published rows (deltas ours minus published)

- samam_x8 [fid_files]: {lpips_alex: +0.0010, fid: +1.2503, art_fid: +1.7560, cfsd: -0.1808} close=True
- samam_x8 [fid_inputs]: {lpips_alex: +0.0010, fid: +2.0321, art_fid: +2.8423, cfsd: -0.1808} close=False
- stytr2 [fid_files]: {lpips_alex: -0.0310, fid: -7.1718, art_fid: -11.3416, cfsd: -0.3264} close=False
- stytr2 [fid_inputs]: {lpips_alex: -0.0310, fid: -6.6141, art_fid: -10.5228, cfsd: -0.3264} close=False
- samam_x4 [fid_files]: {lpips_alex: +0.0602, fid: +2.6326, art_fid: +4.9538, cfsd: -0.1688} close=False
- samam_x4 [fid_inputs]: {lpips_alex: +0.0602, fid: +2.6726, art_fid: +5.0117, cfsd: -0.1688} close=False

- anchor (this run minus the previous notebook, same variant): {'samam_x8': {'lpips_alex': 1.7167305946308442e-05, 'fid': -0.0037321871426279074, 'art_fid': 0.0010412146925489196, 'cfsd': -3.602122876326941e-05}, 'samam_x4': {'lpips_alex': 1.0769568383750538e-06, 'fid': -0.0013852593069465513, 'art_fid': -0.0011954473953430522, 'cfsd': 9.894995251669148e-06}}
- resolution effect (256 minus 512, per network): {'samam_x8': {'lpips_alex': -0.09508283269405365, 'fid': -2.133732187142627, 'art_fid': -5.088958785307451, 'cfsd': -0.19853602122876324}, 'stytr2': {'lpips_alex': -0.07628540874272582, 'fid': -1.1177929626141356, 'art_fid': -3.176635923880699, 'cfsd': -0.2049331543665845}, 'adain': {'lpips_alex': -0.07504488131254916, 'fid': -0.5776220325616492, 'art_fid': -2.3550872370768374, 'cfsd': -0.20683743307902477}, 'samam_x4': {'lpips_alex': -0.10139892304316167, 'fid': 0.7586147406930515, 'art_fid': -1.0111954473953446, 'cfsd': -0.22359010500474832}}

## Table

| network | LPIPS | FID files | ArtFID files | FID inputs | ArtFID inputs | CFSD | SSIM | content | style | forward s | peak MB | params M | output | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| samam_x8 | 0.3894 | 19.20 | 28.06 | 19.98 | 29.15 | 0.0895 | 0.603 | 1.153 | 1.737 | 0.047 | 127 | 19.772 | 256x256 | 800 |
| stytr2 | 0.4682 | 18.03 | 27.94 | 18.59 | 28.76 | 0.0962 | 0.515 | 1.664 | 1.417 | 0.027 | 243 | 35.394 | 256x256 | 800 |
| adain | 0.5326 | 17.93 | 29.01 | 18.76 | 30.29 | 0.1087 | 0.299 | 2.042 | 1.606 | 0.015 | 91 | 7.011 | 256x256 | 800 |
| samam_x4 | 0.4486 | 20.58 | 31.26 | 20.62 | 31.32 | 0.1015 | 0.543 | 1.340 | 1.146 | 0.126 | 265 | 20.141 | 256x256 | 800 |
| samam_x8 at 512 (two notebooks ago) | 0.4845 | 21.33 | 33.15 | - | - | 0.2880 | - | - | - | - | - | - | 512x512 | 800 |
| stytr2 at 512 (two notebooks ago) | 0.5445 | 19.15 | 31.12 | - | - | 0.3011 | - | - | - | - | - | - | 512x512 | 800 |
| adain at 512 (two notebooks ago) | 0.6076 | 18.51 | 31.37 | - | - | 0.3155 | - | - | - | - | - | - | 512x512 | 800 |
| samam_x4 at 512 (two notebooks ago) | 0.5500 | 19.82 | 32.27 | - | - | 0.3251 | - | - | - | - | - | - | 512x512 | 800 |
| published row (samam) | 0.3884 | 17.946 | 26.305 | - | - | 0.2703 | - | - | - | - | - | - | not stated | 800 |
| published row (stytr2) | 0.4992 | 25.204 | 39.285 | - | - | 0.4226 | - | - | - | - | - | - | not stated | 800 |

