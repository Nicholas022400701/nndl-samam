# Two released checkpoints under the upstream default input protocol and one variant

Image source: https://github.com/jiwoogit/StyleID @ d4ea655dc1f7, counts {'content': 20, 'style': 40}, all 512 x 512: True.
Upstream checkout: b0911ac655c2; evidence all verified: True.

## Question and tolerance (fixed before the run)

- does any tested input protocol bring the released patch-8 weights within tolerance of the published row (LPIPS 0.3884, FID 17.946, ArtFID 26.305)?
- tolerance: {'lpips_alex': 0.02, 'fid': 2.0, 'art_fid': 3.0}
- each protocol is judged twice, with FID against the paintings as files and against the paintings as the network saw them (256); any close reading counts as close

## Result

- patch-8 close by protocol: {'samam_x8__upstream_default': False, 'samam_x8__content_256': True}
- patch-4 close by protocol: {'samam_x4__upstream_default': False, 'samam_x4__content_256': False}
- reading: {'case': 'protocol_detail_holds', 'text': 'candidate (3b) holds: a protocol variant reproduces the published row with the released weights', 'tested_x8_protocols': ['samam_x8__content_256', 'samam_x8__upstream_default']}

- samam_x8__upstream_default [fid_files] vs published: deltas {lpips_alex: +0.0766, fid: +3.1917, art_fid: +6.1268, cfsd: +0.0223} close=False
- samam_x8__upstream_default [fid_inputs] vs published: deltas {lpips_alex: +0.0766, fid: +3.7832, art_fid: +6.9933, cfsd: +0.0223} close=False
- samam_x8__content_256 [fid_files] vs published: deltas {lpips_alex: +0.0010, fid: +1.2503, art_fid: +1.7560, cfsd: -0.1808} close=True
- samam_x8__content_256 [fid_inputs] vs published: deltas {lpips_alex: +0.0010, fid: +2.0321, art_fid: +2.8423, cfsd: -0.1808} close=False
- samam_x4__upstream_default [fid_files] vs published: deltas {lpips_alex: +0.1295, fid: +1.2783, art_fid: +4.3943, cfsd: +0.0609} close=False
- samam_x4__upstream_default [fid_inputs] vs published: deltas {lpips_alex: +0.1295, fid: +1.6318, art_fid: +4.9309, cfsd: +0.0609} close=False
- samam_x4__content_256 [fid_files] vs published: deltas {lpips_alex: +0.0602, fid: +2.6326, art_fid: +4.9538, cfsd: -0.1688} close=False
- samam_x4__content_256 [fid_inputs] vs published: deltas {lpips_alex: +0.0602, fid: +2.6726, art_fid: +5.0117, cfsd: -0.1688} close=False

- protocol effect (upstream default - style 512): {'samam_x8': {'lpips_alex': -0.019498884261585747, 'fid': -0.19227257973965806, 'art_fid': -0.7182046294057116, 'cfsd': 0.004553531229496033}, 'samam_x4': {'lpips_alex': -0.0320557867921889, 'fid': -0.5957221941559965, 'art_fid': -1.5706745383119305, 'cfsd': 0.006138829763606191}}
- content 256 effect (content 256 - upstream default): {'samam_x8': {'lpips_alex': -0.0755839484324679, 'fid': -1.9414596074029689, 'art_fid': -4.370754155901739, 'cfsd': -0.20308955245825927}, 'samam_x4': {'lpips_alex': -0.06934313625097277, 'fid': 1.354336934849048, 'art_fid': 0.5594790909165859, 'cfsd': -0.22972893476835451}}

## Upstream defaults read back

- style size: TEST/test_image.py lines 48-49 verified=True: --style-size, int, default 256: style images are resized so that the smaller edge has this size
- style transform: TEST/test_utils.py lines 32-36 verified=True: Compose([Resize(size=size), ToTensor()]): aspect ratio kept, no crop (CenterCrop is imported on line 7 but not used by the test path)
- content transform: TEST/test_utils.py lines 39-43 verified=True: content images are only converted to tensors: no resize, original size
- output format: TEST/test_image.py lines 47-47 verified=True: --save-as default png
- output saving: TEST/test_utils.py lines 19-23 verified=True: torchvision save_image of the model output; the output keeps the content size and is not resized back
- output naming: TEST/test_image.py lines 105-105 verified=True: one PNG per (content i, style j) pair
- scan implementation: TEST/test_image.py lines 62-62 verified=True: CUDA selective scan by default; this run matches it when the kernels install
- patch size: TEST/test_image.py lines 56-56 verified=True: patch size 8 is the script default (the released patch-8 checkpoint); the patch-4 checkpoint is a variant on this item
- checkpoint: TEST/test_image.py lines 46-46 verified=True: the default is a private local path and cannot be obtained; the released checkpoints are used instead (variant on this item)

## Table

| configuration | LPIPS | FID files | ArtFID files | FID inputs | ArtFID inputs | CFSD | SSIM | content | style | forward s | peak MB | params M | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| samam_x8 / upstream_default | 0.4650 | 21.14 | 32.43 | 21.73 | 33.30 | 0.2926 | 0.550 | 1.210 | 1.950 | 0.126 | 251 | 19.772 | 800 |
| samam_x8 / content_256 | 0.3894 | 19.20 | 28.06 | 19.98 | 29.15 | 0.0895 | 0.603 | 1.153 | 1.737 | 0.047 | 127 | 19.772 | 800 |
| samam_x4 / upstream_default | 0.5179 | 19.22 | 30.70 | 19.58 | 31.24 | 0.3312 | 0.507 | 1.364 | 1.611 | 0.358 | 721 | 20.141 | 800 |
| samam_x4 / content_256 | 0.4486 | 20.58 | 31.26 | 20.62 | 31.32 | 0.1015 | 0.543 | 1.340 | 1.146 | 0.118 | 250 | 20.141 | 800 |
| samam_x8 / style 512 (previous notebook) | 0.4845 | 21.33 | 33.15 | - | - | 0.2880 | - | - | - | - | - | - | 800 |
| samam_x4 / style 512 (previous notebook) | 0.5500 | 19.82 | 32.27 | - | - | 0.3251 | - | - | - | - | - | - | 800 |
| published row | 0.3884 | 17.946 | 26.305 | - | - | 0.2703 | - | - | - | - | - | - | 800 |

