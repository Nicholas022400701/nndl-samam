# Lab Quartz 02 - reference networks under the shared protocol

Resolution 512, 20 photographs x 40 paintings, short-side resize and centre crop for both inputs, outputs saved as 8-bit PNG, FID against the forty paintings.

| network | pairs | LPIPS (alex) | FID | ArtFID | CFSD | content loss (relu4_1 + relu5_1) | style loss (5 layers) | SSIM | forward s / image (T4) | peak memory MB | parameters M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adaptive instance normalisation, released decoder | 800 | 0.6148 | 19.74 | 33.50 | 0.1819 | 2.058 +- 0.388 | 1.133 +- 0.814 | 0.322 | 0.055 | 185 | 7.011 |
| state-space network, released patch-8 weights (anchor) | 800 | 0.4681 | 23.99 | 36.69 | 0.1381 | 1.145 +- 0.408 | 1.150 +- 0.430 | 0.574 | 0.135 | 257 | 19.772 |
| transformer network, released iteration 160000 weights | 800 | 0.5344 | 21.13 | 33.95 | 0.1558 | 1.590 +- 0.427 | 0.949 +- 0.392 | 0.507 | 0.354 | 1290 | 35.394 |
| state-space network, earlier run of the same protocol | 800 | 0.4695 | 24.11 | 36.89 | 0.1341 | 1.156 | 1.150 | 0.580 | 0.133 | 256 | 19.772 |

## Anchor against the earlier run

| quantity | this run | earlier | delta |
| --- | --- | --- | --- |
| lpips_alex | 0.4681 | 0.4695 | -0.0014 |
| fid | 23.9903 | 24.1100 | -0.1197 |
| art_fid | 36.6889 | 36.8900 | -0.2011 |
| cfsd | 0.1381 | 0.1341 | 0.0040 |
| ssim | 0.5743 | 0.5800 | -0.0057 |
| content_upstream | 1.1452 | 1.1560 | -0.0108 |
| style_upstream | 1.1504 | 1.1500 | 0.0004 |
| forward_seconds | 0.1352 | 0.1330 | 0.0022 |

## Environment

`{'torch': '2.10.0+cu128', 'cuda': '12.8', 'gpu': 'Tesla T4', 'python': '3.12.13'}`
CUDA selective scan: `{'ok': True, 'version': '2.3.2.post1', 'seconds': 97.5, 'error': ''}`
