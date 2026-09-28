| network | pairs | LPIPS (alex) | FID | ArtFID | CFSD | content loss (relu4_1 + relu5_1) | style loss (5 layers) | SSIM | forward s / image (T4) | peak memory MB | parameters M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adaptive instance normalisation, released decoder | 800 | 0.6148 | 19.74 | 33.50 | 0.1819 | 2.058 +- 0.388 | 1.133 +- 0.814 | 0.322 | 0.055 | 185 | 7.011 |
| state-space network, released patch-8 weights (anchor) | 800 | 0.4681 | 23.99 | 36.69 | 0.1381 | 1.145 +- 0.408 | 1.150 +- 0.430 | 0.574 | 0.135 | 257 | 19.772 |
| transformer network, released iteration 160000 weights | 800 | 0.5344 | 21.13 | 33.95 | 0.1558 | 1.590 +- 0.427 | 0.949 +- 0.392 | 0.507 | 0.354 | 1290 | 35.394 |
| state-space network, earlier run of the same protocol | 800 | 0.4695 | 24.11 | 36.89 | 0.1341 | 1.156 | 1.150 | 0.580 | 0.133 | 256 | 19.772 |
