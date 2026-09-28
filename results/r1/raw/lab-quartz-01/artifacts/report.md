# Lab Quartz 01 - sample-size sensitivity of FID and ArtFID

## Fixed protocol: 20 photographs x 40 paintings = 800 stylised images, 40 references

| quantity | this run | earlier evaluation |
| --- | --- | --- |
| LPIPS (alex) | 0.4681 | 0.4695 |
| SSIM | 0.5743 | 0.5800 |
| content loss | 1.1452 | 1.1560 |
| style loss | 1.1504 | 1.1500 |
| FID | 23.990 | 24.110 |
| ArtFID | 36.689 | 36.890 |
| forward seconds per image | 0.135 | 0.133 |

### FID against the number of stylised images (references fixed at 40)

| N_s | mean FID | std | min | max | mean ArtFID |
| --- | --- | --- | --- | --- | --- |
| 50 | 25.318 | 0.941 | 23.711 | 28.163 | 38.630 |
| 100 | 24.596 | 0.596 | 23.027 | 25.813 | 37.539 |
| 200 | 24.191 | 0.451 | 23.023 | 25.319 | 37.014 |
| 300 | 24.108 | 0.301 | 23.413 | 24.792 | 36.807 |
| 400 | 24.042 | 0.217 | 23.603 | 24.500 | 36.783 |
| 600 | 23.996 | 0.137 | 23.651 | 24.311 | 36.694 |
| 800 | 23.990 | 0.000 | 23.990 | 23.990 | 36.689 |

1/N extrapolation: intercept 23.869248424494053, slope 72.16031487782566, rms residual 0.019527784223670883

### Bootstrap at 800 / 40 (1000 replicates)

| resampled | mean FID | 95 percent interval | mean ArtFID | 95 percent interval |
| --- | --- | --- | --- | --- |
| both | 26.181 | [24.290, 28.221] | 39.899 | [37.211, 42.855] |
| stylised_only | 24.076 | [23.599, 24.527] | 36.812 | [36.181, 37.399] |
| references_only | 26.150 | [24.391, 28.282] | 39.859 | [37.277, 42.989] |

## Reference scan: same 20 photographs, nested pool of paintings (1000 reached)

| N_r | N_s = 20 N_r | FID | 95 percent bootstrap | ArtFID | LPIPS mean | FID 1/N_s extrapolation | fixed 800 vs first N_r | fixed 800 vs N_r unused | 20 N_r vs 1000 unused |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | 800 | 28.404 | [26.770, 35.339] | 42.594 | 0.4486 | 28.358 | 28.404 | 25.467 | 15.569 |
| 100 | 2000 | 22.596 | [23.250, 26.761] | 34.190 | 0.4490 | 22.493 | 22.768 | 21.736 | 14.415 |
| 200 | 4000 | 19.838 | [20.964, 22.958] | 30.052 | 0.4422 | 19.673 | 19.780 | 19.566 | 14.578 |
| 400 | 8000 | 16.955 | [18.372, 19.373] | 25.951 | 0.4453 | 16.917 | 17.353 | 17.017 | 14.374 |
| 700 | 14000 | 15.527 | [16.701, 17.751] | 23.880 | 0.4449 | 15.665 | 16.286 | 16.082 | 14.470 |
| 1000 | 20000 | 14.366 | [15.503, 16.202] | 22.241 | 0.4474 | 14.623 | 15.644 | 15.569 | 14.362 |
