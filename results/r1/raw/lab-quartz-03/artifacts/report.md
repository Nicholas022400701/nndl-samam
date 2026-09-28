# Lab Quartz 03 - FID ranking of four networks versus the size of the reference pool

Resolution 512, 20 photographs, first 40 paintings of a seeded pool ordering (seed 0) stylised by every network (800 images), features quantised to 8 bits before the Inception network.

## Criterion

Pre-registered: rank the four networks by FID of the fixed 800 stylised images against the first N_r paintings of the seeded pool ordering. The ranking at N_r = 1000 is compared with the ranking at N_r = 40 (the forty paintings used for stylisation). Consistent means identical order; the pairwise orders patch-8 versus transformer, patch-8 versus adaptive instance normalisation and patch-4 versus patch-8 are reported separately with their paired-bootstrap frequencies. The disjoint-reference variant and the growing-set extension are secondary readings.

Order at N_r = 40: ['adain', 'stytr2', 'samam_x4', 'samam_x8']
Order at N_r = 1000: ['stytr2', 'adain', 'samam_x4', 'samam_x8']
Consistent: False
Pairwise (first references): {'samam_x8_before_stytr2': {'40': False, '200': False, '1000': False}, 'samam_x8_before_adain': {'40': False, '200': False, '1000': False}, 'samam_x4_before_samam_x8': {'40': True, '200': True, '1000': True}}

## Table

| network | parameters M | forward s / image | LPIPS (800) | FID vs first 40 | FID vs first 200 | FID vs first 1000 | FID vs 40 unused | FID vs 200 unused | FID vs 1000 unused | ArtFID at 40 | ArtFID at 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adaptive instance normalisation, released decoder | 7.011 | 0.065 | 0.6021 | 24.53 | 17.10 | 13.49 | 22.64 | 16.55 | 13.04 | 40.90 | 23.21 |
| state-space network, released patch-8 weights | 19.772 | 0.113 | 0.4486 | 28.40 | 19.78 | 15.64 | 25.47 | 19.57 | 15.57 | 42.59 | 24.11 |
| transformer network, released iteration 160000 weights | 35.394 | 0.328 | 0.5040 | 25.75 | 17.03 | 12.73 | 23.16 | 16.81 | 12.61 | 40.24 | 20.65 |
| state-space network, released patch-4 weights | 20.141 | 0.423 | 0.5203 | 26.01 | 18.07 | 14.08 | 23.79 | 17.64 | 13.80 | 41.07 | 22.93 |

## Paired bootstrap

200 replicates, same rows and columns for every network.

- N_r = 40: same order as the point estimate 0.75; pairwise {'samam_x8_before_stytr2': 0.0, 'samam_x8_before_adain': 0.0, 'samam_x4_before_samam_x8': 1.0}
- N_r = 200: same order as the point estimate 0.28; pairwise {'samam_x8_before_stytr2': 0.0, 'samam_x8_before_adain': 0.0, 'samam_x4_before_samam_x8': 1.0}
- N_r = 1000: same order as the point estimate 1.00; pairwise {'samam_x8_before_stytr2': 0.0, 'samam_x8_before_adain': 0.0, 'samam_x4_before_samam_x8': 1.0}

## Growing stylised set (20 x K images versus the first K paintings)

| network | K = 40 | K = 60 | K = 80 | K = 100 |
| --- | --- | --- | --- | --- |
| adaptive instance normalisation, released decoder | 24.53 | 22.09 | 21.22 | n/a |
| state-space network, released patch-8 weights | 28.40 | 25.87 | 24.44 | n/a |
| transformer network, released iteration 160000 weights | 25.75 | 23.29 | 21.75 | n/a |
| state-space network, released patch-4 weights | 26.01 | 23.45 | 22.34 | n/a |

## Notes

- extension stopped by the time box before painting 87

## Environment

`{'torch': '2.10.0+cu128', 'cuda': '12.8', 'gpu': 'Tesla T4', 'python': '3.12.13'}`
CUDA selective scan: `{'ok': True, 'version': '2.3.2.post1', 'seconds': 73.6, 'error': ''}`
