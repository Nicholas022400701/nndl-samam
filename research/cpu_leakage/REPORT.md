# Boundary-context sensitivity and the limits of inference-only repair

CPU-only experimental addendum to the SaMam course project. Completed 2026-09-30. This is a private research record, not a claim of a new architecture or state of the art. The existing final/progress reports, slides and scheduling workflow were not changed.

## Result in brief

- The original fixed-2D-coordinate hypothesis was too strong. In the development example, a horizontal content flip keeps the face fragment on the raw output's left edge, while a vertical flip changes its vertical location. The supported observation is boundary sensitivity, not a proven SSM mechanism.
- Reflect-padding the content moves the visible fragment into the extra border in the inspected development example; cropping removes it from the retained image. Whole-image padding has a measurable VGG-style-distance cost. A locality-constrained candidate was fixed before any held-out outputs were accessed.
- On the four unseen contents with the development style, local repair visually reduces the obvious edge faces, but its mean paired VGG style-distance increase is 32.75%. On the 24 new-style cases it is 4.85% (median 1.29%), against 11.48% for whole-image padding. This is not zero-cost repair: 16/24 new-style cases have a higher style distance, and clear face-fragment failures remain in s05 and s06.
- All 28 held-out interiors at least 64 pixels from the edge are bitwise unchanged. The new-style median edited area is 2.43%, but the generation cost is 5.47 times original inference because the candidate needs five model forwards.
- On five eight-frame clips with the development style only, local repair reduces mean paired warping error by 7.28%. Ordinary flow blending reduces it much more (71.38%) while an obvious edge face remains in the inspected cows frame. Low temporal error is not evidence that semantic artifacts have gone.

## 1. Question and numerical validity

The study asks whether the already observed portrait-like intrusion follows the content or the image boundary, and whether a fixed local intervention transfers without hidden appearance or temporal costs. Only the released x8 checkpoint is studied. No training and no GPU computation were used.

Upstream SaMam is pinned to `b0911ac655c208e8bcedff8d5a5c4e335c0f6577`. The official x8 checkpoint loads with zero missing/unexpected keys and step counter 200000. PyTorch is `2.10.0+cpu`; the runner asserts that CUDA is unavailable. The model input is the original video preprocessing, with height 480 and width rounded to a multiple of eight; style is resized and centre-cropped to 512 square.

The memory-bounded sequential CPU scan was compared with the unmodified upstream CPU implementation on deterministic short sequences and the full development image. Maximum RGB error was 1.13248825073e-06, mean 1.43176536086e-07, below the predetermined maximum-error tolerance 0.001. This is CPU-to-CPU agreement, not a new CPU/CUDA parity test.

There are 413 recorded full-image SaMam forwards: 5 probe, 68 development, 140 held-out and 200 short-video forwards. These are compute records, not independent experimental samples.

## 2. Development, locking and held-out design

Eight development cases were evaluated under the four content orientations; six also received the padding comparisons. The padding sweep used reflect 32/64/128, replicate 64 and constant 64. Reflect 64 was the primary exploratory setting, not chosen from the held-out results. Original, aligned four-view mean and aligned four-view median are retained as controls.

Before inspecting new outputs, twelve styles and four DAVIS sequences were selected deterministically by SHA256 ranking of filenames. The twelve styles each use two assigned new contents, giving 24 cases; the original problematic style s00 uses all four new contents, giving another four. All are frame zero. The new sequences are `rhino`, `horsejump-high`, `soccerball` and `lady-running`. These are descriptive tests, not a random prevalence sample. The two cases within each style and the repeated contents are correlated.

The filename-selected “general” style group is not a ground-truth face-free control: visual inspection finds people in s09 and a portrait in s10. No face-detection accuracy or artifact prevalence is computed from those provisional categories.

The local rule was locked at `60f8c714e08c19db2a796b7ba89020447914b592`, before held-out generation at `20adaf581bfa8d707b4013ca10ef3d6649a5d8da`. No threshold was changed after looking at held-out output. The five short temporal jobs first failed at an import, before producing temporal inference results; an entry-module import fix and explicit inference mode were committed at `014073b226b7586942b96f05a9bdb1966d4bcfd2`. No repair threshold or clip assignment changed in that retry.

## 3. Locked local candidate

Generate the original output, three flipped-content outputs mapped back to the original orientation, and the cropped reflect-64 output. Smooth these outputs with Gaussian sigma 4. Within the outer 64 pixels, allow replacement only where the original differs from the padded candidate by mean absolute RGB greater than 0.04 and at least two of the other three aligned views lie within 0.6 times that distance of the padded candidate. Keep connected regions of at least 64 pixels, dilate by 5 by 5, feather with sigma 3, and fade the final eight pixels of the boundary band. Blend only there.

This is an exploratory disagreement heuristic, not a semantic detector. It can miss an unwanted object, retain a fragment, or modify an intentional edge texture. Four-view mean/median and padding are existing operations; this study does not claim their invention. Geometric test-time self-ensemble was already used in [EDSR, section 4.3](https://doi.org/10.1109/CVPRW.2017.151). No exhaustive novelty search has established that this particular heuristic is globally new.

## 4. Appearance and content trade-offs

Style distance is the sum of mean and unbiased-standard-deviation MSE at relu1_1 through relu5_1 of the released VGG-19 encoder, epsilon 1e-5. Content distance uses instance-normalized relu4_1 and relu5_1 MSE. RGB SSIM uses an 11-pixel Gaussian window, sigma 1.5. These are objective-family proxies, not a human quality verdict or an artifact detector; no LPIPS or FID is inferred. An increased style distance can coexist with removal of an unwanted recognizable object.

Percent changes below are computed against each case's original output before averaging. They are not percentage-point changes, nor changes in a pooled absolute loss. SSIM changes are in native SSIM units. Lower VGG distance and higher SSIM follow their usual proxy directions.

| Held-out subset | Method | Cases | VGG style change, mean | VGG style change, median | Content VGG change, mean | SSIM change, mean |
|---|---|---:|---:|---:|---:|---:|
| Development style, four unseen contents | Four-view mean | 4 | +24.43% | +26.43% | -22.16% | +0.01588 |
| Development style, four unseen contents | Four-view median | 4 | +25.13% | +28.09% | -22.67% | +0.01396 |
| Development style, four unseen contents | Whole-image reflect-64 | 4 | +33.76% | +33.45% | -15.48% | +0.00925 |
| Development style, four unseen contents | Locked local repair | 4 | +32.75% | +33.79% | -12.76% | +0.00251 |
| Twelve unseen styles, two unseen contents each | Four-view mean | 24 | +22.24% | +18.37% | -19.38% | +0.02263 |
| Twelve unseen styles, two unseen contents each | Four-view median | 24 | +20.01% | +17.06% | -17.90% | +0.01965 |
| Twelve unseen styles, two unseen contents each | Whole-image reflect-64 | 24 | +11.48% | +7.73% | -2.75% | +0.00119 |
| Twelve unseen styles, two unseen contents each | Locked local repair | 24 | +4.85% | +1.29% | -1.14% | +0.00011 |

Local repair leaves all held-out interiors exactly unchanged, verified from saved float arrays. New-style edited-area median/range: 2.43% / 0.00–6.43%. “Edited” here means blend alpha greater than 0.001, not a semantic artifact area. Original model-forward time has median 8.67 s; the five required forwards have median 47.49 s. The paired cost ratio has median 5.47 times and range 5.30–5.56 times. This excludes style encoding and local postprocessing, so it is not an end-to-end speed claim.

These are medians across cases, with one timed forward per transform, not a repeated warm-up-controlled speed benchmark. Absolute time varies with the hosted CPU.

The largest new-style local VGG-style increase is 31.99% on rhino/s05; a recognizable face remains there. A small edited area is therefore not proof of a small perceptual or VGG effect. Full paired values, including negative changes and unchanged cases, are in `local-paired-changes.csv`; per-style means are in `new-style-means.csv`.

## 5. Short temporal check

Use frames 0–7 of cows and the four new sequences, all with s00: five sequence units, 40 frames and 35 adjacent transitions. CPU RAFT-Large C_T_SKHT_V2 uses 12 updates and the original flow/occlusion code. Every method shares the same input-derived flow and mask. Flow blending uses alpha 0.5. VGG/SSIM are evaluated only on frames 0, 3 and 7, so their sampling differs from the seven-transition warping metric.

The table first averages within each sequence and then gives equal weight to the five sequences. Relative changes are paired within sequence. No confidence interval or independent-frame hypothesis test is claimed.

| Method | Mean warping error | Mean paired change vs. original | Mean VGG style distance | Mean content VGG distance | Mean SSIM |
|---|---:|---:|---:|---:|---:|
| Original | 0.00053271 | +0.00% | 1.11299 | 0.68895 | 0.67747 |
| Four-view mean | 0.00035061 | -35.83% | 1.35529 | 0.55895 | 0.69197 |
| Four-view median | 0.00036815 | -32.28% | 1.33599 | 0.56565 | 0.69006 |
| Whole-image reflect-64 | 0.00050658 | -5.20% | 1.46146 | 0.59149 | 0.69034 |
| Locked local repair | 0.00049167 | -7.28% | 1.44548 | 0.61193 | 0.67867 |
| Original + flow blend | 0.00015405 | -71.38% | 1.29138 | 0.66835 | 0.67290 |
| Local repair + flow blend | 0.00014125 | -73.82% | 1.54181 | 0.60789 | 0.67385 |

All five sequence means have lower warping error for local repair than for original inference. The individual results are retained rather than treating 35 transitions as 35 independent confirmations.

| Sequence | Original | Local repair | Original + flow blend | Local repair + flow blend | Local paired change |
|---|---:|---:|---:|---:|---:|
| cows | 0.00046971 | 0.00044355 | 0.00011363 | 0.00010060 | -5.57% |
| horsejump-high | 0.00068961 | 0.00061086 | 0.00020167 | 0.00018247 | -11.42% |
| lady-running | 0.00059689 | 0.00052592 | 0.00017423 | 0.00015575 | -11.89% |
| rhino | 0.00033377 | 0.00031472 | 0.00009202 | 0.00008223 | -5.71% |
| soccerball | 0.00057357 | 0.00056330 | 0.00018869 | 0.00018521 | -1.79% |

The field named `inputFloor` in the original code is the unstylized-input reference, not a mathematical lower bound. Smoothing and flow blending can fall below it. In the inspected cows frame 7, ordinary flow blending retains the obvious left-edge face despite a large warping-error reduction; local-plus-flow removes that obvious face in this frame but retains some edge coloration. This is a qualitative spot check, not a blinded video score. All 40 local-only temporal interiors are bitwise unchanged; that guarantee does not extend to the whole-image flow-blending operation.

These eight-frame, one-development-style clips do not replace the original five-sequence/three-style/30-frame benchmark. Their absolute values must not be compared with that benchmark as a new state of the art.

## 6. What is a defensible course contribution?

The contribution is a controlled boundary-context diagnosis, a prospectively fixed local candidate, and a complete transfer/trade-off study that retains failures. It extends a visual observation into an experimentally checked limitation of this checkpoint.

It is not a new model architecture, proof of an SSM cause, proof that SaMam alone has this behaviour, a universal leak detector, a universally better repair, or a guaranteed novelty grade. Other architectures were not newly tested here. The most defensible claim is that restricting edits preserves the interior and reduces the average new-style proxy cost relative to whole-image padding, but does not solve all unseen-style artifacts and costs five passes.

## 7. Privacy and reproducibility

- Private experiment branch: `research/cpu-leakage-20260930`; raw input/result releases remain private.
- Public changes are limited to the generic CPU runner/workflow. Inference executes in a network-disabled namespace with an empty credential environment. Fetch/publish steps use the existing Actions secret; no PAT was extracted or supplied in chat.
- Public artifacts contain AES-256-GCM ciphertext with RSA-3072-OAEP-SHA256-wrapped keys. The private key is not in either repository. No plaintext private cache or artifact is used.
- Synthetic round-trip, randomized-encryption, tamper-rejection, credential-redaction and source-exclusion tests passed. All 100 parts in 8 locally retrieved public archives have the expected encrypted envelope.
- One complete successful public job log (252 lines) was inspected: no tested private-content marker or credential-shaped string was found; the PAT field is masked. This is not an audit of every historical log or repository file. An all-job log archive download returned HTTP 403. Public account identity, workflow timing, source commit hashes and artifact sizes remain visible.
- A numerical independent path reproduced the paired headline values from the raw JSON, and every metric self-test returned content/style zero and SSIM one.

Input release: `cpu-leakage-inputs-20260930-v1`; common input ZIP SHA256 `1ab270583eefaf79b512289510d9923e8a58bb99fdd6a5235bca95bc161c4309`; input manifest SHA256 `f6e551850ed3b3f9012660e05733cfbd4586e14df8114780dd86be61573c285e`.

Private result release: [cpu-leakage-results-20260930-v1](https://github.com/Nicholas022400701/nndl-samam/releases/tag/cpu-leakage-results-20260930-v1). Exact asset names and hashes are in `result-assets.csv`. Raw arrays and images are retained there; the compact review bundle includes tables, raw measurement JSON, code and complete held-out contact sheets, but no keys or raw credential logs.

| Stage | Private source commit | Public run |
|---|---|---|
| Input preparation / CPU reference | `8701f34e77bc631e84f0fe012b9aa3e896833fce` | 36716512637 / 36716844207 |
| Development | `789c4868fde14821ebf80f6536b12adf0a9d4124` | 36717493668 |
| Initial metrics | `05a671eb0549d7d179c1670a678cca03dbe69c5d` | 36718021756 |
| Local rule locked | `60f8c714e08c19db2a796b7ba89020447914b592` | before held-out access |
| Held-out inference | `20adaf581bfa8d707b4013ca10ef3d6649a5d8da` | 36718456914 |
| Final image metrics | `d5924002597d390586c8e26688e95c521c6fabfd` | 36719530489 |
| Temporal retry, successful | `014073b226b7586942b96f05a9bdb1966d4bcfd2` | 36721195777 |

The public runner revision is `797faff52fb38887f84bda67e0d46a60ed152a53`. Its maximum matrix parallelism is 12, not unlimited. Model and data sources are pinned in the private protocol and input manifest.
