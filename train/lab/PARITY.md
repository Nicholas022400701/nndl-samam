# Parity of the `lab` package against the original scripts

All checks ran on CPU in the sandbox on 2026-09-28 (torch 2.14.0+cpu, Python 3.13). The `lab` modules are ports of the
scripts used for the earlier runs; only the file layout, naming and logging changed. Numbers must therefore be identical,
not merely close.

| Component (new -> original) | Check | Result |
| --- | --- | --- |
| `lab/ssm_ops.py` -> `samam_ext.py` | `self_test()`: batched torch selective scan vs upstream per-sample forward (reference mean 0.051) | maxAbs 1.49e-8 |
| `lab/train_job.py` -> `train_short.py` | tiny model, seed 0, 6 steps, batch 2, crop 64, `--identity-off-step 3`; compare all `losses.json` rows (`loss_content`, `loss_style`, `id_loss1`, `id_loss2`, `out_std`, `identity_on`) | 6/6 rows identical (maxAbs 0), parameters 0.345 M both, identity switch at the same step |
| `lab/variants.py` -> `ablate/*` patches | variants `plainin`, `raster`, `noloe`, 3 steps each, same setting as above | 3/3 rows identical per variant (maxAbs 0); replaced modules 4 / 8 / 0 as before |
| `lab/train_job.py --init-weights` | warm start from a `last.ckpt` with `--identity 0` | runs, fresh optimizer, rc 0 |
| `lab/metrics_suite.py` -> `ext_a/metrics.py` (A's original) | 4 content x 3 style 128^2 images, 12 blended outputs, `--res 128`, VGG + ArtFID Inception weights; compare every per-pair metric, the five style layers, `aggregate` mean/std/n and the set level (FID, ArtFID, LPIPS mean, counts) | maxAbs 0.000e+00 on every field |
| `lab/eval_job.py` | tiny checkpoint, 3 x 2 pairs at 64 and 128, metrics on; `summary.json`, `metrics_r*.json`, previews and stylised images written | rc 0, status `done` |

Key mapping used for the metrics comparison (original -> new): `contentUp -> content_upstream`, `content41 -> content_relu4_1`,
`content51 -> content_relu5_1`, `styleUp -> style_upstream`, `style14 -> style_relu1_4`, `styleLayers -> style_layers`,
`lpipsAlex -> lpips_alex`, `ssim`, `cfsd`; `agg -> aggregate`; `setLevel.fid/artFid/lpipsMean/nStylized/nStyle ->
set_level.fid/art_fid/lpips_mean/n_stylized/n_style`.

Per-metric maxAbs of the metrics comparison:

| Metric | maxAbs (rows) | maxAbs (aggregate mean/std) |
| --- | --- | --- |
| content_upstream | 0 | 0 |
| content_relu4_1 | 0 | 0 |
| content_relu5_1 | 0 | 0 |
| style_upstream | 0 | 0 |
| style_relu1_4 | 0 | 0 |
| style_layers (5 layers) | 0 | - |
| lpips_alex | 0 | 0 |
| ssim | 0 | 0 |
| cfsd | 0 | 0 |
| set level fid / art_fid / lpips_mean | 0 | - |

Reproduce: `python train/lab/metrics_suite.py --output-dir <dir> --content-dir <c> --style-dir <s> --vgg vgg_normalised.pth --resolution 128 --art-inception art_inception.pth --save b.json`
against `python train/ext_a/metrics.py --outDir <dir> --contentDir <c> --styleDir <s> --vgg vgg_normalised.pth --res 128 --artInception art_inception.pth --save a.json`.

## Notebook simulation (`train/nbsim.py`)

The generated notebooks were executed cell by cell on CPU with `/kaggle` redirected to a temporary tree (`%pip` skipped,
`%%writefile` cells written for real, the reference repository cloned for real, the tiny model and the torch scan backend
appended to the job arguments):

| Notebook | Layout of the fake inputs | Result |
| --- | --- | --- |
| `lab-otter-01` (training) | `/kaggle/input/<slug>/...` | rc 0; 3 steps; `artifacts/{checkpoints,losses.json,previews,summary.json}` written; summary cell prints the run facts |
| `lab-otter-03` (evaluation) | `/kaggle/input/<slug>/...` with the training output mounted at `lab-otter-01/artifacts/checkpoints/model_only.pt` | rc 0; 2 x 2 pairs found, the missing files of the list reported; `metrics_r64.json`, grid and summary written |
| `lab-cedar-01` (warm start, identity off) | `/kaggle/input/datasets/<account>/<slug>/...` (the layout the account actually uses) | rc 0; inputs discovered without the account name in code; logs and `summary.json` show `datasets/lab-weights/...` paths without the account segment |
| `lab-heron-01` (resume) | previous attempt mounted at `lab-heron-01/artifacts/{checkpoints/last.ckpt,losses.json}` | rc 0; resumed at step 2, 2 previous loss rows prepended, identity switched off at the requested step |

## Re-check after the loader change of 2026-09-28T21:36Z

`ArtInceptionFeatures` now loads the ArtFID weights with `map_location="cpu"` and copies them into the network that
already lives on the requested device (the VGG trunk did that all along). Reason: a caller that sets
`CUDA_VISIBLE_DEVICES` after CUDA initialisation poisons `torch.cuda.device_count()`, and `torch.load(map_location=cuda)`
then fails in `_validate_device`; the `lab` kernels never trigger that, but the module is also copied into other
notebooks. Numbers are unaffected by construction. Re-run on CPU: the metrics command above against the previous
`b.json` gives identical `aggregate`, `rows` and `set_level` (12 rows, fid 21.0457, art_fid 30.0566); the regenerated
`lab-maple-03` evaluation notebook ran through `nbsim.py` with the `datasets/<account>/...` + `notebooks/<account>/...`
layout (rc 0, 4 pairs at 64 px, `metrics_r64.json`, grid and summary written). Callers that copy `metrics_suite.py`
elsewhere should still make sure that `torch.cuda.device_count()` is valid before the stylisation step itself.
