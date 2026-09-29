# Demo paths (app/lab/DEMO.md)

Three ways to demonstrate the work, ordered by the compute they need (none → GPU). Pick one main path and keep one fallback ready. Every number below is quoted from files under `results/`; no account names or personal names appear in any demo material.

| Path | Needs | Time | What it shows |
|---|---|---|---|
| A · offline playback | a machine that runs Chromium/Chrome — no network, no GPU | two slides, 9 s loop each | temporal stability of video style transfer (mp4 made from real output frames) + multi-resolution image style transfer comparison (static) |
| B · live run | the group's GPU notebook environment (T4-class GPU, network) | ≈4–5 min for all results | released weights vs two short-run checkpoints on 4 contents × 3 styles × 3 resolutions: comparison grids and a latency table |
| C · local CPU, single image | CPU + torch (CPU build) only | ≈60 s per 512² image (2 vCPU) | one real inference: content image + style image → output (with a triptych) |

## A · Offline playback (slides + mp4, no GPU, no network)

**Material**

- Self-contained slide bundle `results/r3/slides_bundle.zip` (all of `paper/slides/` + the mp4 files in `media/`; the zip is not in the repository and is handed over inside the group; unzip and open `paper/slides/index.html` directly — no local server needed).
- There are two video slides, marked up as `section.slide.slide-video` (page numbers change between deck versions — do not memorise them):
  1. **typical cell** dog × Naive\_Art\_Primitivism — `media/typical_dog_naive_art_primitivism_grid.mp4`: five streams side by side (input / SaMam / SaMam+blend / StyTR² / AdaIN); each tile is labelled with the stream's mean warping error and the value of the current frame pair;
  2. **exception cell** cows × Rococo — `media/exception_cows_rococo_grid.mp4`: the only cell where StyTR² > AdaIN.
- Byte counts / sha256 / frame provenance of the mp4 files: `results/r3/video_demo/README.md`; two additional "flicker" versions (per-stream frame-difference heat maps) are not in the slides and serve only as backup illustrations.
- Without the mp4 files the slides show the posters automatically (`media/*.svg`, same names as the mp4 files) — never an empty frame.

**Operating**

- Open `index.html` → full screen (F or the browser's full-screen) → arrow keys turn pages. Entering a video slide starts the video from frame 0 and loops it; leaving pauses it; returning restarts from 0. There is no control bar and the video cannot be clicked.
- If the browser refuses autoplay, the hint "press any key to play" appears bottom right; any key starts the video (that key press does not turn the page).
- To show no video at all (posters only): `index.html?novideo`. The print view (P) switches to the posters by itself.
- Frame-sampling audit results (1920×1080 and 1280×720; first frame 20 / 16 ms after the slide change, no black frame at the loop boundary, paused after leaving): `results/r3/slides_audit/deck_*/checks.json`.

**Numbers to say (from `runs[]` of `results/r3/raw/lab-tern-03/artifacts/summary.json`; warping error, lower = more stable)**

| Cell | Input | SaMam | SaMam + flow blend | StyTR² | AdaIN |
|---|---|---|---|---|---|
| dog × Naive\_Art\_Primitivism (typical) | 0.00080 | 0.00758 | 0.00170 | 0.01250 | 0.02052 |
| cows × Rococo (exception) | 0.00058 | 0.00043 | 0.00011 | 0.00246 | 0.00152 |

Cell by cell (15 cells = 5 sequences × 3 styles): SaMam lowest in 15/15; StyTR² < AdaIN in 14/15 (the exception is cows × Rococo); every method's +blend stream is below its own plain stream in 15/15.

**Static fallback (figures that work without video; all in the repository)**

- `results/r3/raw/lab-tern-02/artifacts/grids/overview_{256,512,1024}.jpg`: style images in the first row, columns = content + 3 styles × 3 models (official / step 6675 / step 2000), 1920×1068 each;
- `results/r3/raw/lab-tern-02/artifacts/grids/full_1024_*.jpg`: two full-resolution 1024² samples of the released weights;
- the embedded versions used by the slides are `paper/slides/assets/tern02_overview_{256,512,1024}.svg`.

## B · Live run (the group's GPU notebook environment, ≈4–5 minutes)

**What runs**: `app/kernels/lab-tern-02/main.ipynb` (assembled from `app/lab/` by `python app/build_notebook.py lab-tern-02`; the notebook carries the `lab/` sources in its own cells, so it does not need a clone of this repository; the upstream SaMam code and the CUDA selective-scan wheel are fetched over the network at run time, pinned to a fixed commit). It loads three checkpoints (official x8, short run step 6675, step 2000), stylises 4 content images × 3 style images at 256² / 512² / 1024² and writes:

- `artifacts/grids/overview_{256,512,1024}.jpg` comparison grids + two `full_1024_*.jpg`;
- `artifacts/summary.json`: `full_ms` / `content_only_ms` / VGG content and style distances per cell, the mean table per model × resolution, and for every checkpoint its `global_step` / parameter count / load status.

**Mounts**: three private datasets of the group — weights (official x8 checkpoint + VGG), the short-run training checkpoints, and the image subset (`data512/content`, `data512/style`). Paths are discovered by `lab/environment.py` by scanning, nothing is hard-coded.

**Time and compute (last real run, T4)**: 225.6 s inside the notebook (of which 75 s for installing the selective-scan CUDA wheel), 272.9 s session wall clock; booked as 0.076 h of GPU wall clock. Every live run counts against the group's GPU budget — rehearsals are not free. Without a GPU the job falls back to the pure-torch scan; it still produces the images but 30–40× slower (verified in a CPU dry run) — not suitable for a live demo.

**Changing parameters**: the last cell calls `demo_job.main(demo_job.DemoConfig(content_count=4, style_count=3, resolutions=(256, 512, 1024), style_resolution=512, seed=7))` — change `seed` for other images, shorten `resolutions` to save time (dropping 1024 saves about half), edit the `CHECKPOINTS` table to swap models; a checkpoint with mismatching shapes is recorded as `status: incompatible` and skipped, the run does not crash.

**Numbers of the last run (`results/r3/raw/lab-tern-02/artifacts/summary.json`, means over 12 cells, style image fixed at 512²)**: official x8 latency 512² full 113.7–114.9 ms / content-only 85.0–85.8 ms, 1024² (style 512²) full 355 ms; VGG content / style distance 256² 0.910 / 1.181, 512² 0.923 / 0.877, 1024² 1.083 / 0.804; step 6675 = official × 1.58 (content) / × 1.80 (style) at 512², step 2000 = × 2.11 / × 2.85.

The platform-side steps (pushing the notebook, checking its status, fetching the outputs) are in the section "demo notebook platform steps" of `app/NOTES.md`, not here.

## C · Local CPU inference, single image (≈60 s per 512² image)

```
python app/lab/infer_cpu.py --checkpoint <official x8 checkpoint> --content <content image> --style <style image> \
       --out out.jpg --triptych out_triptych.jpg [--size 512] [--threads 2] [--upstream <upstream code directory>]
```

- Requirements: python3, torch (CPU build is enough), torchvision, Pillow; without `--upstream` the upstream code is cloned into `tmp/SaMam` (pinned to the same commit as the jobs) and `SamamModel(..., use_cuda_scan=False)` runs the pure-torch selective scan.
- Strict checkpoint load: missing / unexpected keys 0, 19,772,007 parameters, `global_step` 200000, patch 8 (identical to what the GPU jobs report).
- Measured (2 vCPU, torch 2.14.0+cpu, single thread, 512²): model build 0.62 s, `set_style` 17.24 s, `stylize` 41.65 s — **about 60 s in total**; stdout prints a JSON report (timings, load report, output paths). Samples in `results/r3/cpu_demo/` (not in the repository).
- Suggestion for the talk: render one image before the talk and keep it on screen, start another one live when the slide comes up — the 60 s are exactly enough for two sentences about the method; `--size 256` takes about 15 s and serves as an emergency option.

## Choosing between the three

- Main path: A — zero risk, repeatable, real-frame video; every number is in `results/`.
- B only when network and GPU are both confirmed, and warm it up an hour earlier (wheel installation and dataset mounting have one-off costs); afterwards put the grids from `artifacts/` next to the static figures of A.
- C is the lowest-cost proof that the model really runs, on any laptop; do not use it to talk about speed — CPU numbers are not comparable with the paper's GPU latencies.
