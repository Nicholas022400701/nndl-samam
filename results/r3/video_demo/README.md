# Video style transfer demo (results/r3/video_demo)

Source: `results/r3/raw/lab-tern-03/artifacts/summary.json` (the `runs[]` of the video job), frames 856×480 PNG, 10 fps, 30 frames looped 3 times. Cell selection rules and per-stream warping errors: `app/lab/demo_video_frames.json`.

## mp4 (not in the repository)

The mp4 files and the 300 source frames are not pushed to GitHub (text-only pushes, and they are large). Before the talk a team member copies the four files below into the media directory of the slides (path as given in `paper/slides/README`) and checks them against the sha256 values.

| File | Content | Duration | Resolution / codec | Bytes | crf | sha256 |
|---|---|---|---|---|---|---|
| `typical_dog_naive_art_primitivism_grid.mp4` | typical cell dog × Naive_Art_Primitivism — side-by-side grid: input / SaMam / SaMam+blend / StyTR² / AdaIN; tile label = stream name + mean E_warp [current frame pair] + ×k of input | 9.0 s | 1920x1080 h264 yuv420p | 20,955,649 | 18 | `6295b3a1498902a0d26b69664a5ca18e5af429725cf4ec0811189b33dc7bd7c7` |
| `typical_dog_naive_art_primitivism_flicker.mp4` | typical cell dog × Naive_Art_Primitivism — per-stream frame difference: heat map of mean\|RGB Δ\| between consecutive frames, ×2 gain (motion included, no flow compensation; illustration only) | 9.0 s | 1920x1080 h264 yuv420p | 29,159,545 | 22 | `34b8dd5d832363aa93d110f865ebfdd6286fa405bda41b572b14509bfb89b643` |
| `exception_cows_rococo_grid.mp4` | exception cell cows × Rococo — side-by-side grid: input / SaMam / SaMam+blend / StyTR² / AdaIN; tile label = stream name + mean E_warp [current frame pair] + ×k of input | 9.0 s | 1920x1080 h264 yuv420p | 9,744,254 | 18 | `892071986decc508b3d537bf4838bb85965bc4253796d0501e7207a4137021dc` |
| `exception_cows_rococo_flicker.mp4` | exception cell cows × Rococo — per-stream frame difference: heat map of mean\|RGB Δ\| between consecutive frames, ×2 gain (motion included, no flow compensation; illustration only) | 9.0 s | 1920x1080 h264 yuv420p | 21,391,218 | 18 | `7ae762e463ec7ff6bba7c3036dc90c1e634f8824c92ed46312e30dfd5f6fd26b` |

## Poster SVG (in the repository)

One frame of the grid version, embedded as a JPEG (base64 data URI) in a 1920×1080 SVG; used by the slides as the `video poster` and as the static fallback when the mp4 is missing.

| File | Cell | Frame t | JPEG quality | JPEG bytes | SVG bytes | sha256 |
|---|---|---|---|---|---|---|
| `poster_typical_dog_grid.svg` | typical · dog × Naive_Art_Primitivism | 15 | 80 | 429,060 | 572,711 | `fd013d98dd9a3993b8ffe3ffbdbe6aa460c613c2ae14af6ba4b1939aa5cf4090` |
| `poster_exception_cows_grid.svg` | exception · cows × Rococo | 20 | 80 | 367,195 | 490,244 | `956f33d8d03ef2a54ce679e4cf4083a06a850ecf3cfe43999706eaf074e32668` |

## Warping error of the two cells (from runs[]; lower = more stable)

| Cell | Rule | Input frames | SaMam | SaMam + flow blend | StyTR² | AdaIN |
|---|---|---|---|---|---|---|
| typical · dog × Naive_Art_Primitivism | largest AdaIN − SaMam warping-error gap among the cells with the majority order SaMam < StyTR² < AdaIN | 0.00080 | 0.00758 | 0.00170 | 0.01250 | 0.02052 |
| exception · cows × Rococo | the only cell where StyTR² > AdaIN (order exception) | 0.00058 | 0.00043 | 0.00011 | 0.00246 | 0.00152 |

## Reproduction (CPU only, about 5 minutes)

```
python app/lab/demo_video.py select --summary results/r3/raw/lab-tern-03/artifacts/summary.json
python app/lab/demo_video.py fetch  --kernel <owner>/<slug>          # the group's notebook account / slug of the video job; downloads only the 300 listed frames
python app/lab/demo_video.py render --modes grid,flicker              # 4 mp4 files -> results/r3/video_demo/
python app/lab/demo_video.py poster --cells typical:15,exception:20   # 2 poster SVGs
python app/lab/demo_video.py readme                                   # this file (sha256 recomputed)
```

Requirements: python3 + Pillow + numpy, ffmpeg (libx264), the notebook platform's CLI + SDK (fetch step only), the Noto Sans SC font (glyph coverage for ², Δ, Õ); no torch, no GPU.
