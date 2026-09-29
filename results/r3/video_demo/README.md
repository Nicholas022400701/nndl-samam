# 视频风格迁移演示（results/r3/video_demo）

来源：`results/r3/raw/lab-tern-03/artifacts/summary.json`（视频作业的 `runs[]`），帧 856×480 PNG，10 fps，30 帧循环 3 遍。选格规则与逐流 warping error 见 `app/lab/demo_video_frames.json`。

## mp4（不入仓库）

mp4 与 300 张源帧不进 GitHub（MCP 只能推文本，且体积大）；放映前由组员把下表四个文件放到幻灯片的媒体目录（路径以 `paper/slides/README` 为准），用 sha256 核对。

| 文件 | 内容 | 时长 | 分辨率 / 编码 | 字节 | crf | sha256 |
|---|---|---|---|---|---|---|
| `typical_dog_naive_art_primitivism_grid.mp4` | typical 格 dog × Naive_Art_Primitivism — 并排网格：input / SaMam / SaMam+blend / StyTR² / AdaIN，标签 = 流名 + E_warp 均值 [当前帧对] + ×k of input | 9.0 s | 1920x1080 h264 yuv420p | 20,955,649 | 18 | `6295b3a1498902a0d26b69664a5ca18e5af429725cf4ec0811189b33dc7bd7c7` |
| `typical_dog_naive_art_primitivism_flicker.mp4` | typical 格 dog × Naive_Art_Primitivism — 单流帧差：每流相邻帧 mean\|RGB Δ\| ×2 增益热图（含运动、无光流补偿，只作直观图） | 9.0 s | 1920x1080 h264 yuv420p | 29,159,545 | 22 | `34b8dd5d832363aa93d110f865ebfdd6286fa405bda41b572b14509bfb89b643` |
| `exception_cows_rococo_grid.mp4` | exception 格 cows × Rococo — 并排网格：input / SaMam / SaMam+blend / StyTR² / AdaIN，标签 = 流名 + E_warp 均值 [当前帧对] + ×k of input | 9.0 s | 1920x1080 h264 yuv420p | 9,744,254 | 18 | `892071986decc508b3d537bf4838bb85965bc4253796d0501e7207a4137021dc` |
| `exception_cows_rococo_flicker.mp4` | exception 格 cows × Rococo — 单流帧差：每流相邻帧 mean\|RGB Δ\| ×2 增益热图（含运动、无光流补偿，只作直观图） | 9.0 s | 1920x1080 h264 yuv420p | 21,391,218 | 18 | `7ae762e463ec7ff6bba7c3036dc90c1e634f8824c92ed46312e30dfd5f6fd26b` |

## poster SVG（入仓库）

网格版的一帧以 JPEG（base64 data URI）内嵌在 1920×1080 的 SVG 里，供幻灯片作 `video poster` 与无 mp4 时的静态回退。

| 文件 | 格 | 帧 t | JPEG 质量 | JPEG 字节 | SVG 字节 | sha256 |
|---|---|---|---|---|---|---|
| `poster_typical_dog_grid.svg` | typical · dog × Naive_Art_Primitivism | 15 | 80 | 429,060 | 572,718 | `13d231a65c11a20478d89fc0d456c5acd74106214d4595f8908f5dad24e2dbef` |
| `poster_exception_cows_grid.svg` | exception · cows × Rococo | 20 | 80 | 367,195 | 490,251 | `a85376c3665befb0b50b9f3d21a386dc8da173e1b422e116bdf9852a14bf076f` |

## 两格的 warping error（来自 runs[]，越低越稳）

| 格 | 规则 | Input frames | SaMam | SaMam + flow blend | StyTR² | AdaIN |
|---|---|---|---|---|---|---|
| typical · dog × Naive_Art_Primitivism | largest AdaIN − SaMam warping-error gap among the cells with the majority order SaMam < StyTR² < AdaIN | 0.00080 | 0.00758 | 0.00170 | 0.01250 | 0.02052 |
| exception · cows × Rococo | the only cell where StyTR² > AdaIN (order exception) | 0.00058 | 0.00043 | 0.00011 | 0.00246 | 0.00152 |

## 复现（纯 CPU，约 5 分钟）

```
python app/lab/demo_video.py select --summary results/r3/raw/lab-tern-03/artifacts/summary.json
python app/lab/demo_video.py fetch  --kernel <owner>/<slug>          # 组内 Kaggle 账号 / 视频作业的 slug；只下载清单里的 300 帧
python app/lab/demo_video.py render --modes grid,flicker              # 4 支 mp4 → results/r3/video_demo/
python app/lab/demo_video.py poster --cells typical:15,exception:20   # 2 张 poster SVG
python app/lab/demo_video.py readme                                   # 本文件（sha256 重算）
```

需要：python3 + Pillow + numpy、ffmpeg（libx264）、kaggle + kagglesdk（只在 fetch 步）、Noto Sans SC 字体；不需要 torch / GPU。
