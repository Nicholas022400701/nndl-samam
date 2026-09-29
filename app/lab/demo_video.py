"""Compose the temporal-consistency demonstration videos from the frames of the video job.

The video job (``video_job.py``) writes every stylised frame as ``frames/<stream>/<sequence>/<style>/<t>.png`` and the
input frames as ``frames/input/<sequence>/<t>.png`` into its Kaggle output. This script (a) selects two sequence x style
cells from ``runs[]`` of the job's ``summary.json`` by rule, (b) fetches only the frames of those cells from the kernel
output, (c) writes a frame manifest, and (d) renders, per cell, a 1920x1080 side-by-side grid video (input, three
networks and the flow-guided blend of the state-space model, each tile labelled with the stream's warping error) and a
"flicker" video that shows the absolute difference between consecutive frames of every stream as a heat map.
Videos are H.264 / yuv420p, 10 frames per second, the thirty frames looped three times (9 s). Nothing in the frames or
labels names an account or a person.

  python app/lab/demo_video.py select   --summary results/r3/raw/lab-tern-03/artifacts/summary.json
  python app/lab/demo_video.py fetch    --kernel <owner>/<slug> --dest results/r3/frames_demo
  python app/lab/demo_video.py render   --frames results/r3/frames_demo/frames --out results/r3/video_demo
  python app/lab/demo_video.py poster   --cells typical:15,exception:20      # one grid frame per cell as a JPEG-in-SVG poster
  python app/lab/demo_video.py readme                                        # README.md of the delivery directory (sha256 of the mp4s)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("demo_video_frames.json")
STREAMS = ["input", "samam", "samam+blend", "stytr2", "adain"]
LABELS = {"input": "Input frames", "samam": "SaMam", "samam+blend": "SaMam + flow blend", "stytr2": "StyTR²", "adain": "AdaIN"}
NOTES = {"input": "unstylised · reference E_warp (flow error only)", "samam": "state-space model, frame by frame", "samam+blend": "α = 0.5 · RAFT flow · occlusion mask",
         "stytr2": "transformer, frame by frame", "adain": "AdaIN, frame by frame"}
SHORT = {"input": "input", "samam": "SaMam", "samam+blend": "SaMam+blend", "stytr2": "StyTR²", "adain": "AdaIN"}
# caption under the style thumbnail in the legend card (painter, title); anything else falls back to the slug
STYLE_CAPTION = {"Rococo__jean-baptiste-simeon-chardin_portrait-of-a-young-girl-1777": ("style: Chardin,", "Portrait of a Young Girl (1777)"),
                 "Naive_Art_Primitivism__henri-rousseau_the-wedding-party": ("style: Rousseau,", "The Wedding Party"),
                 "Cubism__pyotr-konchalovsky_still-life-with-violin-1916": ("style: Konchalovsky,", "Still Life with Violin (1916)")}
THUMB = 236  # px, side of the style thumbnail in the legend card
WIDTH, HEIGHT, FPS, LOOPS = 1920, 1080, 10, 3
MAX_BYTES = 30 * 1024 * 1024  # delivery cap per clip (coordinator spec: <= 30 MB, <= 15 s)
POSTER_MAX_BYTES = 600 * 1024  # cap per poster SVG (JPEG quality is lowered until it fits)
FONT_DIR = Path("/usr/share/fonts/google-noto-cjk")
YELLOW, WHITE, GREY, BLACK, RED = (255, 212, 0), (245, 245, 245), (150, 150, 150), (12, 12, 12), (255, 80, 60)


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / ("NotoSansSC-Bold.otf" if bold else "NotoSansSC-Regular.otf")), size)


def fit_text(draw: ImageDraw.ImageDraw, text: str, max_width: int, size: int, min_size: int) -> tuple[str, ImageFont.FreeTypeFont]:
    """Shrink the font (down to min_size) and finally truncate with an ellipsis so that `text` fits in max_width pixels."""
    while True:
        current = font(size)
        if draw.textlength(text, font=current) <= max_width or size <= min_size:
            break
        size -= 2
    while draw.textlength(text, font=current) > max_width and len(text) > 8:
        text = text[:-2].rstrip() + "…"
    return text, current


def short_style(style: str) -> str:
    """'Rococo__jean-baptiste-simeon-chardin_portrait-of-a-young-girl-1777' -> 'Rococo · jean-baptiste-simeon-chardin, portrait-of-a-young-girl-1777'."""
    genre, _, rest = style.partition("__")
    artist, _, title = rest.partition("_")
    return f"{genre.replace('_', ' ')} · {artist}, {title}" if rest else genre


def style_caption(style: str) -> tuple[str, str]:
    if style in STYLE_CAPTION:
        return STYLE_CAPTION[style]
    _, _, rest = style.partition("__")
    artist, _, title = rest.partition("_")
    return (f"style: {artist.split('-')[-1].capitalize()},", title.replace("-", " ").capitalize())


def load_style_image(style: str, styles_dir: Path | None) -> Image.Image | None:
    """The 512x512 style image the job used (``<style>.jpg`` in the style pool directory); None if absent -> no thumbnail."""
    if styles_dir is None:
        return None
    for suffix in (".jpg", ".png", ".jpeg"):
        path = styles_dir / f"{style}{suffix}"
        if path.exists():
            return Image.open(path).convert("RGB")
    return None


# ----------------------------------------------------------------------------------------------------------------------- select
def cells_from_summary(summary: dict) -> dict:
    """Warping error of every stream for every sequence x style cell of the video job."""
    cells: dict = {}
    for run in summary["runs"]:
        cell = cells.setdefault((run["sequence"], run["style"]), {})
        cell[run["stream"]] = {"warping_error": run["warping_error"], "per_frame": run["warping_error_per_frame"]}
    for (sequence, _style), cell in cells.items():
        seq = summary["sequences"][sequence]
        cell["input"] = {"warping_error": seq["warping_error"], "per_frame": seq["warping_error_per_frame"]}
    return cells


def select_cells(summary: dict) -> list[dict]:
    """Two cells by rule: the largest AdaIN - SaMam gap among cells with the majority order, and the order exception."""
    cells = cells_from_summary(summary)
    typical = max((c for c in cells if cells[c]["samam"]["warping_error"] < cells[c]["stytr2"]["warping_error"] < cells[c]["adain"]["warping_error"]),
                  key=lambda c: cells[c]["adain"]["warping_error"] - cells[c]["samam"]["warping_error"])
    exceptions = [c for c in cells if cells[c]["stytr2"]["warping_error"] > cells[c]["adain"]["warping_error"]]
    chosen = [{"id": "typical", "sequence": typical[0], "style": typical[1],
               "rule": "largest AdaIN − SaMam warping-error gap among the cells with the majority order SaMam < StyTR² < AdaIN"}]
    for cell in exceptions:
        chosen.append({"id": "exception", "sequence": cell[0], "style": cell[1], "rule": "the only cell where StyTR² > AdaIN (order exception)"})
    for entry in chosen:
        cell = cells[(entry["sequence"], entry["style"])]
        entry["warping_error"] = {s: cell[s]["warping_error"] for s in STREAMS}
        entry["warping_error_per_frame"] = {s: cell[s]["per_frame"] for s in STREAMS}
        entry["frames"] = [f"frames/input/{entry['sequence']}/{t:05d}.png" for t in range(summary["config"]["frames_per_sequence"])]
        for stream in STREAMS[1:]:
            entry["frames"] += [f"frames/{stream}/{entry['sequence']}/{entry['style']}/{t:05d}.png" for t in range(summary["config"]["frames_per_sequence"])]
    return chosen


def write_manifest(summary_path: Path, chosen: list[dict], extra: dict | None = None) -> None:
    manifest = {"source_summary": str(summary_path.relative_to(ROOT)) if summary_path.is_relative_to(ROOT) else str(summary_path),
                "frame_size": summary_frame_size(summary_path), "streams": STREAMS, "fps": FPS, "loops": LOOPS, "cells": chosen}
    manifest.update(extra or {})
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")


def summary_frame_size(summary_path: Path) -> list[int]:
    return json.loads(summary_path.read_text()).get("frame_size", [])


# ------------------------------------------------------------------------------------------------------------------------ fetch
def fetch(kernel: str, dest: Path, wanted: set[str], page_size: int = 500, pause: float = 1.5) -> dict:
    """Download only the wanted files of a kernel output (paging through the listing, like train/kfetch.py)."""
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    api = KaggleApi()
    api.authenticate()
    owner, slug = kernel.split("/")
    token, pages, got, skipped, started = None, 0, 0, 0, time.time()
    while True:
        with api.build_kaggle_client() as client:
            request = ApiListKernelSessionOutputRequest()
            request.user_name, request.kernel_slug, request.page_size, request.page_token = owner, slug, page_size, token or ""
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
        pages += 1
        for item in response.files or []:
            name = str(item.file_name or "")
            if name not in wanted:
                continue
            target = dest / name
            if target.exists() and target.stat().st_size > 0:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(3):
                try:
                    with requests.get(str(item.url), stream=True, timeout=180) as reply:
                        reply.raise_for_status()
                        with open(str(target) + ".part", "wb") as handle:
                            for chunk in reply.iter_content(1 << 16):
                                handle.write(chunk)
                    os.replace(str(target) + ".part", target)
                    got += 1
                    break
                except Exception as error:  # noqa: BLE001
                    print("retry", name, error)
                    time.sleep(3)
        token = response.next_page_token
        if not token:
            break
        time.sleep(pause)
    return {"pages": pages, "downloaded": got, "already_present": skipped, "seconds": round(time.time() - started, 1)}


# ----------------------------------------------------------------------------------------------------------------------- render
def heat_lut() -> np.ndarray:
    """256 x 3 colour table, black -> purple -> red -> yellow -> white."""
    anchors = np.array([[0, 0, 0], [70, 10, 110], [200, 30, 60], [255, 170, 0], [255, 255, 255]], dtype=float)
    positions = np.linspace(0, 1, len(anchors))
    x = np.linspace(0, 1, 256)
    return np.stack([np.interp(x, positions, anchors[:, c]) for c in range(3)], axis=1).astype(np.uint8)


LUT = heat_lut()


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def flicker_map(current: np.ndarray, previous: np.ndarray | None, gain: float) -> tuple[Image.Image, float]:
    """Heat map of the mean absolute RGB difference to the previous frame and its mean value (no flow compensation)."""
    if previous is None:
        return Image.fromarray(np.zeros(current.shape[:2] + (3,), dtype=np.uint8)), float("nan")
    difference = np.abs(current - previous).mean(axis=2)
    index = np.clip(difference * gain * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(LUT[index]), float(difference.mean())


def draw_tile(canvas: Image.Image, origin: tuple[int, int], image: Image.Image, title: str, line2: str, line3: str, colour) -> None:
    """One 640 x 440 tile: an 80 px label bar over a 640 x 360 frame, with a 4 px frame border."""
    x, y = origin
    draw = ImageDraw.Draw(canvas)
    draw.text((x + 12, y + 4), title, font=font(34), fill=colour)
    draw.text((x + 12, y + 46), line2, font=font(20, bold=False), fill=WHITE)
    width2 = draw.textlength(line2, font=font(20, bold=False))
    draw.text((x + 12 + width2 + 18, y + 46), line3, font=font(20, bold=False), fill=GREY)
    frame = image.resize((632, 352), Image.LANCZOS)
    draw.rectangle([x, y + 80, x + 639, y + 439], outline=WHITE, width=4)
    canvas.paste(frame, (x + 4, y + 84))


def frame_paths(entry: dict, frames_root: Path) -> dict[str, list[Path]]:
    """Per-stream list of the PNG paths of one cell (input frames have no style directory)."""
    sequence, style = entry["sequence"], entry["style"]
    count = len(entry["warping_error_per_frame"]["samam"]) + 1
    paths = {"input": [frames_root / "input" / sequence / f"{t:05d}.png" for t in range(count)]}
    for stream in STREAMS[1:]:
        paths[stream] = [frames_root / stream / sequence / style / f"{t:05d}.png" for t in range(count)]
    return paths


def compose_frame(entry: dict, arrays: dict[str, list[np.ndarray]], t: int, mode: str, gain: float,
                  flicker_means: dict[str, list[float]] | None = None, style_image: Image.Image | None = None) -> Image.Image:
    """One 1920 x 1080 canvas for frame index ``t``: title, subtitle, five labelled tiles and the legend card.

    With ``style_image`` the legend card also shows the style image as a thumbnail (right side, with painter and title), so the
    viewer can judge the stylisation strength of every tile against the style; the legend text moves into a narrower column."""
    sequence, style = entry["sequence"], entry["style"]
    count = len(arrays["input"])
    errors, per_frame = entry["warping_error"], entry["warping_error_per_frame"]
    positions = {"input": (0, 110), "samam": (640, 110), "samam+blend": (1280, 110), "stytr2": (0, 550), "adain": (640, 550)}
    small = font(20, bold=False)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BLACK)
    draw = ImageDraw.Draw(canvas)
    head = f"Video style transfer · temporal consistency — DAVIS “{sequence}” × {short_style(style)}"
    head, head_font = fit_text(draw, head, WIDTH - 48, 40, 28)
    draw.text((24, 14), head, font=head_font, fill=YELLOW)
    sub = ("E_warp ↓ = flow-compensated mean squared RGB difference between consecutive frames on non-occluded pixels (RAFT flow); "
           "mean over the 29 frame pairs · current pair in brackets" if mode == "grid" else
           f"Flicker view: |frame t − frame t−1| averaged over RGB, ×{gain:.0f} gain (raw pixel difference, motion included, no flow compensation); "
           "E_warp from the same run")
    sub, sub_font = fit_text(draw, sub, WIDTH - 48, 24, 18)
    draw.text((24, 68), sub, font=sub_font, fill=WHITE)
    for stream in STREAMS:
        image_array = arrays[stream][t]
        previous = arrays[stream][t - 1] if t > 0 else None
        if mode == "grid":
            tile_image = Image.fromarray((image_array * 255).round().astype(np.uint8))
            mean_difference = None
        else:
            tile_image, mean_difference = flicker_map(image_array, previous, gain)
            if flicker_means is not None:
                flicker_means[stream].append(mean_difference)
        current = per_frame[stream][t - 1] if t > 0 else None
        ratio = errors[stream] / errors["input"] if errors["input"] else float("nan")
        line2 = f"E_warp {errors[stream]:.5f}" + (f"  [{current:.5f}]" if current is not None else "  [—]")
        line3 = "unstylised reference" if stream == "input" else f"×{ratio:.1f} of input"
        if mode == "flicker" and t > 0:
            line3 += f"   mean|Δ| {mean_difference:.4f}"
        colour = YELLOW if stream == "samam+blend" else (WHITE if stream != "input" else GREY)
        draw_tile(canvas, positions[stream], tile_image, LABELS[stream], line2, line3, colour)
    # info card (bottom right)
    x, y = 1280, 550
    draw.rectangle([x, y + 80, x + 639, y + 439], outline=YELLOW, width=4)
    draw.text((x + 12, y + 4), "Legend", font=font(34), fill=YELLOW)
    order = sorted(STREAMS[1:], key=lambda s: errors[s])
    if style_image is None:
        lines = [f"frame t = {t:02d} / {count - 1}   ·   {FPS} fps, looped ×{LOOPS}", f"{count} frames, {arrays['input'][0].shape[1]}×{arrays['input'][0].shape[0]} px",
                 "", "Order of E_warp in this cell:"]
        lines.append("   " + "  <  ".join(LABELS[s] for s in order))
        lines += ["", "Flow blend: Õ_t = O_t + α·M_t·(W_t(Õ_t−1) − O_t)", "   α = 0.5, W_t = backward-flow warp, M_t = occlusion mask",
                  "", "Same frames, same style image, same run for all streams." if mode == "grid" else
                  "Heat map = raw |Δ| between consecutive frames; bright = change.",
                  "[…] = E_warp of the current pair (t−1 → t); mean over 29 pairs." if mode == "grid" else "E_warp values are flow-compensated (see grid video)."]
        for index, line in enumerate(lines):
            draw.text((x + 18, y + 92 + index * 28), line, font=small, fill=WHITE if index else YELLOW)
    else:
        tx, ty = x + 639 - 14 - THUMB, y + 80 + 14
        draw.rectangle([tx - 3, ty - 3, tx + THUMB + 2, ty + THUMB + 2], outline=WHITE, width=2)
        canvas.paste(style_image.resize((THUMB, THUMB), Image.LANCZOS), (tx, ty))
        cy = ty + THUMB + 8
        for line in style_caption(style):
            text, cap_font = fit_text(draw, line, THUMB + 6, 18, 13)
            draw.text((tx + (THUMB - draw.textlength(text, font=cap_font)) / 2, cy), text, font=cap_font, fill=WHITE)
            cy += cap_font.size + 5
        column = tx - 12 - (x + 18)
        lines = [f"frame t = {t:02d} / {count - 1}  ·  {FPS} fps, looped ×{LOOPS}", f"{count} frames, {arrays['input'][0].shape[1]}×{arrays['input'][0].shape[0]} px",
                 "", "E_warp order in this cell:", "  " + " < ".join(SHORT[s] for s in order), "",
                 "Flow blend (yellow tile):", "  Õ_t = O_t + α·M_t·(W_t(Õ_t−1) − O_t)", "  α = 0.5 · W_t backward-flow warp", "  M_t occlusion mask", ""]
        lines += (["[…] = E_warp of the current pair (t−1 → t),", "mean over the 29 pairs. Same frames, same", "style image, same run for all streams."]
                  if mode == "grid" else
                  ["Heat map = raw |Δ| between consecutive frames;", "bright = change. E_warp values are", "flow-compensated (see grid video)."])
        for index, line in enumerate(lines):
            text, line_font = fit_text(draw, line, column, 18, 14)
            draw.text((x + 18, y + 92 + index * 24), text, font=line_font, fill=WHITE if index else YELLOW)
    draw.text((24, HEIGHT - 42), "Frames: DAVIS 2017 (val) · style image: WikiArt subset · flow: RAFT (torchvision) · numbers: runs[] of the same job",
              font=small, fill=GREY)
    return canvas


def render_cell(entry: dict, frames_root: Path, out_dir: Path, mode: str, gain: float = 2.0, styles_dir: Path | None = None) -> dict:
    """Write the PNG frames of one video and encode them; ``mode`` is 'grid' or 'flicker'."""
    sequence, style = entry["sequence"], entry["style"]
    style_image = load_style_image(style, styles_dir)
    paths = frame_paths(entry, frames_root)
    count = len(paths["input"])
    arrays = {stream: [load_rgb(p) for p in files] for stream, files in paths.items()}
    flicker_means = {stream: [] for stream in STREAMS}
    work = Path(tempfile.mkdtemp(prefix=f"{mode}_{sequence}_"))
    for t in range(count):
        compose_frame(entry, arrays, t, mode, gain, flicker_means, style_image).save(work / f"{t:05d}.png", compress_level=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{entry['id']}_{sequence}_{style.split('__')[0].lower()}_{mode}.mp4"
    crf = 18
    while True:  # size cap: the heat-map view is noisy and compresses badly, so raise CRF in steps of 4 until the file fits
        command = ["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", str(LOOPS - 1), "-framerate", str(FPS), "-i", str(work / "%05d.png"),
                   "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
        subprocess.run(command, check=True)
        if output.stat().st_size <= MAX_BYTES or crf >= 34:
            break
        crf += 4
    shutil.rmtree(work)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,size:stream=width,height,r_frame_rate,codec_name", "-of", "json", str(output)],
                           capture_output=True, text=True)
    info = json.loads(probe.stdout)
    report = {"file": str(output.relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output), "mode": mode, "sequence": sequence, "style": style,
              "frames": count, "duration_s": float(info["format"]["duration"]), "bytes": int(info["format"]["size"]),
              "resolution": f"{info['streams'][0]['width']}x{info['streams'][0]['height']}", "codec": info["streams"][0]["codec_name"], "crf": crf,
              "style_thumbnail": style_image is not None}
    report["sha256"] = sha256_of(output)
    if mode == "flicker":
        report["mean_abs_difference"] = {s: float(np.nanmean(v)) for s, v in flicker_means.items()}
    return report


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------------------------------------- poster
def poster_svg(entry: dict, frames_root: Path, out_dir: Path, t: int, mode: str = "grid", quality: int = 80, max_bytes: int = POSTER_MAX_BYTES,
               styles_dir: Path | None = None) -> dict:
    """One frame of a cell as a 1920 x 1080 SVG with the JPEG embedded as a data URI (text file, so it can live in the repository).

    The JPEG starts at ``quality`` and is lowered in steps of 5 until the SVG is below ``max_bytes``."""
    paths = frame_paths(entry, frames_root)
    arrays = {stream: [load_rgb(p) for p in files] for stream, files in paths.items()}
    style_image = load_style_image(entry["style"], styles_dir)
    canvas = compose_frame(entry, arrays, t, mode, 2.0, style_image=style_image)
    genre = entry["style"].split("__")[0].lower()
    output = out_dir / f"poster_{entry['id']}_{entry['sequence']}_{mode}.svg"
    while True:
        buffer = io.BytesIO()
        canvas.save(buffer, format="JPEG", quality=quality, optimize=True, subsampling="4:2:0")
        jpeg = buffer.getvalue()
        encoded = base64.b64encode(jpeg).decode("ascii")
        title = f"Poster frame t={t} of {output.stem.replace('poster_', '')} — DAVIS {entry['sequence']} × {short_style(entry['style'])}"
        desc = (f"Still frame {t} of the {mode} demo video ({entry['id']} cell). Streams: {', '.join(LABELS[s] for s in STREAMS)}. "
                f"E_warp: " + ", ".join(f"{LABELS[s]} {entry['warping_error'][s]:.5f}" for s in STREAMS) + f". JPEG quality {quality}, embedded as a data URI.")
        svg = ('<?xml version="1.0" encoding="UTF-8"?>\n'
               f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">\n'
               f'  <title>{escape(title)}</title>\n  <desc>{escape(desc)}</desc>\n'
               f'  <image x="0" y="0" width="{WIDTH}" height="{HEIGHT}" href="data:image/jpeg;base64,{encoded}"/>\n</svg>\n')
        if len(svg.encode()) <= max_bytes or quality <= 50:
            break
        quality -= 5
    out_dir.mkdir(parents=True, exist_ok=True)
    output.write_text(svg)
    return {"file": str(output.relative_to(ROOT)), "cell": entry["id"], "sequence": entry["sequence"], "style": entry["style"], "genre": genre, "mode": mode,
            "frame_index": t, "jpeg_quality": quality, "jpeg_bytes": len(jpeg), "svg_bytes": output.stat().st_size, "resolution": f"{WIDTH}x{HEIGHT}",
            "style_thumbnail": style_image is not None, "sha256": sha256_of(output)}


# ----------------------------------------------------------------------------------------------------------------------- readme
def write_readme(manifest: dict, out_dir: Path) -> Path:
    """README.md of the delivery directory: the video and poster tables (from the manifest) plus the reproduction steps."""
    lines = ["# Video style transfer demo (results/r3/video_demo)", "",
             f"Source: `{manifest['source_summary']}` (the `runs[]` of the video job), frames {manifest['frame_size'][1]}×{manifest['frame_size'][0]} PNG, "
             f"{manifest['fps']} fps, 30 frames looped {manifest['loops']} times. Cell selection rules and per-stream warping errors: `app/lab/demo_video_frames.json`.", "",
             "## mp4 (not in the repository)", "",
             "The mp4 files and the 300 source frames are not pushed to GitHub (text-only pushes, and they are large). Before the talk a team member copies the four files "
             "below into the media directory of the slides (path as given in `paper/slides/README`) and checks them against the sha256 values.", "",
             "Grid videos and posters: the legend card (bottom right) shows the style image of the cell as a 236 px thumbnail with its caption "
             "(\"style: Chardin, Portrait of a Young Girl (1777)\" / \"style: Rousseau, The Wedding Party\"), read from `results/r3/frames_demo/style/<style>.jpg` "
             "(the 512×512 file the job used); no frame is annotated. The flicker videos are the earlier render without the thumbnail.", "",
             "| File | Content | Duration | Resolution / codec | Bytes | crf | sha256 |", "|---|---|---|---|---|---|---|"]
    for video in manifest.get("videos", []):
        cell = next(c for c in manifest["cells"] if c["sequence"] == video["sequence"] and c["style"] == video["style"])
        what = ("side-by-side grid: input / SaMam / SaMam+blend / StyTR² / AdaIN; tile label = stream name + mean E_warp [current frame pair] + ×k of input; "
                "legend card with the style-image thumbnail" if video["mode"] == "grid"
                else "per-stream frame difference: heat map of mean\\|RGB Δ\\| between consecutive frames, ×2 gain (motion included, no flow compensation; illustration only)")
        what = f"{cell['id']} cell {video['sequence']} × {video['style'].split('__')[0]} — {what}"
        lines.append(f"| `{Path(video['file']).name}` | {what} | {video['duration_s']:.1f} s | {video['resolution']} {video['codec']} yuv420p | {video['bytes']:,} | "
                     f"{video.get('crf', '')} | `{video.get('sha256', '(not computed)')}` |")
    lines += ["", "## Poster SVG (in the repository)", "",
              "One frame of the grid version, embedded as a JPEG (base64 data URI) in a 1920×1080 SVG; used by the slides as the `video poster` and as the static fallback when the mp4 is missing.", "",
              "| File | Cell | Frame t | JPEG quality | JPEG bytes | SVG bytes | sha256 |", "|---|---|---|---|---|---|---|"]
    for poster in manifest.get("posters", []):
        lines.append(f"| `{Path(poster['file']).name}` | {poster['cell']} · {poster['sequence']} × {poster['style'].split('__')[0]} | {poster['frame_index']} | "
                     f"{poster['jpeg_quality']} | {poster['jpeg_bytes']:,} | {poster['svg_bytes']:,} | `{poster['sha256']}` |")
    lines += ["", "## Warping error of the two cells (from runs[]; lower = more stable)", "", "| Cell | Rule | " + " | ".join(LABELS[s] for s in STREAMS) + " |",
              "|---|---|" + "---|" * len(STREAMS)]
    for cell in manifest["cells"]:
        lines.append(f"| {cell['id']} · {cell['sequence']} × {cell['style'].split('__')[0]} | {cell['rule']} | "
                     + " | ".join(f"{cell['warping_error'][s]:.5f}" for s in STREAMS) + " |")
    lines += ["", "## Reproduction (CPU only, about 5 minutes)", "", "```", "python app/lab/demo_video.py select --summary results/r3/raw/lab-tern-03/artifacts/summary.json",
              "python app/lab/demo_video.py fetch  --kernel <owner>/<slug>          # the group's notebook account / slug of the video job; downloads only the 300 listed frames",
              "python app/lab/demo_video.py render --modes grid,flicker              # 4 mp4 files -> results/r3/video_demo/ (--styles: dir with <style>.jpg for the legend thumbnail)",
              "python app/lab/demo_video.py poster --cells typical:15,exception:20   # 2 poster SVGs (same --styles)",
              "python app/lab/demo_video.py readme                                   # this file (sha256 recomputed)", "```", "",
              "Requirements: python3 + Pillow + numpy, ffmpeg (libx264), the notebook platform's CLI + SDK (fetch step only), the Noto Sans SC font (glyph coverage for ², Δ, Õ); no torch, no GPU.", ""]
    path = out_dir / "README.md"
    path.write_text("\n".join(lines))
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_select = sub.add_parser("select")
    p_select.add_argument("--summary", type=Path, default=ROOT / "results/r3/raw/lab-tern-03/artifacts/summary.json")
    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("--kernel", required=True, help="<owner>/<slug> of the video job (the account name never enters this file)")
    p_fetch.add_argument("--dest", type=Path, default=ROOT / "results/r3/frames_demo")
    p_render = sub.add_parser("render")
    p_render.add_argument("--frames", type=Path, default=ROOT / "results/r3/frames_demo/frames")
    p_render.add_argument("--out", type=Path, default=ROOT / "results/r3/video_demo")
    p_render.add_argument("--modes", default="grid,flicker")
    p_render.add_argument("--styles", type=Path, default=ROOT / "results/r3/frames_demo/style", help="directory with <style>.jpg (512x512 style pool); missing -> no thumbnail")
    p_poster = sub.add_parser("poster")
    p_poster.add_argument("--frames", type=Path, default=ROOT / "results/r3/frames_demo/frames")
    p_poster.add_argument("--out", type=Path, default=ROOT / "results/r3/video_demo")
    p_poster.add_argument("--cells", default="typical:15,exception:20", help="<cell id>:<frame index>, comma separated")
    p_poster.add_argument("--quality", type=int, default=80)
    p_poster.add_argument("--styles", type=Path, default=ROOT / "results/r3/frames_demo/style")
    p_readme = sub.add_parser("readme")
    p_readme.add_argument("--out", type=Path, default=ROOT / "results/r3/video_demo")
    args = parser.parse_args()
    if args.command == "select":
        summary = json.loads(args.summary.read_text())
        chosen = select_cells(summary)
        write_manifest(args.summary, chosen)
        for entry in chosen:
            print(entry["id"], entry["sequence"], entry["style"], {s: round(v, 5) for s, v in entry["warping_error"].items()}, len(entry["frames"]), "frames")
        print("manifest", MANIFEST)
    elif args.command == "fetch":
        manifest = json.loads(MANIFEST.read_text())
        wanted = {f for cell in manifest["cells"] for f in cell["frames"]}
        report = fetch(args.kernel, args.dest, wanted)
        manifest["fetch"] = report
        MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
        print(report)
    elif args.command == "poster":
        manifest = json.loads(MANIFEST.read_text())
        reports = []
        for item in args.cells.split(","):
            cell_id, _, index = item.partition(":")
            entry = next(c for c in manifest["cells"] if c["id"] == cell_id)
            report = poster_svg(entry, args.frames, args.out, int(index), quality=args.quality, styles_dir=args.styles)
            reports.append(report)
            print(report)
        manifest["posters"] = reports
        MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    elif args.command == "readme":
        manifest = json.loads(MANIFEST.read_text())
        for video in manifest.get("videos", []):  # re-hash whatever is on disk so the README never lists a stale digest
            path = ROOT / video["file"]
            if path.exists():
                video["bytes"], video["sha256"] = path.stat().st_size, sha256_of(path)
        MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
        print("wrote", write_readme(manifest, args.out))
    else:
        manifest = json.loads(MANIFEST.read_text())
        videos = manifest.get("videos", [])
        for entry in manifest["cells"]:
            for mode in args.modes.split(","):
                started = time.time()
                report = render_cell(entry, args.frames, args.out, mode, styles_dir=args.styles)
                report["render_seconds"] = round(time.time() - started, 1)
                print(report)
                for k, old in enumerate(videos):  # re-rendering a subset of the modes keeps the other entries
                    if old["file"] == report["file"]:
                        videos[k] = report
                        break
                else:
                    videos.append(report)
        manifest["videos"] = videos
        MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
