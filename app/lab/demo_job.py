"""Visual demonstration of the state-space style transfer network.

A few content images and style images from the attached subset are stylised at three resolutions with
the released weights and with two checkpoints of a short training run. The outputs are arranged in
comparison grids (one overview per resolution plus a full-resolution sample), and every stylisation is
timed once for the two-input forward and once for the content path with a cached style embedding. VGG
content and style distances of the training objective are computed for each output so that the visual
impression can be checked against numbers. Grids are JPEG files in ``artifacts/grids``; the timing rows,
the per-model means and the checkpoint provenance are written to ``artifacts/summary.json``.
"""
from __future__ import annotations

import logging
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from lab import environment as env
from lab.metrics_suite import VggFeatures, vgg_metrics
from lab.style_models import SamamModel

log = logging.getLogger("demo_job")
CHECKPOINTS = {"official_x8": ("samam_x8", None), "short_run_step_6675": (None, "model_only.pt"),
               "short_run_step_2000": (None, "step_002000_model_only.pt")}
LABELS = {"official_x8": "official", "short_run_step_6675": "step 6675", "short_run_step_2000": "step 2000"}


@dataclass
class DemoConfig:
    """Selection of images and the layout of the grids."""

    content_count: int = 4
    style_count: int = 3
    resolutions: tuple[int, ...] = (256, 512, 1024)
    style_resolution: int = 512
    seed: int = 7
    tile_width: int = 192
    grid_quality: int = 88
    full_resolution_samples: int = 2


def load_square(path: Path, resolution: int) -> torch.Tensor:
    """Resize the short side and centre-crop to a square, as the upstream test script does."""
    image = Image.open(path).convert("RGB")
    return TF.to_tensor(TF.center_crop(TF.resize(image, resolution, antialias=True), resolution)).unsqueeze(0)


def to_pil(x: torch.Tensor) -> Image.Image:
    array = (x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    return Image.fromarray(array)


def grid(rows: list[list[torch.Tensor]], column_labels: list[str], row_labels: list[str], tile_width: int) -> Image.Image:
    """Lay out tensors row by row with a label line above each row and a column header."""
    label_height = 18
    tile_height = tile_width
    width = tile_width * len(column_labels)
    height = label_height + len(rows) * (tile_height + label_height)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    for column, label in enumerate(column_labels):
        draw.text((column * tile_width + 4, 2), label, fill="black")
    for row_index, (row, row_label) in enumerate(zip(rows, row_labels)):
        top = label_height + row_index * (tile_height + label_height)
        draw.text((4, top + 2), row_label, fill="gray")
        for column, tensor in enumerate(row):
            thumb = to_pil(tensor).resize((tile_width, tile_height), Image.LANCZOS)
            canvas.paste(thumb, (column * tile_width, top + label_height))
    return canvas


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(function, device: torch.device) -> tuple[torch.Tensor, float]:
    """Run a callable once and return its result together with the elapsed milliseconds."""
    synchronize(device)
    started = time.perf_counter()
    result = function()
    synchronize(device)
    return result, 1000 * (time.perf_counter() - started)


def choose_images(directory: Path, count: int, seed: int) -> list[Path]:
    files = sorted(directory.glob("*.jpg")) + sorted(directory.glob("*.png"))
    return random.Random(seed).sample(files, count)


def build_models(upstream: Path, weights: dict[str, str], device: torch.device,
                 use_cuda_scan: bool) -> tuple[dict[str, SamamModel], dict[str, dict]]:
    """Load the released weights strictly and the short-run checkpoints leniently, recording what was found.

    Returns the usable models and a report for every checkpoint, including the ones that were skipped.
    """
    models: dict[str, SamamModel] = {}
    reports: dict[str, dict] = {}
    for name, (weight_key, file_name) in CHECKPOINTS.items():
        path = weights[weight_key] if weight_key else env.find_file(file_name, must_exist=False)
        if path is None:
            log.warning("%s: %s is not attached; skipped", name, file_name)
            reports[name] = {"status": "missing", "checkpoint": file_name}
            continue
        try:
            model = SamamModel(upstream, str(path), device, patch_size=8, use_cuda_scan=use_cuda_scan,
                               strict=weight_key is not None)
        except Exception as error:  # a short-run checkpoint of another variant has differently shaped tensors
            log.error("%s: %s could not be loaded (%s); skipped", name, file_name, str(error)[:200])
            reports[name] = {"status": "incompatible", "checkpoint": env.short_path(path), "error": str(error)[:300]}
            continue
        report = model.load_report
        report.update({"checkpoint": env.short_path(path), "variant": model.hyper_parameters.get("variant", "base"),
                       "parameters": model.parameter_count(), "status": "loaded"})
        reports[name] = report
        if report["missing_keys"]:
            log.error("%s: %d missing tensors, the checkpoint does not match the network; skipped", name, report["missing_keys"])
            report["status"] = "incompatible"
            continue
        log.info("%s: step %s, variant %s, %d unexpected tensors", name, report["global_step"], report["variant"],
                 report["unexpected_keys"])
        models[name] = model
    return models, reports


def main(config: Optional[DemoConfig] = None) -> dict:
    """Run the demonstration and write ``artifacts/summary.json``."""
    config = config or DemoConfig()
    env.configure_logging()
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env.check_cuda_state(log, "at start")
    grid_dir = env.ARTIFACT_DIR / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    mamba = env.install_mamba_kernels()
    repositories = env.clone_repositories(["SaMam"])
    weights = env.weight_paths(["samam_x8", "vgg"])
    content_dir = env.find_directory("**/data512/content")
    style_dir = env.find_directory("**/data512/style")
    if content_dir is None or style_dir is None:
        raise FileNotFoundError("the content or the style images are not attached")
    contents = choose_images(content_dir, config.content_count, config.seed)
    styles = choose_images(style_dir, config.style_count, config.seed + 1)
    models, load_reports = build_models(repositories["SaMam"], weights, device, mamba["ok"])
    if not models:
        raise RuntimeError("no checkpoint could be loaded")
    vgg = VggFeatures(weights["vgg"]).to(device)
    summary: dict = {"job": "demo", "environment": env.describe_environment(), "cuda_selective_scan": mamba,
                     "upstream_commit": env.REPOSITORIES["SaMam"][1], "config": asdict(config),
                     "inputs": {"content": [env.short_path(p) for p in contents], "style": [env.short_path(p) for p in styles]},
                     "models": load_reports, "rows": [], "grids": []}
    summary_path = env.ARTIFACT_DIR / "summary.json"
    model_names = list(models)
    style_tensors = [load_square(path, config.style_resolution).to(device) for path in styles]

    for resolution in config.resolutions:
        content_tensors = [load_square(path, resolution).to(device) for path in contents]
        outputs: dict[tuple[str, int, int], torch.Tensor] = {}
        for name, model in models.items():
            model.forward_full(content_tensors[0], style_tensors[0])
            for style_index, style in enumerate(style_tensors):
                for content_index, content in enumerate(content_tensors):
                    output, full_ms = timed(lambda: model.forward_full(content, style), device)
                    model.set_style(style)
                    _, content_ms = timed(lambda: model.stylize(content), device)
                    row = {"model": name, "resolution": resolution, "content": contents[content_index].stem,
                           "style": styles[style_index].stem, "full_ms": full_ms, "content_only_ms": content_ms}
                    row.update({key: value for key, value in vgg_metrics(vgg, output, content, style).items()
                                if key in ("content_upstream", "style_upstream")})
                    summary["rows"].append(row)
                    outputs[(name, style_index, content_index)] = output
            synchronize(device)
        columns = ["content"] + [f"style {s + 1}: {LABELS[name]}" for s in range(len(styles)) for name in model_names]
        rows = []
        for content_index, content in enumerate(content_tensors):
            rows.append([content] + [outputs[(name, s, content_index)] for s in range(len(styles)) for name in model_names])
        header = [torch.ones_like(content_tensors[0])] + [style_tensors[s] for s in range(len(styles)) for _ in model_names]
        image = grid([header] + rows, columns, ["styles"] + [f"content {i + 1}" for i in range(len(rows))], config.tile_width)
        file_name = f"overview_{resolution}.jpg"
        image.save(grid_dir / file_name, quality=config.grid_quality)
        summary["grids"].append({"file": f"grids/{file_name}", "resolution": resolution, "pixels": image.size})
        if resolution == max(config.resolutions) and "official_x8" in models:
            for sample in range(min(config.full_resolution_samples, len(contents))):
                file_name = f"full_{resolution}_{contents[sample].stem}_{styles[0].stem}.jpg"
                to_pil(outputs[("official_x8", 0, sample)]).save(grid_dir / file_name, quality=90)
                summary["grids"].append({"file": f"grids/{file_name}", "resolution": resolution, "model": "official_x8"})
        del outputs, content_tensors
        if device.type == "cuda":
            torch.cuda.empty_cache()
        env.write_json(summary_path, summary)
        log.info("resolution %d done after %.0f s", resolution, time.time() - started)

    table: dict[str, dict] = {}
    for name in model_names:
        for resolution in config.resolutions:
            rows = [row for row in summary["rows"] if row["model"] == name and row["resolution"] == resolution]
            if rows:
                table.setdefault(name, {})[str(resolution)] = {
                    key: statistics.fmean(row[key] for row in rows)
                    for key in ("full_ms", "content_only_ms", "content_upstream", "style_upstream")}
                table[name][str(resolution)]["n"] = len(rows)
    summary["table"] = table
    summary["elapsed_seconds"] = round(time.time() - started, 1)
    env.write_json(summary_path, summary)
    for name, per_resolution in table.items():
        for resolution, values in per_resolution.items():
            log.info("%-20s %4s px: full %.1f ms, content only %.1f ms, content %.3f, style %.3f", name, resolution,
                     values["full_ms"], values["content_only_ms"], values["content_upstream"], values["style_upstream"])
    return summary
