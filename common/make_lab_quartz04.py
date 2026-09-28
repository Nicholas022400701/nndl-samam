#!/usr/bin/env python3
"""Generate the lab-quartz-04 notebook: four networks on the publicly released 20 x 40 evaluation images.

The image source is the ``data/cnt`` and ``data/sty`` folders of github.com/jiwoogit/StyleID, cloned inside the
kernel. If the counts are not 20 + 40 the job aborts with an explicit summary; no substitute images are used.
Reuses the shared runtime / model / metric modules exactly as lab-quartz-02 did.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_lab_quartz02 as q2  # noqa: E402  (same directory)

MARKDOWN_INTRO = """# Lab Quartz 04

This notebook evaluates four arbitrary style transfer networks with released weights on one publicly available evaluation set: the twenty photographs and forty paintings that a diffusion-based style-injection repository ships for its quantitative comparison. The images are cloned from that repository inside the notebook, counted and hashed before anything else runs, and the job stops if the counts are not twenty and forty. Every network stylises all 800 pairs with the same preprocessing, the outputs are stored as PNG files and scored with the shared metric suite, and the forty paintings serve as the FID reference set. Three questions are fixed before the run: whether the state-space network with the released patch-8 weights lands within a stated tolerance of its published row, whether the transformer network lands within tolerance of its published row, and whether the differences between our numbers and the published rows share a sign across networks. The three readings of the outcome are written down in the job module before the run.
"""

JOB_SOURCE = r'''"""Four networks on a publicly released 20 x 40 evaluation set, same preprocessing, per-pair and set-level metrics.

The photographs and paintings come from the data folders of one public repository and are cloned inside the
kernel. Counts and MD5 sums are recorded first; the job aborts if the counts differ from 20 + 40. Each network
stylises the 800 pairs at 512 x 512 (short-side resize + centre crop), the PNG outputs are scored with the shared
metric suite (VGG content / style distances, LPIPS, SSIM, CFSD per pair; FID and ArtFID against the 40 paintings)
and the results are compared with the published rows under a tolerance that is fixed here, before the run.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torchvision.utils import make_grid, save_image

from lab import environment
from lab.environment import ARTIFACT_DIR, INPUT_ROOT, TMP_ROOT, describe_environment, run_command, short_path, write_json
from lab.metrics_suite import load_square, evaluate_directory
from lab.style_models import build_model

logger = logging.getLogger("styleid_eval")
RESOLUTION = 512
IMAGE_REPOSITORY = "https://github.com/jiwoogit/StyleID"
IMAGE_REPOSITORY_PIN = "d4ea655"  # README revision that documents the 20 + 40 evaluation images.
EXPECTED_COUNTS = {"content": 20, "style": 40}
NETWORK_ORDER = ("samam_x8", "stytr2", "adain", "samam_x4")  # The two criterion networks run first.
WRAPPER = {"samam_x8": "samam", "samam_x4": "samam", "adain": "adain", "stytr2": "stytr2"}
CHECKPOINT_KEY = {"samam_x8": "samam_x8", "samam_x4": "samam_x4"}
LABELS = {"adain": "adaptive instance normalisation, released decoder",
          "stytr2": "transformer network, released iteration 160000 weights",
          "samam_x8": "state-space network, released patch-8 weights",
          "samam_x4": "state-space network, released patch-4 weights"}
WEIGHT_KEYS = ("samam_x8", "samam_x4", "vgg", "art_inception", "adain_decoder", "stytr2_embedding",
               "stytr2_transformer", "stytr2_decoder")
START_DEADLINE = 2400.0  # No further network is started after this many seconds.
METRIC_DEADLINE = 3300.0  # The metric suite stops scoring pairs after this many seconds.
GRID_PAIRS = ((0, 0), (7, 13), (14, 27))  # (content index, painting index) shown in the comparison grid.

# Published Table 1 rows (LPIPS, FID, ArtFID, CFSD) of the state-space paper for its own model and for the
# transformer baseline, and the transformer row of the repository that published the images (its own Table 1).
PAPER_ROWS = {"samam": {"lpips_alex": 0.3884, "fid": 17.946, "art_fid": 26.305, "cfsd": 0.2703},
              "stytr2": {"lpips_alex": 0.4992, "fid": 25.204, "art_fid": 39.285, "cfsd": 0.4226}}
IMAGE_SOURCE_ROWS = {"stytr2": {"lpips_alex": 0.5445, "fid": 18.890, "art_fid": 30.720, "cfsd": 0.3011}}
PAPER_ROW_OF = {"samam_x8": "samam", "samam_x4": "samam", "stytr2": "stytr2"}
TOLERANCE = {"lpips_alex": 0.02, "fid": 2.0, "art_fid": 3.0}  # "close" means all three within tolerance; CFSD is reported, not judged.
CRITERIA = {
    "i": "samam_x8 lands within tolerance of the published state-space row (LPIPS 0.3884, FID 17.946, ArtFID 26.305)",
    "ii": "stytr2 lands within tolerance of the published transformer row (LPIPS 0.4992, FID 25.204, ArtFID 39.285)",
    "iii": "the sign of (ours - published) is the same for samam_x8 and stytr2 on each of LPIPS, FID and ArtFID",
    "tolerance": TOLERANCE,
    "readings": {"both_close": "the image source explains the earlier gap",
                 "only_stytr2_close": "the released patch-8 weights differ from the reported model (weights)",
                 "neither_close": "another protocol detail remains",
                 "only_samam_close": "unexpected: the state-space row reproduces but the transformer row does not; check the transformer weights and protocol"},
    "secondary": "stytr2 against the transformer row of the repository that published the images (same images, its own pipeline)",
    "x4": "samam_x4 is reported against the same published state-space row; if x4 is close while x8 is not, the reported model is closer to the patch-4 release"}


def find_input(name: str, max_depth: int = 6) -> Path:
    """Locate a file or directory by name under the input root without assuming the mount layout."""
    for depth in range(1, max_depth + 1):
        pattern = "/".join(["*"] * (depth - 1) + [name])
        hits = sorted(INPUT_ROOT.glob(pattern))
        if hits:
            logger.info("found %s at %s", name, short_path(hits[0]))
            return hits[0]
    raise FileNotFoundError(f"{name} not found under {INPUT_ROOT}")


def synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})


def fetch_images() -> tuple[Path, Path, dict]:
    """Clone the image repository, verify the counts, record names / MD5 / sizes and copy the files under unique stems."""
    target = TMP_ROOT / "image_source"
    if not target.exists():
        clone = run_command(["git", "clone", "-q", IMAGE_REPOSITORY, str(target)], timeout=900)
        if clone.returncode:
            raise RuntimeError(f"clone of the image repository failed: {clone.stderr[-300:]}")
        checkout = run_command(["git", "-C", str(target), "checkout", "-q", IMAGE_REPOSITORY_PIN])
        if checkout.returncode:
            logger.warning("pinned revision not checked out (%s); staying on the default branch", checkout.stderr[-200:])
    head = run_command(["git", "-C", str(target), "rev-parse", "HEAD"]).stdout.strip()
    sources = {"content": list_images(target / "data" / "cnt"), "style": list_images(target / "data" / "sty")}
    record = {"repository": IMAGE_REPOSITORY, "pinned": IMAGE_REPOSITORY_PIN, "head_commit": head,
              "counts": {group: len(paths) for group, paths in sources.items()}, "expected_counts": EXPECTED_COUNTS,
              "files": {}}
    for group, paths in sources.items():
        rows = []
        for path in paths:
            with Image.open(path) as image:
                width, height = image.size
            rows.append({"name": path.name, "md5": md5_of(path), "width": width, "height": height, "bytes": path.stat().st_size})
        record["files"][group] = rows
    record["all_512_square"] = all(row["width"] == 512 and row["height"] == 512 for group in record["files"] for row in record["files"][group])
    if record["counts"] != EXPECTED_COUNTS:
        record["status"] = "aborted: image counts differ from the expected 20 + 40"
        return target, target, record
    record["status"] = "ok"
    # Copy under unique stems: the metric suite caches sources by stem, and both folders use 00, 01, ... names.
    content_root, style_root = TMP_ROOT / "eval_images" / "content", TMP_ROOT / "eval_images" / "style"
    for root, group, prefix in ((content_root, "content", "cnt"), (style_root, "style", "sty")):
        root.mkdir(parents=True, exist_ok=True)
        for path in sources[group]:
            shutil.copy2(path, root / f"{prefix}_{path.stem}{path.suffix.lower()}")
    return content_root, style_root, record


@torch.no_grad()
def run_pair(model, wrapper: str, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    """One stylised image; the state-space wrappers use the upstream two-input forward, the others the cached style branch."""
    if wrapper == "samam":
        return model.forward_full(content, style).clamp(0, 1)
    return model.stylize(content)


def stylise_all(model, wrapper: str, contents: list, styles: list, output_dir: Path, device: torch.device) -> dict:
    """Stylise every pair, save PNG files named <content>__<painting>.png and time the forward passes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    first_style = load_square(styles[0][1], RESOLUTION).to(device)
    if wrapper != "samam":
        model.set_style(first_style)
    for _ in range(2):
        run_pair(model, wrapper, contents[0][1].to(device), first_style)  # Warm-up so that timings are representative.
    synchronise(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seconds: list = []
    started = time.time()
    for style_index, (style_stem, style_path) in enumerate(styles):
        style = load_square(style_path, RESOLUTION).to(device)
        if wrapper != "samam":
            model.set_style(style)
        for content_stem, content in contents:
            content = content.to(device)
            synchronise(device)
            tick = time.perf_counter()
            output = run_pair(model, wrapper, content, style)
            synchronise(device)
            seconds.append(time.perf_counter() - tick)
            save_image(output.cpu(), str(output_dir / f"{content_stem}__{style_stem}.png"))
        if (style_index + 1) % 10 == 0:
            logger.info("%d/%d paintings, %.0f s", style_index + 1, len(styles), time.time() - started)
    return {"n_pairs": len(seconds), "forward_seconds_mean": statistics.fmean(seconds),
            "forward_seconds_median": statistics.median(seconds), "wall_seconds": round(time.time() - started, 1),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None}


def build_guarded(wrapper: str, repositories: dict, weights: dict, device: torch.device, checkpoint: Optional[str],
                  use_cuda_scan: bool) -> tuple:
    """Build one wrapper while protecting CUDA_VISIBLE_DEVICES.

    One upstream repository overwrites that variable at import time (models/transformer.py sets it to "2, 3");
    the CUDA runtime is already initialised so kernels keep running, but torch.cuda.device_count() re-parses the
    variable and returns 0, which breaks every later torch.load(map_location="cuda"). The variable is restored to
    its previous state right after the build and the device count is asserted, so a failure surfaces immediately.
    """
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        model = build_model(wrapper, repositories, weights, device, samam_checkpoint=checkpoint, use_cuda_scan=use_cuda_scan)
    finally:
        after = os.environ.get("CUDA_VISIBLE_DEVICES")
        if before is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = before
    count = torch.cuda.device_count() if device.type == "cuda" else 1
    guard = {"visible_devices_before": before, "visible_devices_after_import": after,
             "restored": os.environ.get("CUDA_VISIBLE_DEVICES") == before, "device_count_after_build": count}
    if after != before:
        logger.warning("%s import changed CUDA_VISIBLE_DEVICES from %r to %r; restored", wrapper, before, after)
    if device.type == "cuda" and count < 1:
        raise RuntimeError(f"torch.cuda.device_count() is {count} after building {wrapper}; CUDA_VISIBLE_DEVICES became {after!r}")
    return model, guard


def evaluate_network(key: str, repositories: dict, weights: dict, device: torch.device, use_cuda_scan: bool,
                     contents: list, styles: list, eval_list: Path, content_root: Path, style_root: Path,
                     metric_deadline: float) -> dict:
    """Build one network, stylise the 800 pairs and score the directory with the shared metric suite."""
    output_dir = TMP_ROOT / "stylised" / key
    wrapper = WRAPPER[key]
    checkpoint = weights[CHECKPOINT_KEY[key]] if key in CHECKPOINT_KEY else None
    model, guard = build_guarded(wrapper, repositories, weights, device, checkpoint, use_cuda_scan)
    entry = {"label": LABELS[key], "parameters_m": round(model.parameter_count() / 1e6, 3),
             "load_report": getattr(model, "load_report", None), "cuda_guard": guard}
    entry["stylise"] = stylise_all(model, wrapper, contents, styles, output_dir, device)
    logger.info("%s stylised: %s", key, entry["stylise"])
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    try:
        metrics = evaluate_directory(str(output_dir), str(content_root), str(style_root), weights["vgg"], RESOLUTION,
                                     list_path=str(eval_list), device=str(device), art_inception_path=weights["art_inception"],
                                     with_cfsd=True, deadline=metric_deadline)
    except Exception as error:  # noqa: BLE001
        logger.exception("%s: the metric suite failed", key)
        entry["metrics_error"] = repr(error)[:400]
        return entry
    write_json(ARTIFACT_DIR / f"pairs_{key}.json", metrics["rows"])
    entry["metrics"] = {name: metrics[name] for name in ("n", "partial", "aggregate", "set_level", "seconds") if name in metrics}
    logger.info("%s scored: n=%d partial=%s set_level=%s", key, metrics["n"], metrics["partial"], metrics.get("set_level"))
    return entry


def mean_of(entry: dict, key: str) -> Optional[float]:
    aggregate = entry.get("metrics", {}).get("aggregate", {})
    return aggregate[key]["mean"] if key in aggregate else None


def headline(entry: dict) -> dict:
    """The four published metrics plus our extras, as plain floats or None."""
    set_level = entry.get("metrics", {}).get("set_level", {})
    return {"lpips_alex": mean_of(entry, "lpips_alex"), "fid": set_level.get("fid"), "art_fid": set_level.get("art_fid"),
            "cfsd": mean_of(entry, "cfsd"), "ssim": mean_of(entry, "ssim"), "content_upstream": mean_of(entry, "content_upstream"),
            "style_upstream": mean_of(entry, "style_upstream"), "n": entry.get("metrics", {}).get("n"),
            "partial": entry.get("metrics", {}).get("partial")}


def closeness(ours: dict, reference: dict) -> dict:
    """Signed differences to a published row and the tolerance verdict fixed before the run."""
    deltas = {name: ours[name] - reference[name] for name in reference if ours.get(name) is not None}
    within = {name: abs(deltas[name]) <= TOLERANCE[name] for name in TOLERANCE if name in deltas}
    return {"reference": reference, "deltas": deltas, "within_tolerance": within,
            "close": len(within) == len(TOLERANCE) and all(within.values())}


def sign(value: Optional[float]) -> Optional[int]:
    if value is None:
        return None
    return (value > 0) - (value < 0)


def judge(summary: dict) -> dict:
    """Apply the pre-registered criteria to whatever networks finished."""
    rows = {key: headline(entry) for key, entry in summary["networks"].items() if "metrics" in entry}
    result = {"headline": rows, "closeness_to_paper_rows": {}, "closeness_to_image_source_rows": {}}
    for key, row in rows.items():
        if key in PAPER_ROW_OF:
            result["closeness_to_paper_rows"][key] = closeness(row, PAPER_ROWS[PAPER_ROW_OF[key]])
        if key in IMAGE_SOURCE_ROWS:
            result["closeness_to_image_source_rows"][key] = closeness(row, IMAGE_SOURCE_ROWS[key])
    x8 = result["closeness_to_paper_rows"].get("samam_x8")
    tr = result["closeness_to_paper_rows"].get("stytr2")
    result["i_samam_x8_close"] = None if x8 is None else x8["close"]
    result["ii_stytr2_close"] = None if tr is None else tr["close"]
    if x8 is not None and tr is not None:
        signs = {name: {"samam_x8": sign(x8["deltas"].get(name)), "stytr2": sign(tr["deltas"].get(name))} for name in TOLERANCE}
        result["iii_signs"] = signs
        result["iii_sign_consistent"] = {name: pair["samam_x8"] == pair["stytr2"] for name, pair in signs.items()}
        if x8["close"] and tr["close"]:
            reading = "both_close"
        elif tr["close"]:
            reading = "only_stytr2_close"
        elif x8["close"]:
            reading = "only_samam_close"
        else:
            reading = "neither_close"
        result["reading"] = {"case": reading, "text": CRITERIA["readings"][reading]}
    x4 = result["closeness_to_paper_rows"].get("samam_x4")
    if x4 is not None:
        result["x4_close"] = x4["close"]
    return result


def fmt(value: Optional[float], digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def write_report(summary: dict) -> None:
    rows = ["| network | LPIPS | FID | ArtFID | CFSD | SSIM | content | style | forward s | peak MB | params M | n |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in NETWORK_ORDER:
        entry = summary["networks"].get(key)
        if not entry or "metrics" not in entry:
            continue
        row, sty = headline(entry), entry.get("stylise", {})
        rows.append(f"| {key} | {fmt(row['lpips_alex'], 4)} | {fmt(row['fid'], 2)} | {fmt(row['art_fid'], 2)} | {fmt(row['cfsd'], 4)} | "
                    f"{fmt(row['ssim'], 3)} | {fmt(row['content_upstream'], 3)} | {fmt(row['style_upstream'], 3)} | "
                    f"{fmt(sty.get('forward_seconds_mean'), 3)} | {fmt(sty.get('peak_memory_mb'), 0)} | {fmt(entry.get('parameters_m'), 3)} | {row['n']} |")
    for name, ref in PAPER_ROWS.items():
        rows.append(f"| published {name} | {ref['lpips_alex']:.4f} | {ref['fid']:.3f} | {ref['art_fid']:.3f} | {ref['cfsd']:.4f} | - | - | - | - | - | - | 800 |")
    for name, ref in IMAGE_SOURCE_ROWS.items():
        rows.append(f"| image-source table {name} | {ref['lpips_alex']:.4f} | {ref['fid']:.3f} | {ref['art_fid']:.3f} | {ref['cfsd']:.4f} | - | - | - | - | - | - | 800 |")
    with open(ARTIFACT_DIR / "table.md", "w") as handle:
        handle.write("\n".join(rows) + "\n")
    verdict = summary.get("criteria_result", {})
    lines = ["# Four networks on the public 20 x 40 evaluation images", "",
             f"Image source: {summary['image_source'].get('repository')} @ {summary['image_source'].get('head_commit', '')[:12]}, "
             f"counts {summary['image_source'].get('counts')}, all 512 x 512: {summary['image_source'].get('all_512_square')}.", "",
             "## Criteria (fixed before the run)", ""]
    for name in ("i", "ii", "iii"):
        lines.append(f"- ({name}) {CRITERIA[name]}")
    lines += [f"- tolerance: {TOLERANCE}", "", "## Result", "",
              f"- (i) samam_x8 close: {verdict.get('i_samam_x8_close')}",
              f"- (ii) stytr2 close: {verdict.get('ii_stytr2_close')}",
              f"- (iii) sign consistent per metric: {verdict.get('iii_sign_consistent')}",
              f"- reading: {verdict.get('reading')}",
              f"- samam_x4 close to the same published row: {verdict.get('x4_close')}", ""]
    for key, close in verdict.get("closeness_to_paper_rows", {}).items():
        lines.append(f"- {key} vs published: deltas {{{', '.join(f'{k}: {v:+.4f}' for k, v in close['deltas'].items())}}}")
    for key, close in verdict.get("closeness_to_image_source_rows", {}).items():
        lines.append(f"- {key} vs image-source table: deltas {{{', '.join(f'{k}: {v:+.4f}' for k, v in close['deltas'].items())}}}")
    lines += ["", "## Table", ""] + rows + [""]
    if summary["notes"]:
        lines += ["## Notes", ""] + [f"- {note}" for note in summary["notes"]] + [""]
    with open(ARTIFACT_DIR / "report.md", "w") as handle:
        handle.write("\n".join(lines) + "\n")


def write_grid(contents: list, styles: list, content_root: Path, style_root: Path) -> Optional[str]:
    """A small JPEG grid: photograph, painting, then one column per finished network."""
    tiles = []
    finished = [key for key in NETWORK_ORDER if (TMP_ROOT / "stylised" / key).is_dir()]
    for content_index, style_index in GRID_PAIRS:
        content_stem, style_stem = contents[content_index][0], styles[style_index][0]
        tiles.append(load_square(str(content_root / f"{content_stem}.png"), 256) if (content_root / f"{content_stem}.png").exists()
                     else contents[content_index][1][:, :, ::2, ::2])
        tiles.append(load_square(styles[style_index][1], 256))
        for key in finished:
            path = TMP_ROOT / "stylised" / key / f"{content_stem}__{style_stem}.png"
            tiles.append(load_square(str(path), 256) if path.exists() else torch.zeros(1, 3, 256, 256))
    grid = make_grid(torch.cat(tiles), nrow=2 + len(finished), padding=2)
    target = ARTIFACT_DIR / "comparison_grid.jpg"
    save_image(grid, str(target))
    return target.name


def main() -> dict:
    environment.configure_logging()
    started = time.time()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resolution": RESOLUTION,
                     "protocol": "public 20 x 40 evaluation images; short-side resize + centre crop to 512 for photograph and "
                                 "painting; PNG outputs; FID/ArtFID against the 40 paintings; per-pair VGG, LPIPS (AlexNet), SSIM, CFSD",
                     "environment": describe_environment(), "criteria": CRITERIA, "notes": [], "networks": {}}
    # describe_environment() initialised CUDA; query the device count now so torch caches the true value before any
    # upstream import can touch CUDA_VISIBLE_DEVICES, and record both for the log.
    summary["environment"]["visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    summary["environment"]["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0

    def save() -> None:
        summary["elapsed_seconds"] = round(time.time() - started, 1)
        write_json(ARTIFACT_DIR / "summary.json", summary)

    content_root, style_root, summary["image_source"] = fetch_images()
    save()
    if summary["image_source"]["status"] != "ok":
        logger.error("aborting: %s", summary["image_source"])
        raise RuntimeError(summary["image_source"]["status"])
    if not summary["image_source"]["all_512_square"]:
        summary["notes"].append("not every source image is 512 x 512; the short-side resize + centre crop differs from a plain centre crop")

    summary["mamba_kernels"] = environment.install_mamba_kernels()
    repositories = environment.clone_repositories(["SaMam", "StyTR-2", "pytorch-AdaIN"])
    weights = {key: str(find_input(environment.WEIGHT_FILES[key])) for key in WEIGHT_KEYS}
    summary["inputs"] = {"content_root": short_path(content_root), "style_root": short_path(style_root),
                         "weights": {key: short_path(path) for key, path in weights.items()}}
    content_files = sorted(path.name for path in content_root.iterdir())
    style_files = sorted(path.name for path in style_root.iterdir())
    eval_list = TMP_ROOT / "eval_list.json"
    write_json(eval_list, {"content": {"files": content_files}, "style": {"files": style_files}})
    summary["inputs"]["eval_list"] = {"content": content_files, "style": style_files}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    contents = [(Path(name).stem, load_square(str(content_root / name), RESOLUTION)) for name in content_files]
    styles = [(Path(name).stem, str(style_root / name)) for name in style_files]
    save()

    for key in NETWORK_ORDER:
        if time.time() - started > START_DEADLINE:
            summary["notes"].append(f"{key} skipped by the time box after {round(time.time() - started)} s")
            continue
        try:
            summary["networks"][key] = evaluate_network(key, repositories, weights, device, summary["mamba_kernels"]["ok"],
                                                        contents, styles, eval_list, content_root, style_root,
                                                        started + METRIC_DEADLINE)
        except Exception as error:  # noqa: BLE001
            logger.exception("%s failed", key)
            summary["networks"][key] = {"label": LABELS[key], "error": repr(error)[:400]}
            summary["notes"].append(f"{key} failed: {repr(error)[:200]}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        summary["criteria_result"] = judge(summary)
        save()

    try:
        summary["comparison_grid"] = write_grid(contents, styles, content_root, style_root)
    except Exception as error:  # noqa: BLE001
        summary["notes"].append(f"comparison grid failed: {repr(error)[:200]}")
    write_report(summary)
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    logger.info("done in %.0f s; criteria: %s", time.time() - started,
                {k: summary["criteria_result"].get(k) for k in ("i_samam_x8_close", "ii_stytr2_close", "iii_sign_consistent", "reading")})
    return summary
'''

CELL_RUN = '''import sys

sys.path.insert(0, "/kaggle/tmp")
from lab import styleid_eval  # noqa: E402

summary = styleid_eval.main()
'''


def cell(kind: str, source: str) -> dict:
    lines = source.splitlines(keepends=True)
    entry = {"cell_type": kind, "id": uuid.uuid5(uuid.NAMESPACE_URL, source[:200] + str(len(source))).hex[:8],
             "metadata": {}, "source": lines}
    if kind == "code":
        entry.update({"execution_count": None, "outputs": []})
    return entry


def writefile(name: str, source: str) -> str:
    return f"%%writefile /kaggle/tmp/lab/{name}\n" + source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-dir", default="train/lab")
    parser.add_argument("--app-lab-dir", default="app/lab")
    parser.add_argument("--out", default="common/kernels/lab-quartz-04/main.ipynb")
    args = parser.parse_args()
    lab, app_lab = Path(args.lab_dir), Path(args.app_lab_dir)
    cells = [
        cell("markdown", MARKDOWN_INTRO),
        cell("code", q2.CELL_PIP),
        cell("code", q2.CELL_MKDIR),
        cell("code", writefile("__init__.py", q2.INIT_SOURCE)),
        cell("code", writefile("environment.py", (app_lab / "environment.py").read_text())),
        cell("code", writefile("style_models.py", (app_lab / "style_models.py").read_text())),
        cell("code", writefile("inception_artfid.py", (lab / "inception_artfid.py").read_text())),
        cell("code", writefile("metrics_suite.py", (lab / "metrics_suite.py").read_text())),
        cell("code", writefile("styleid_eval.py", JOB_SOURCE)),
        cell("code", CELL_RUN),
    ]
    notebook = {"cells": cells,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False))
    Path(out.parent.parent.parent / "tmp_styleid_eval_preview.py").write_text(JOB_SOURCE) if False else None
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(cells)} cells); job module {len(JOB_SOURCE)} chars")


if __name__ == "__main__":
    main()
