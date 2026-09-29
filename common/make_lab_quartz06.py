#!/usr/bin/env python3
"""Generate the lab-quartz-06 notebook: the four networks of lab-quartz-04 on the same public 20 x 40 evaluation
images, but under the content-256 variant that lab-quartz-05 found (content resized to 256, style shorter side 256
without crop, outputs and metrics at 256), all four in one session so that the paired and set-level comparisons are
like for like. Three questions are fixed before the run: (i) whether the paired LPIPS advantage of the patch-8
weights over the transformer and the AdaIN baselines is kept at 256, (ii) whether the FID / ArtFID order of the
four networks changes and the patch-8 weights become the lowest, (iii) whether the transformer baseline at 256 lands
within tolerance of its published row. The patch-8 / patch-4 rows are re-run here rather than copied from the
previous notebook, so that every number in a comparison comes from the same session.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_lab_quartz02 as q2  # noqa: E402  (same directory)
import make_lab_quartz04 as q4  # noqa: E402  (same directory)

MARKDOWN_INTRO = """# Lab Quartz 06

This notebook runs the same four style transfer networks as two notebooks ago (a state-space network with its two released checkpoints, a transformer network and an adaptive instance normalisation baseline) on the same publicly available evaluation set, the twenty photographs and forty paintings that a diffusion-based style-injection repository ships for its quantitative comparison, but under the 256-pixel input variant that the previous notebook identified: content images resized to 256 pixels, style images resized so that the shorter side is 256 pixels with no crop, outputs saved at the network's output size and every metric computed at 256. All four networks stylise the same 800 pairs in one session, so paired differences and set-level scores are like for like; the two state-space checkpoints are re-run rather than copied from the previous notebook. Three questions are fixed before the run and written down in the job module together with the readings of each outcome: whether the paired content-fidelity advantage of the patch-8 checkpoint over the two baselines is kept at 256, whether the FID and ArtFID order of the four networks changes at 256 and the patch-8 checkpoint becomes the lowest, and whether the transformer baseline at 256 lands within the earlier tolerance of its published row. FID is reported twice per network, against the forty paintings as files and against the paintings as the networks saw them.
"""

JOB_SOURCE = r'''"""Four networks on the public 20 x 40 evaluation set under the content-256 variant, one session, per-pair and
set-level metrics, paired differences and set-level order.

Questions fixed before the run (see CRITERIA): (i) is the paired LPIPS advantage of the patch-8 weights over the
transformer and the AdaIN baselines kept at 256? (ii) does the FID / ArtFID order of the four networks change at
256, and do the patch-8 weights become the lowest? (iii) does the transformer baseline at 256 land within tolerance
of its published row? The patch-8 / patch-4 weights are re-run here; the previous notebook's numbers under the same
variant are kept only as an anchor (same images, same variant, different session).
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
from torchvision import transforms
from torchvision.utils import make_grid, save_image

from lab import environment
from lab.environment import ARTIFACT_DIR, INPUT_ROOT, TMP_ROOT, describe_environment, run_command, short_path, write_json
from lab.metrics_suite import ArtInceptionFeatures, evaluate_directory, frechet_distance, load_square
from lab.style_models import build_model

logger = logging.getLogger("variant_eval")
RESOLUTION = 256  # Content: shorter side 256 + centre crop (a no-op on 512 squares); style: shorter side 256, no crop; metrics at 256.
IMAGE_REPOSITORY = "https://github.com/jiwoogit/StyleID"
IMAGE_REPOSITORY_PIN = "d4ea655"  # README revision that documents the 20 + 40 evaluation images.
EXPECTED_COUNTS = {"content": 20, "style": 40}
NETWORK_ORDER = ("samam_x8", "stytr2", "adain", "samam_x4")  # The criterion networks run first.
WRAPPER = {"samam_x8": "samam", "samam_x4": "samam", "adain": "adain", "stytr2": "stytr2"}
CHECKPOINT_KEY = {"samam_x8": "samam_x8", "samam_x4": "samam_x4"}
LABELS = {"adain": "adaptive instance normalisation, released decoder",
          "stytr2": "transformer network, released iteration 160000 weights",
          "samam_x8": "state-space network, released patch-8 weights",
          "samam_x4": "state-space network, released patch-4 weights"}
WEIGHT_KEYS = ("samam_x8", "samam_x4", "vgg", "art_inception", "adain_decoder", "stytr2_embedding",
               "stytr2_transformer", "stytr2_decoder")
START_DEADLINE = 2400.0  # No further network is started after this many seconds.
METRIC_DEADLINE = 3000.0  # The metric suite stops scoring pairs after this many seconds.
GRID_PAIRS = ((0, 0), (7, 13), (14, 27))  # (content index, painting index) shown in the comparison grid.

# Published Table 1 rows (LPIPS, FID, ArtFID, CFSD) of the state-space paper for its own model and for the
# transformer baseline.
PAPER_ROWS = {"samam": {"lpips_alex": 0.3884, "fid": 17.946, "art_fid": 26.305, "cfsd": 0.2703},
              "stytr2": {"lpips_alex": 0.4992, "fid": 25.204, "art_fid": 39.285, "cfsd": 0.4226}}
PAPER_ROW_OF = {"samam_x8": "samam", "samam_x4": "samam", "stytr2": "stytr2"}
TOLERANCE = {"lpips_alex": 0.02, "fid": 2.0, "art_fid": 3.0}  # "close" means all three within tolerance; CFSD is reported, not judged.
# Same images, shared 512 protocol, two notebooks ago (constants, not re-run): paired differences patch-8 minus
# baseline and the set-level scores against the paintings as files.
REFERENCE_512 = {
    "paired": {"stytr2": {"lpips_alex": {"mean": -0.0599, "win_rate": 0.918}},
               "adain": {"lpips_alex": {"mean": -0.1230, "win_rate": 0.969}}},
    "set_level": {"samam_x8": {"lpips_alex": 0.4845, "fid": 21.33, "art_fid": 33.15, "cfsd": 0.2880},
                  "stytr2": {"lpips_alex": 0.5445, "fid": 19.15, "art_fid": 31.12, "cfsd": 0.3011},
                  "adain": {"lpips_alex": 0.6076, "fid": 18.51, "art_fid": 31.37, "cfsd": 0.3155},
                  "samam_x4": {"lpips_alex": 0.5500, "fid": 19.82, "art_fid": 32.27, "cfsd": 0.3251}}}
# Same images, same variant, previous notebook (constants): an anchor for the two re-run checkpoints, not a result.
PRIOR_CONTENT_256 = {"samam_x8": {"lpips_alex": 0.3894, "fid": 19.20, "art_fid": 28.06, "cfsd": 0.0895},
                     "samam_x4": {"lpips_alex": 0.4486, "fid": 20.58, "art_fid": 31.26, "cfsd": 0.1015}}
PAIRED_KEYS = {"lpips_alex": "lower", "cfsd": "lower", "ssim": "higher", "content_upstream": "lower", "style_upstream": "lower"}
CRITERIA = {
    "i": "at 256 the paired LPIPS advantage of samam_x8 over stytr2 and over adain is kept: the mean paired difference "
         "(samam_x8 minus baseline) is below zero by more than 1.96 standard errors and the win rate is above one half "
         "(at 512 on the same images: -0.0599 / 91.8 percent against stytr2, -0.1230 / 96.9 percent against adain)",
    "ii": "at 256 the FID / ArtFID order of the four networks, judged with FID against the paintings as files (the "
          "reading that was within tolerance in the previous notebook) and reported also against the paintings as the "
          "networks saw them: is samam_x8 the lowest of the four (the published claim), or still the highest (as at 512)?",
    "iii": "stytr2 at 256 lands within tolerance of the published transformer row (LPIPS 0.4992, FID 25.204, ArtFID "
           "39.285); each of the two FID references is judged, any close reading counts as close",
    "tolerance": TOLERANCE,
    "readings": {
        "i": {"kept_both": "the content-fidelity advantage of the patch-8 weights over both baselines does not depend on the evaluation resolution",
              "kept_one": "the advantage is kept over one baseline only at 256; report which",
              "kept_none": "the advantage over both baselines is a 512-only effect; the 256 variant changes the paired conclusion",
              "incomplete": "a baseline did not finish; the paired question is only answered for the finished baselines"},
        "ii": {"x8_lowest": "under the 256 variant the published order (state-space lowest FID / ArtFID) appears on the public images",
               "x8_highest": "under the 256 variant the patch-8 weights still have the highest FID / ArtFID of the four; the resolution does not produce the published order",
               "x8_middle": "the order changes at 256 but the patch-8 weights are not the lowest",
               "incomplete": "not all four networks finished; the order covers the finished networks only"},
        "iii": {"close": "the 256 variant brings the transformer baseline within tolerance of its published row as well; the earlier statement that it cannot explain that row is withdrawn",
                "not_close": "the 256 variant does not bring the transformer baseline near its published row; that statement is now measured, not extrapolated",
                "incomplete": "the transformer baseline did not finish; question (iii) is unanswered"}},
    "anchor": "samam_x8 and samam_x4 under the same variant in the previous notebook (0.3894 / 19.20 / 28.06 and 0.4486 / 20.58 / 31.26); the "
              "re-run differences are reported and should be small, they are not judged",
}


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
              "counts": {group: len(paths) for group, paths in sources.items()}, "expected_counts": EXPECTED_COUNTS, "files": {}}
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
    content_root, style_root = TMP_ROOT / "eval_images" / "content", TMP_ROOT / "eval_images" / "style"
    for root, group, prefix in ((content_root, "content", "cnt"), (style_root, "style", "sty")):
        root.mkdir(parents=True, exist_ok=True)
        for path in sources[group]:
            shutil.copy2(path, root / f"{prefix}_{path.stem}{path.suffix.lower()}")
    return content_root, style_root, record


def style_transform() -> transforms.Compose:
    """The style transform of the variant: shorter side to RESOLUTION, aspect ratio kept, no crop (as the upstream test script)."""
    return transforms.Compose([transforms.Resize(RESOLUTION), transforms.ToTensor()])


def run_pair(model, wrapper: str, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    """One stylised image; the state-space wrapper uses the upstream two-input forward, the others the cached style branch."""
    if wrapper == "samam":
        return model.forward_full(content, style).clamp(0, 1)
    return model.stylize(content)


def stylise_all(model, wrapper: str, contents: list, styles: list, output_dir: Path, device: torch.device) -> dict:
    """Stylise every pair with the preloaded 256 tensors, save <content>__<painting>.png and time the passes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    first_style = styles[0][1].to(device)
    if wrapper != "samam":
        model.set_style(first_style)
    for _ in range(2):
        run_pair(model, wrapper, contents[0][1].to(device), first_style)  # Warm-up so that timings are representative.
    synchronise(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seconds: list = []
    started = time.time()
    with torch.no_grad():
        for style_index, (style_stem, style) in enumerate(styles):
            style = style.to(device)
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
                logger.info("%s: %d/%d paintings, %.0f s", wrapper, style_index + 1, len(styles), time.time() - started)
    return {"n_pairs": len(seconds), "forward_seconds_mean": statistics.fmean(seconds),
            "forward_seconds_median": statistics.median(seconds), "wall_seconds": round(time.time() - started, 1),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None,
            "output_size": list(output.shape[-2:])}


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


def fid_against_inputs(output_dir: Path, style_input_dir: Path, art_inception_path: str, device: torch.device, rows: list) -> dict:
    """Set-level FID with the paintings as the networks saw them (256, saved as PNG) as the reference set."""
    extractor = ArtInceptionFeatures(art_inception_path, str(device))
    output_files = [str(output_dir / row["file"]) for row in rows]
    reference_files = sorted(str(path) for path in style_input_dir.glob("*.png"))
    fid = frechet_distance(extractor.extract(output_files), extractor.extract(reference_files))
    return {"fid": fid, "n_stylized": len(output_files), "n_reference": len(reference_files),
            "note": "reference = the 40 paintings after the style transform (shorter side 256), 8-bit PNG; Inception input Resize(512) as in the suite"}


def evaluate_network(key: str, repositories: dict, weights: dict, device: torch.device, use_cuda_scan: bool, contents: list,
                     styles: list, eval_list: Path, content_root: Path, style_root: Path, style_input_dir: Path,
                     metric_deadline: float) -> tuple[dict, list]:
    """Build one network, stylise the 800 pairs under the variant and score the directory with the shared metric suite."""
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
        return entry, []
    write_json(ARTIFACT_DIR / f"pairs_{key}.json", metrics["rows"])
    entry["metrics"] = {name: metrics[name] for name in ("n", "partial", "aggregate", "set_level", "seconds") if name in metrics}
    if "set_level" in metrics and time.time() < metric_deadline:
        try:
            entry["metrics"]["set_level_inputs"] = fid_against_inputs(output_dir, style_input_dir, weights["art_inception"], device, metrics["rows"])
        except Exception as error:  # noqa: BLE001
            logger.exception("%s: FID against the network inputs failed", key)
            entry["metrics"]["set_level_inputs"] = {"error": repr(error)[:300]}
    logger.info("%s scored: n=%d partial=%s set_level=%s inputs=%s", key, metrics["n"], metrics["partial"], metrics.get("set_level"),
                entry["metrics"].get("set_level_inputs"))
    return entry, metrics["rows"]


def mean_of(entry: dict, key: str) -> Optional[float]:
    aggregate = entry.get("metrics", {}).get("aggregate", {})
    return aggregate[key]["mean"] if key in aggregate else None


def headline(entry: dict) -> dict:
    """The published metrics plus our extras, as plain floats or None; FID / ArtFID against the paintings as files."""
    set_level = entry.get("metrics", {}).get("set_level", {}) or {}
    inputs = entry.get("metrics", {}).get("set_level_inputs", {}) or {}
    lpips = mean_of(entry, "lpips_alex")
    fid_inputs = inputs.get("fid")
    return {"lpips_alex": lpips, "fid": set_level.get("fid"), "art_fid": set_level.get("art_fid"), "cfsd": mean_of(entry, "cfsd"),
            "fid_inputs": fid_inputs, "art_fid_inputs": None if fid_inputs is None or lpips is None else (1 + lpips) * (1 + fid_inputs),
            "ssim": mean_of(entry, "ssim"), "content_upstream": mean_of(entry, "content_upstream"),
            "style_upstream": mean_of(entry, "style_upstream"), "n": entry.get("metrics", {}).get("n"),
            "partial": entry.get("metrics", {}).get("partial")}


def closeness(ours: dict, reference: dict) -> dict:
    """Signed differences to a reference row and the tolerance verdict fixed before the run."""
    deltas = {name: ours[name] - reference[name] for name in reference if ours.get(name) is not None}
    within = {name: abs(deltas[name]) <= TOLERANCE[name] for name in TOLERANCE if name in deltas}
    return {"deltas": deltas, "within_tolerance": within, "close": len(within) == len(TOLERANCE) and all(within.values())}


def readings_of(row: dict, reference: dict) -> dict:
    """Two readings per network: FID against the paintings as files, and against the paintings as network inputs."""
    result = {"fid_files": closeness(row, reference)}
    if row.get("fid_inputs") is not None:
        alt = dict(row, fid=row["fid_inputs"], art_fid=row["art_fid_inputs"])
        result["fid_inputs"] = closeness(alt, reference)
    return result


def paired(rows_a: list, rows_b: list, key: str, better: str) -> dict:
    """Paired differences a minus b over the shared (content, painting) files: mean, standard error, win rate, paintings won."""
    by_b = {row["file"]: row for row in rows_b}
    diffs = [(row["style"], row[key] - by_b[row["file"]][key]) for row in rows_a
             if row["file"] in by_b and row.get(key) is not None and by_b[row["file"]].get(key) is not None]
    if len(diffs) < 2:
        return {"n": len(diffs)}
    sign = -1.0 if better == "lower" else 1.0
    values = [value for _, value in diffs]
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / len(values) ** 0.5
    by_style: dict = {}
    for style, value in diffs:
        by_style.setdefault(style, []).append(value)
    style_means = {style: statistics.fmean(items) for style, items in by_style.items()}
    return {"n": len(values), "mean": mean, "se": se, "win_rate": sum(1 for value in values if sign * value > 0) / len(values),
            "styles_won": sum(1 for value in style_means.values() if sign * value > 0), "n_styles": len(style_means),
            "a_better": sign * mean > 0 and abs(mean) > 1.96 * se}


def rank_of(scores: dict, key: str, target: str) -> Optional[int]:
    """1 = lowest among the networks that have the score."""
    values = {name: row[key] for name, row in scores.items() if row.get(key) is not None}
    if target not in values:
        return None
    return 1 + sum(1 for name, value in values.items() if value < values[target])


def order_of(scores: dict, key: str) -> list:
    values = {name: row[key] for name, row in scores.items() if row.get(key) is not None}
    return sorted(values, key=values.get)


def judge(summary: dict, pair_rows: dict) -> dict:
    """Apply the pre-registered criteria to whatever networks finished."""
    rows = {name: headline(entry) for name, entry in summary["networks"].items() if "metrics" in entry}
    result: dict = {"headline": rows, "paired": {}, "vs_published": {}, "anchor_previous_notebook": {}, "order_256": {}, "order_512_reference": {}}
    # (i) paired differences patch-8 minus each other network, all per-pair keys.
    x8_rows = pair_rows.get("samam_x8", [])
    for other in ("stytr2", "adain", "samam_x4"):
        if x8_rows and pair_rows.get(other):
            result["paired"][f"samam_x8_minus_{other}"] = {key: paired(x8_rows, pair_rows[other], key, better) for key, better in PAIRED_KEYS.items()}
    kept = {}
    for other in ("stytr2", "adain"):
        stats = result["paired"].get(f"samam_x8_minus_{other}", {}).get("lpips_alex")
        if stats and stats.get("n"):
            kept[other] = bool(stats["a_better"] and stats["win_rate"] > 0.5)
    if len(kept) < 2:
        case_i = "incomplete"
    elif all(kept.values()):
        case_i = "kept_both"
    elif any(kept.values()):
        case_i = "kept_one"
    else:
        case_i = "kept_none"
    result["i"] = {"kept_by_baseline": kept, "case": case_i, "text": CRITERIA["readings"]["i"][case_i],
                   "reference_512": REFERENCE_512["paired"]}
    # (ii) set-level order of the finished networks, both FID references.
    for key in ("fid", "art_fid", "fid_inputs", "art_fid_inputs"):
        result["order_256"][key] = {"order_low_to_high": order_of(rows, key), "samam_x8_rank": rank_of(rows, key, "samam_x8"),
                                    "n_networks": len([1 for row in rows.values() if row.get(key) is not None])}
    for key in ("fid", "art_fid"):
        result["order_512_reference"][key] = {"order_low_to_high": order_of(REFERENCE_512["set_level"], key),
                                              "samam_x8_rank": rank_of(REFERENCE_512["set_level"], key, "samam_x8")}
    fid_rank, art_rank = result["order_256"]["fid"]["samam_x8_rank"], result["order_256"]["art_fid"]["samam_x8_rank"]
    complete = len(rows) == len(NETWORK_ORDER) and all(row.get("fid") is not None for row in rows.values())
    if fid_rank is None or not complete:
        case_ii = "incomplete"
    elif fid_rank == 1 and art_rank == 1:
        case_ii = "x8_lowest"
    elif fid_rank == len(rows) and art_rank == len(rows):
        case_ii = "x8_highest"
    else:
        case_ii = "x8_middle"
    result["ii"] = {"samam_x8_rank_fid_files": fid_rank, "samam_x8_rank_art_fid_files": art_rank,
                    "samam_x8_rank_fid_inputs": result["order_256"]["fid_inputs"]["samam_x8_rank"],
                    "order_changed_vs_512": {key: result["order_256"][key]["order_low_to_high"] != result["order_512_reference"][key]["order_low_to_high"]
                                             for key in ("fid", "art_fid")} if complete else None,
                    "case": case_ii, "text": CRITERIA["readings"]["ii"][case_ii]}
    # (iii) the transformer baseline against its published row; also the state-space checkpoints against theirs.
    for name, row in rows.items():
        if name in PAPER_ROW_OF:
            result["vs_published"][name] = readings_of(row, PAPER_ROWS[PAPER_ROW_OF[name]])
    stytr2 = result["vs_published"].get("stytr2")
    if stytr2 is None:
        case_iii = "incomplete"
    else:
        case_iii = "close" if any(reading["close"] for reading in stytr2.values()) else "not_close"
    result["iii"] = {"close_by_reading": None if stytr2 is None else {which: reading["close"] for which, reading in stytr2.items()},
                     "case": case_iii, "text": CRITERIA["readings"]["iii"][case_iii]}
    # Anchor: the re-run checkpoints against the previous notebook's numbers under the same variant.
    for name, prior in PRIOR_CONTENT_256.items():
        if name in rows:
            result["anchor_previous_notebook"][name] = {key: rows[name][key] - prior[key] for key in prior if rows[name].get(key) is not None}
    # Resolution effect per network: 256 (this notebook) minus 512 (two notebooks ago, constants).
    result["resolution_effect_256_minus_512"] = {name: {key: rows[name][key] - ref[key] for key in ref if rows[name].get(key) is not None}
                                                 for name, ref in REFERENCE_512["set_level"].items() if name in rows}
    result["reading"] = {"i": case_i, "ii": case_ii, "iii": case_iii, "finished": sorted(rows)}
    return result


def fmt(value: Optional[float], digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def write_report(summary: dict) -> None:
    rows = ["| network | LPIPS | FID files | ArtFID files | FID inputs | ArtFID inputs | CFSD | SSIM | content | style | forward s | peak MB | params M | output | n |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in NETWORK_ORDER:
        entry = summary["networks"].get(key)
        if not entry or "metrics" not in entry:
            continue
        row, sty = headline(entry), entry.get("stylise", {})
        rows.append(f"| {key} | {fmt(row['lpips_alex'], 4)} | {fmt(row['fid'], 2)} | {fmt(row['art_fid'], 2)} | {fmt(row['fid_inputs'], 2)} | "
                    f"{fmt(row['art_fid_inputs'], 2)} | {fmt(row['cfsd'], 4)} | {fmt(row['ssim'], 3)} | {fmt(row['content_upstream'], 3)} | "
                    f"{fmt(row['style_upstream'], 3)} | {fmt(sty.get('forward_seconds_mean'), 3)} | {fmt(sty.get('peak_memory_mb'), 0)} | "
                    f"{fmt(entry.get('parameters_m'), 3)} | {'x'.join(str(v) for v in sty.get('output_size', []))} | {row['n']} |")
    for key, ref in REFERENCE_512["set_level"].items():
        rows.append(f"| {key} at 512 (two notebooks ago) | {ref['lpips_alex']:.4f} | {ref['fid']:.2f} | {ref['art_fid']:.2f} | - | - | {ref['cfsd']:.4f} | - | - | - | - | - | - | 512x512 | 800 |")
    for name, ref in PAPER_ROWS.items():
        rows.append(f"| published row ({name}) | {ref['lpips_alex']:.4f} | {ref['fid']:.3f} | {ref['art_fid']:.3f} | - | - | {ref['cfsd']:.4f} | - | - | - | - | - | - | not stated | 800 |")
    with open(ARTIFACT_DIR / "table.md", "w") as handle:
        handle.write("\n".join(rows) + "\n")
    verdict = summary.get("criteria_result", {})
    lines = ["# Four networks under the content-256 variant on the public 20 x 40 set", "",
             f"Image source: {summary['image_source'].get('repository')} @ {summary['image_source'].get('head_commit', '')[:12]}, "
             f"counts {summary['image_source'].get('counts')}, all 512 x 512: {summary['image_source'].get('all_512_square')}.",
             f"Variant: {summary.get('protocol', {}).get('variant')}", "",
             "## Questions and tolerance (fixed before the run)", ""]
    for name in ("i", "ii", "iii"):
        lines.append(f"- ({name}) {CRITERIA[name]}")
    lines += [f"- tolerance: {TOLERANCE}", "", "## Result", "", f"- reading: {verdict.get('reading')}"]
    for name in ("i", "ii", "iii"):
        block = verdict.get(name, {})
        lines.append(f"- ({name}) {block.get('case')}: {block.get('text')}")
    lines += ["", "### Paired differences (samam_x8 minus the other network; mean, SE, win rate, paintings won)", ""]
    for name, stats in verdict.get("paired", {}).items():
        for key, value in stats.items():
            if value.get("n"):
                lines.append(f"- {name} / {key}: {value['mean']:+.4f} (SE {value['se']:.4f}), win rate {value['win_rate']:.3f}, "
                             f"paintings {value['styles_won']}/{value['n_styles']}, n {value['n']}, x8 better and significant: {value['a_better']}")
    lines += ["", "### Set-level order at 256 (low to high)", ""]
    for key, block in verdict.get("order_256", {}).items():
        lines.append(f"- {key}: {block['order_low_to_high']} (samam_x8 rank {block['samam_x8_rank']} of {block['n_networks']})")
    for key, block in verdict.get("order_512_reference", {}).items():
        lines.append(f"- {key} at 512 (reference): {block['order_low_to_high']} (samam_x8 rank {block['samam_x8_rank']})")
    lines += ["", "### Against the published rows (deltas ours minus published)", ""]
    for name, readings in verdict.get("vs_published", {}).items():
        for which, close in readings.items():
            lines.append(f"- {name} [{which}]: {{{', '.join(f'{k}: {v:+.4f}' for k, v in close['deltas'].items())}}} close={close['close']}")
    lines += ["", f"- anchor (this run minus the previous notebook, same variant): {verdict.get('anchor_previous_notebook')}",
              f"- resolution effect (256 minus 512, per network): {verdict.get('resolution_effect_256_minus_512')}", "", "## Table", ""] + rows + [""]
    if summary["notes"]:
        lines += ["## Notes", ""] + [f"- {note}" for note in summary["notes"]] + [""]
    with open(ARTIFACT_DIR / "report.md", "w") as handle:
        handle.write("\n".join(lines) + "\n")


def write_grid(contents: list, styles: list) -> Optional[str]:
    """A small JPEG grid: photograph, painting as the networks saw it, then one column per finished network."""
    tiles = []
    finished = [key for key in NETWORK_ORDER if (TMP_ROOT / "stylised" / key).is_dir()]
    for content_index, style_index in GRID_PAIRS:
        content_stem, style_stem = contents[content_index][0], styles[style_index][0]
        tiles.append(contents[content_index][1])
        tiles.append(torch.nn.functional.interpolate(styles[style_index][1], size=(RESOLUTION, RESOLUTION), mode="bilinear", align_corners=False))
        for name in finished:
            path = TMP_ROOT / "stylised" / name / f"{content_stem}__{style_stem}.png"
            tiles.append(load_square(str(path), RESOLUTION) if path.exists() else torch.zeros(1, 3, RESOLUTION, RESOLUTION))
    grid = make_grid(torch.cat(tiles), nrow=2 + len(finished), padding=2)
    target = ARTIFACT_DIR / "comparison_grid.jpg"
    save_image(grid, str(target))
    return target.name


def main() -> dict:
    environment.configure_logging()
    started = time.time()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "environment": describe_environment(),
                     "criteria": CRITERIA, "notes": [], "networks": {}}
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
        summary["notes"].append("not every source image is 512 x 512; the centre crop of the content transform is then not a no-op")

    summary["mamba_kernels"] = environment.install_mamba_kernels()
    repositories = environment.clone_repositories(["SaMam", "StyTR-2", "pytorch-AdaIN"])
    summary["protocol"] = {
        "variant": "content-256 variant of the previous notebook: content Resize(256) + CenterCrop(256) (all sources are 512 squares), "
                   "style Resize(256) on the shorter side with no crop, network output at its own size (256 for every network here), "
                   "8-bit PNG, metrics at 256 (LPIPS AlexNet, SSIM, CFSD, VGG content / style), FID / ArtFID set-level",
        "resolution": RESOLUTION,
        "forward": {"samam": "upstream two-input forward through the shared wrapper's forward_full",
                    "stytr2": "shared wrapper: cached style tokens per painting, positional encoding interpolated to the content grid",
                    "adain": "shared wrapper: cached style features per painting"},
        "scan": "CUDA selective scan when the kernels install (matches the upstream default), otherwise the pure torch path",
        "fid_references": {"files": "the 40 paintings as files (512 x 512); Inception input Resize(512)",
                           "inputs": "the 40 paintings after the style transform (shorter side 256), saved as PNG; Inception input Resize(512)"},
        "same_session": "all four networks stylise the same 800 pairs in this session; nothing is copied from earlier notebooks except the labelled reference constants",
        "reference_constants": {"set_level_512": REFERENCE_512["set_level"], "paired_512": REFERENCE_512["paired"], "content_256_previous": PRIOR_CONTENT_256}}
    weights = {key: str(find_input(environment.WEIGHT_FILES[key])) for key in WEIGHT_KEYS}
    summary["inputs"] = {"content_root": short_path(content_root), "style_root": short_path(style_root),
                         "weights": {key: short_path(path) for key, path in weights.items()}}
    content_files = sorted(path.name for path in content_root.iterdir())
    style_files = sorted(path.name for path in style_root.iterdir())
    eval_list = TMP_ROOT / "eval_list.json"
    write_json(eval_list, {"content": {"files": content_files}, "style": {"files": style_files}})
    summary["inputs"]["eval_list"] = {"content": content_files, "style": style_files}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = style_transform()
    styles = [(Path(name).stem, transform(Image.open(style_root / name).convert("RGB")).unsqueeze(0)) for name in style_files]
    style_input_dir = TMP_ROOT / "style_inputs_256"
    style_input_dir.mkdir(parents=True, exist_ok=True)
    for stem, tensor in styles:
        save_image(tensor, str(style_input_dir / f"{stem}.png"))
    contents = [(Path(name).stem, load_square(str(content_root / name), RESOLUTION)) for name in content_files]
    summary["inputs"]["style_input_sizes"] = sorted({tuple(tensor.shape[-2:]) for _, tensor in styles})
    summary["inputs"]["content_sizes"] = sorted({tuple(tensor.shape[-2:]) for _, tensor in contents})
    save()

    pair_rows: dict = {}
    for key in NETWORK_ORDER:
        if time.time() - started > START_DEADLINE:
            summary["notes"].append(f"{key} skipped by the time box after {round(time.time() - started)} s")
            continue
        try:
            entry, rows = evaluate_network(key, repositories, weights, device, summary["mamba_kernels"]["ok"], contents, styles, eval_list,
                                           content_root, style_root, style_input_dir, started + METRIC_DEADLINE)
            summary["networks"][key] = entry
            if rows:
                pair_rows[key] = rows
        except Exception as error:  # noqa: BLE001
            logger.exception("%s failed", key)
            summary["networks"][key] = {"label": LABELS[key], "error": repr(error)[:400]}
            summary["notes"].append(f"{key} failed: {repr(error)[:200]}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        summary["criteria_result"] = judge(summary, pair_rows)
        save()

    try:
        summary["comparison_grid"] = write_grid(contents, styles)
    except Exception as error:  # noqa: BLE001
        summary["notes"].append(f"comparison grid failed: {repr(error)[:200]}")
    write_report(summary)
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    logger.info("done in %.0f s; reading: %s", time.time() - started, summary.get("criteria_result", {}).get("reading"))
    return summary
'''

CELL_RUN = '''import sys

sys.path.insert(0, "/kaggle/tmp")
from lab import variant_eval  # noqa: E402

summary = variant_eval.main()
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-dir", default="train/lab")
    parser.add_argument("--app-lab-dir", default="app/lab")
    parser.add_argument("--out", default="common/kernels/lab-quartz-06/main.ipynb")
    args = parser.parse_args()
    lab, app_lab = Path(args.lab_dir), Path(args.app_lab_dir)
    cells = [
        q4.cell("markdown", MARKDOWN_INTRO),
        q4.cell("code", q2.CELL_PIP),
        q4.cell("code", q2.CELL_MKDIR),
        q4.cell("code", q4.writefile("__init__.py", q2.INIT_SOURCE)),
        q4.cell("code", q4.writefile("environment.py", (app_lab / "environment.py").read_text())),
        q4.cell("code", q4.writefile("style_models.py", (app_lab / "style_models.py").read_text())),
        q4.cell("code", q4.writefile("inception_artfid.py", (lab / "inception_artfid.py").read_text())),
        q4.cell("code", q4.writefile("metrics_suite.py", (lab / "metrics_suite.py").read_text())),
        q4.cell("code", q4.writefile("variant_eval.py", JOB_SOURCE)),
        q4.cell("code", CELL_RUN),
    ]
    notebook = {"cells": cells,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False))
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(cells)} cells); job module {len(JOB_SOURCE)} chars")


if __name__ == "__main__":
    main()
