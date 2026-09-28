#!/usr/bin/env python3
"""Generate the lab-quartz-05 notebook: the two released state-space checkpoints on the public 20 x 40 evaluation
images under the upstream test script's default input protocol and one variant (content also at 256).

Reuses the shared runtime / model / metric modules exactly as lab-quartz-04 did (same image source, same guards).
The upstream defaults are read back from the pinned checkout inside the kernel and stored with line numbers in
summary.protocol; the pre-registered question is whether any tested protocol brings the patch-8 weights within the
lab-quartz-04 tolerance of the published row.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_lab_quartz02 as q2  # noqa: E402  (same directory)
import make_lab_quartz04 as q4  # noqa: E402  (same directory)

MARKDOWN_INTRO = """# Lab Quartz 05

This notebook re-runs the two released checkpoints of one state-space style transfer network on the same publicly available evaluation set as the previous notebook, the twenty photographs and forty paintings that a diffusion-based style-injection repository ships for its quantitative comparison, but under the input protocol of the network's own upstream test script instead of the shared 512-pixel protocol used before. The upstream defaults (style images resized so that the shorter side is 256 pixels with no crop, content images left at their original size, PNG outputs at content size) are read back from the pinned checkout at run time and stored with file names and line numbers; a second protocol that also resizes the content to 256 pixels is a variant, not an upstream default. Each checkpoint stylises all 800 pairs under both protocols, the outputs are scored with the shared metric suite, and FID is reported twice per protocol: against the forty paintings as files and against the paintings as the network saw them. One question is fixed before the run: whether any tested protocol brings the released patch-8 weights within the previously stated tolerance of their published row. The two readings of the outcome are written down in the job module before the run.
"""

JOB_SOURCE = r'''"""Two released state-space checkpoints on the public 20 x 40 evaluation set under the upstream test-script default
input protocol and one variant, with per-pair and set-level metrics.

Question fixed before the run: does any tested input protocol bring the released patch-8 weights within the earlier
tolerance of the published row? The upstream defaults are read back from the pinned checkout (file, lines, text)
and stored in summary.protocol; if a check fails the protocol is labelled a variant. FID is reported twice per
protocol: against the forty paintings as files and against the paintings as the network saw them (256).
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

logger = logging.getLogger("protocol_eval")
IMAGE_REPOSITORY = "https://github.com/jiwoogit/StyleID"
IMAGE_REPOSITORY_PIN = "d4ea655"  # README revision that documents the 20 + 40 evaluation images.
EXPECTED_COUNTS = {"content": 20, "style": 40}
UPSTREAM = "SaMam"  # Key of the pinned network repository in environment.REPOSITORIES.
STYLE_SIZE = 256  # Upstream --style-size default (evidence below).
WEIGHT_KEYS = ("samam_x8", "samam_x4", "vgg", "art_inception")
LABELS = {"samam_x8": "state-space network, released patch-8 weights", "samam_x4": "state-space network, released patch-4 weights"}
START_DEADLINE = 3000.0  # No further configuration is started after this many seconds.
METRIC_DEADLINE = 3900.0  # The metric suite stops scoring pairs after this many seconds.
GRID_PAIRS = ((0, 0), (7, 13), (14, 27))  # (content index, painting index) shown in the comparison grid.

# The upstream test-script defaults this run follows, each read back from the pinned checkout at run time.
EVIDENCE = [
    {"item": "style size", "file": "TEST/test_image.py", "lines": [48, 49], "expect": ["'--style-size'", "default=256", "smaller edge"],
     "claim": "--style-size, int, default 256: style images are resized so that the smaller edge has this size"},
    {"item": "style transform", "file": "TEST/test_utils.py", "lines": [32, 36], "expect": ["def style_transforms(size=256)", "Resize(size=size)", "ToTensor()"],
     "claim": "Compose([Resize(size=size), ToTensor()]): aspect ratio kept, no crop (CenterCrop is imported on line 7 but not used by the test path)"},
    {"item": "content transform", "file": "TEST/test_utils.py", "lines": [39, 43], "expect": ["def content_transforms()", "ToTensor()"],
     "claim": "content images are only converted to tensors: no resize, original size"},
    {"item": "output format", "file": "TEST/test_image.py", "lines": [47, 47], "expect": ["'--save-as'", "default='png'"],
     "claim": "--save-as default png"},
    {"item": "output saving", "file": "TEST/test_utils.py", "lines": [19, 23], "expect": ["def save(", "save_image("],
     "claim": "torchvision save_image of the model output; the output keeps the content size and is not resized back"},
    {"item": "output naming", "file": "TEST/test_image.py", "lines": [105, 105], "expect": ["save(output", "{i:02}--{j:02}"],
     "claim": "one PNG per (content i, style j) pair"},
    {"item": "scan implementation", "file": "TEST/test_image.py", "lines": [62, 62], "expect": ["'--mamba-from-trion'", "default=1"],
     "claim": "CUDA selective scan by default; this run matches it when the kernels install"},
    {"item": "patch size", "file": "TEST/test_image.py", "lines": [56, 56], "expect": ["'--patch-size'", "default=8"],
     "claim": "patch size 8 is the script default (the released patch-8 checkpoint); the patch-4 checkpoint is a variant on this item"},
    {"item": "checkpoint", "file": "TEST/test_image.py", "lines": [46, 46], "expect": ["'--model_ckpt'", "iteration_200000.ckpt"],
     "claim": "the default is a private local path and cannot be obtained; the released checkpoints are used instead (variant on this item)"},
]
PROTOCOLS = {
    "upstream_default": {"kind": "upstream default", "content": "original", "style": STYLE_SIZE, "metric_resolution": 512,
                         "description": "content untouched (the source images are 512 x 512), style short side resized to 256 without crop, PNG output at content size"},
    "content_256": {"kind": "variant", "content": 256, "style": STYLE_SIZE, "metric_resolution": 256,
                    "description": "content short side also resized to 256 (not an upstream default), style as above, PNG output at 256"},
}
CONFIG_ORDER = (("samam_x8", "upstream_default"), ("samam_x8", "content_256"), ("samam_x4", "upstream_default"), ("samam_x4", "content_256"))
CHECKPOINT_KEY = {"samam_x8": "samam_x8", "samam_x4": "samam_x4"}

# Published row of the state-space paper (LPIPS, FID, ArtFID, CFSD) and the same two checkpoints on the same images
# under the earlier shared protocol (style at 512, previous notebook; constants, not re-run).
PAPER_ROW = {"lpips_alex": 0.3884, "fid": 17.946, "art_fid": 26.305, "cfsd": 0.2703}
PRIOR_STYLE_512 = {"samam_x8": {"lpips_alex": 0.4845, "fid": 21.33, "art_fid": 33.15, "cfsd": 0.2880},
                   "samam_x4": {"lpips_alex": 0.5500, "fid": 19.82, "art_fid": 32.27, "cfsd": 0.3251}}
TOLERANCE = {"lpips_alex": 0.02, "fid": 2.0, "art_fid": 3.0}  # Same as the previous notebook; all three within tolerance = "close"; CFSD reported, not judged.
CRITERIA = {
    "question": "does any tested input protocol bring the released patch-8 weights within tolerance of the published row (LPIPS 0.3884, FID 17.946, ArtFID 26.305)?",
    "tolerance": TOLERANCE,
    "readings_per_protocol": "each protocol is judged twice, with FID against the paintings as files and against the paintings as the network saw them (256); any close reading counts as close",
    "readings": {"protocol_detail_holds": "candidate (3b) holds: a protocol variant reproduces the published row with the released weights",
                 "protocol_detail_excluded": "candidate (3b) is excluded over the tested protocols (style 512 from the previous notebook, upstream default, content 256); with the image source already tested, the released-weights candidate (1) is the only remaining model-side explanation, a private evaluation set excepted",
                 "incomplete": "not every planned patch-8 protocol finished; the exclusion only covers the protocols listed"},
    "x4": "the patch-4 checkpoint is reported against the same published row under every protocol; if it is close while patch-8 is not, the reported model is closer to the patch-4 release under that protocol",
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


def verify_evidence(repository: Path) -> dict:
    """Read the claimed default-protocol lines back from the pinned checkout and check the expected fragments."""
    url, commit = environment.REPOSITORIES[UPSTREAM]
    head = run_command(["git", "-C", str(repository), "rev-parse", "HEAD"]).stdout.strip()
    items = []
    for item in EVIDENCE:
        record = dict(item)
        try:
            lines = (repository / item["file"]).read_text().splitlines()
            first, last = item["lines"]
            text = [line.rstrip() for line in lines[first - 1:last]]
            joined = "\n".join(text)
            record["text"] = text
            record["verified"] = all(fragment in joined for fragment in item["expect"])
        except Exception as error:  # noqa: BLE001
            record["text"], record["verified"], record["error"] = [], False, repr(error)[:200]
        items.append(record)
    verified = all(item["verified"] for item in items) and head.startswith(commit[:7])
    if not verified:
        logger.warning("upstream evidence check failed: %s", [item["item"] for item in items if not item["verified"]])
    return {"repository": url, "pinned_commit": commit, "head_commit": head, "items": items, "all_verified": verified}


def style_transform() -> transforms.Compose:
    """The upstream style transform: shorter side to STYLE_SIZE, aspect ratio kept, no crop."""
    return transforms.Compose([transforms.Resize(STYLE_SIZE), transforms.ToTensor()])


def load_content(path: str, mode) -> torch.Tensor:
    """Upstream default: ToTensor only (original size). Variant: shorter side resized to the given size, centre crop."""
    if mode == "original":
        return transforms.ToTensor()(Image.open(path).convert("RGB")).unsqueeze(0)
    return load_square(path, int(mode))


def build_guarded(repositories: dict, weights: dict, device: torch.device, checkpoint: str, use_cuda_scan: bool) -> tuple:
    """Build one wrapper while protecting CUDA_VISIBLE_DEVICES (an upstream import in the earlier notebooks rewrote it)."""
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        model = build_model("samam", repositories, weights, device, samam_checkpoint=checkpoint, use_cuda_scan=use_cuda_scan)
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
        logger.warning("import changed CUDA_VISIBLE_DEVICES from %r to %r; restored", before, after)
    if device.type == "cuda" and count < 1:
        raise RuntimeError(f"torch.cuda.device_count() is {count} after building the network; CUDA_VISIBLE_DEVICES became {after!r}")
    return model, guard


def stylise_all(model, contents: list, styles: list, output_dir: Path, device: torch.device) -> dict:
    """Stylise every pair with the upstream two-input forward, save <content>__<painting>.png and time the passes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    first_style = styles[0][1].to(device)
    for _ in range(2):
        model.forward_full(contents[0][1].to(device), first_style)  # Warm-up so that timings are representative.
    synchronise(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seconds: list = []
    started = time.time()
    with torch.no_grad():
        for style_index, (style_stem, style) in enumerate(styles):
            style = style.to(device)
            for content_stem, content in contents:
                content = content.to(device)
                synchronise(device)
                tick = time.perf_counter()
                output = model.forward_full(content, style).clamp(0, 1)
                synchronise(device)
                seconds.append(time.perf_counter() - tick)
                save_image(output.cpu(), str(output_dir / f"{content_stem}__{style_stem}.png"))
            if (style_index + 1) % 10 == 0:
                logger.info("%d/%d paintings, %.0f s", style_index + 1, len(styles), time.time() - started)
    return {"n_pairs": len(seconds), "forward_seconds_mean": statistics.fmean(seconds),
            "forward_seconds_median": statistics.median(seconds), "wall_seconds": round(time.time() - started, 1),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None,
            "output_size": list(output.shape[-2:])}


def fid_against_inputs(output_dir: Path, style_input_dir: Path, art_inception_path: str, device: torch.device, rows: list) -> dict:
    """Set-level FID with the paintings as the network saw them (256, saved as PNG) as the reference set."""
    extractor = ArtInceptionFeatures(art_inception_path, str(device))
    output_files = [str(output_dir / row["file"]) for row in rows]
    reference_files = sorted(str(path) for path in style_input_dir.glob("*.png"))
    fid = frechet_distance(extractor.extract(output_files), extractor.extract(reference_files))
    return {"fid": fid, "n_stylized": len(output_files), "n_reference": len(reference_files),
            "note": "reference = the 40 paintings after the upstream style transform (short side 256), 8-bit PNG; Inception input Resize(512) as in the suite"}


def evaluate_config(key: str, protocol: str, model, contents: list, styles: list, eval_list: Path, content_root: Path,
                    style_root: Path, style_input_dir: Path, weights: dict, device: torch.device, metric_deadline: float) -> dict:
    """Stylise the 800 pairs under one protocol and score the directory with the shared metric suite."""
    output_dir = TMP_ROOT / "stylised" / f"{key}__{protocol}"
    spec = PROTOCOLS[protocol]
    entry = {"network": key, "protocol": protocol, "label": LABELS[key], "parameters_m": round(model.parameter_count() / 1e6, 3),
             "load_report": getattr(model, "load_report", None)}
    entry["stylise"] = stylise_all(model, contents, styles, output_dir, device)
    logger.info("%s / %s stylised: %s", key, protocol, entry["stylise"])
    if device.type == "cuda":
        torch.cuda.empty_cache()
    try:
        metrics = evaluate_directory(str(output_dir), str(content_root), str(style_root), weights["vgg"], spec["metric_resolution"],
                                     list_path=str(eval_list), device=str(device), art_inception_path=weights["art_inception"],
                                     with_cfsd=True, deadline=metric_deadline)
    except Exception as error:  # noqa: BLE001
        logger.exception("%s / %s: the metric suite failed", key, protocol)
        entry["metrics_error"] = repr(error)[:400]
        return entry
    write_json(ARTIFACT_DIR / f"pairs_{key}__{protocol}.json", metrics["rows"])
    entry["metrics"] = {name: metrics[name] for name in ("n", "partial", "aggregate", "set_level", "seconds") if name in metrics}
    if "set_level" in metrics and time.time() < metric_deadline:
        try:
            entry["metrics"]["set_level_inputs"] = fid_against_inputs(output_dir, style_input_dir, weights["art_inception"], device, metrics["rows"])
        except Exception as error:  # noqa: BLE001
            logger.exception("%s / %s: FID against the network inputs failed", key, protocol)
            entry["metrics"]["set_level_inputs"] = {"error": repr(error)[:300]}
    logger.info("%s / %s scored: n=%d partial=%s set_level=%s inputs=%s", key, protocol, metrics["n"], metrics["partial"],
                metrics.get("set_level"), entry["metrics"].get("set_level_inputs"))
    return entry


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
    """Signed differences to the published row and the tolerance verdict fixed before the run."""
    deltas = {name: ours[name] - reference[name] for name in reference if ours.get(name) is not None}
    within = {name: abs(deltas[name]) <= TOLERANCE[name] for name in TOLERANCE if name in deltas}
    return {"deltas": deltas, "within_tolerance": within, "close": len(within) == len(TOLERANCE) and all(within.values())}


def readings_of(row: dict) -> dict:
    """Two readings per protocol: FID against the paintings as files, and against the paintings as network inputs."""
    result = {"fid_files": closeness(row, PAPER_ROW)}
    if row.get("fid_inputs") is not None:
        alt = dict(row, fid=row["fid_inputs"], art_fid=row["art_fid_inputs"])
        result["fid_inputs"] = closeness(alt, PAPER_ROW)
    return result


def delta(a: dict, b: dict) -> dict:
    return {name: a[name] - b[name] for name in ("lpips_alex", "fid", "art_fid", "cfsd") if a.get(name) is not None and b.get(name) is not None}


def judge(summary: dict) -> dict:
    """Apply the pre-registered criteria to whatever configurations finished."""
    rows = {name: headline(entry) for name, entry in summary["configurations"].items() if "metrics" in entry}
    result = {"headline": rows, "readings": {}, "prior_style_512": {key: closeness(row, PAPER_ROW) for key, row in PRIOR_STYLE_512.items()},
              "protocol_effect_vs_style_512": {}, "content_256_effect": {}}
    for name, row in rows.items():
        result["readings"][name] = readings_of(row)
    x8_names = [f"samam_x8__{protocol}" for protocol in PROTOCOLS]
    x8_close = {name: any(reading["close"] for reading in result["readings"][name].values()) for name in x8_names if name in result["readings"]}
    x4_close = {name: any(reading["close"] for reading in result["readings"][name].values()) for name in result["readings"] if name.startswith("samam_x4")}
    result["x8_close_by_protocol"] = x8_close
    result["x4_close_by_protocol"] = x4_close
    result["x8_any_close"] = any(x8_close.values()) if x8_close else None
    result["x4_any_close"] = any(x4_close.values()) if x4_close else None
    complete = all(name in x8_close for name in x8_names)
    if result["x8_any_close"]:
        case = "protocol_detail_holds"
    elif complete:
        case = "protocol_detail_excluded"
    else:
        case = "incomplete"
    result["reading"] = {"case": case, "text": CRITERIA["readings"][case], "tested_x8_protocols": sorted(x8_close)}
    for key in ("samam_x8", "samam_x4"):
        default, variant = rows.get(f"{key}__upstream_default"), rows.get(f"{key}__content_256")
        if default:
            result["protocol_effect_vs_style_512"][key] = delta(default, PRIOR_STYLE_512[key])
        if default and variant:
            result["content_256_effect"][key] = delta(variant, default)
    return result


def fmt(value: Optional[float], digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def write_report(summary: dict) -> None:
    rows = ["| configuration | LPIPS | FID files | ArtFID files | FID inputs | ArtFID inputs | CFSD | SSIM | content | style | forward s | peak MB | params M | n |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, protocol in CONFIG_ORDER:
        entry = summary["configurations"].get(f"{key}__{protocol}")
        if not entry or "metrics" not in entry:
            continue
        row, sty = headline(entry), entry.get("stylise", {})
        rows.append(f"| {key} / {protocol} | {fmt(row['lpips_alex'], 4)} | {fmt(row['fid'], 2)} | {fmt(row['art_fid'], 2)} | {fmt(row['fid_inputs'], 2)} | "
                    f"{fmt(row['art_fid_inputs'], 2)} | {fmt(row['cfsd'], 4)} | {fmt(row['ssim'], 3)} | {fmt(row['content_upstream'], 3)} | "
                    f"{fmt(row['style_upstream'], 3)} | {fmt(sty.get('forward_seconds_mean'), 3)} | {fmt(sty.get('peak_memory_mb'), 0)} | "
                    f"{fmt(entry.get('parameters_m'), 3)} | {row['n']} |")
    for key, ref in PRIOR_STYLE_512.items():
        rows.append(f"| {key} / style 512 (previous notebook) | {ref['lpips_alex']:.4f} | {ref['fid']:.2f} | {ref['art_fid']:.2f} | - | - | {ref['cfsd']:.4f} | - | - | - | - | - | - | 800 |")
    rows.append(f"| published row | {PAPER_ROW['lpips_alex']:.4f} | {PAPER_ROW['fid']:.3f} | {PAPER_ROW['art_fid']:.3f} | - | - | {PAPER_ROW['cfsd']:.4f} | - | - | - | - | - | - | 800 |")
    with open(ARTIFACT_DIR / "table.md", "w") as handle:
        handle.write("\n".join(rows) + "\n")
    verdict = summary.get("criteria_result", {})
    protocol = summary.get("protocol", {})
    lines = ["# Two released checkpoints under the upstream default input protocol and one variant", "",
             f"Image source: {summary['image_source'].get('repository')} @ {summary['image_source'].get('head_commit', '')[:12]}, "
             f"counts {summary['image_source'].get('counts')}, all 512 x 512: {summary['image_source'].get('all_512_square')}.",
             f"Upstream checkout: {protocol.get('upstream', {}).get('head_commit', '')[:12]}; evidence all verified: {protocol.get('upstream', {}).get('all_verified')}.", "",
             "## Question and tolerance (fixed before the run)", "", f"- {CRITERIA['question']}", f"- tolerance: {TOLERANCE}",
             f"- {CRITERIA['readings_per_protocol']}", "", "## Result", "",
             f"- patch-8 close by protocol: {verdict.get('x8_close_by_protocol')}", f"- patch-4 close by protocol: {verdict.get('x4_close_by_protocol')}",
             f"- reading: {verdict.get('reading')}", ""]
    for name, readings in verdict.get("readings", {}).items():
        for which, close in readings.items():
            lines.append(f"- {name} [{which}] vs published: deltas {{{', '.join(f'{k}: {v:+.4f}' for k, v in close['deltas'].items())}}} close={close['close']}")
    lines += ["", f"- protocol effect (upstream default - style 512): {verdict.get('protocol_effect_vs_style_512')}",
              f"- content 256 effect (content 256 - upstream default): {verdict.get('content_256_effect')}", "", "## Upstream defaults read back", ""]
    for item in protocol.get("upstream", {}).get("items", []):
        lines.append(f"- {item['item']}: {item['file']} lines {item['lines'][0]}-{item['lines'][1]} verified={item['verified']}: {item['claim']}")
    lines += ["", "## Table", ""] + rows + [""]
    if summary["notes"]:
        lines += ["## Notes", ""] + [f"- {note}" for note in summary["notes"]] + [""]
    with open(ARTIFACT_DIR / "report.md", "w") as handle:
        handle.write("\n".join(lines) + "\n")


def write_grid(contents: list, styles: list) -> Optional[str]:
    """A small JPEG grid: photograph, painting as the network saw it, then one column per finished configuration."""
    tiles = []
    finished = [f"{key}__{protocol}" for key, protocol in CONFIG_ORDER if (TMP_ROOT / "stylised" / f"{key}__{protocol}").is_dir()]
    for content_index, style_index in GRID_PAIRS:
        content_stem, style_stem = contents[content_index][0], styles[style_index][0]
        tiles.append(torch.nn.functional.interpolate(contents[content_index][1], size=(256, 256), mode="bilinear", align_corners=False))
        tiles.append(torch.nn.functional.interpolate(styles[style_index][1], size=(256, 256), mode="bilinear", align_corners=False))
        for name in finished:
            path = TMP_ROOT / "stylised" / name / f"{content_stem}__{style_stem}.png"
            tiles.append(load_square(str(path), 256) if path.exists() else torch.zeros(1, 3, 256, 256))
    grid = make_grid(torch.cat(tiles), nrow=2 + len(finished), padding=2)
    target = ARTIFACT_DIR / "comparison_grid.jpg"
    save_image(grid, str(target))
    return target.name


def main() -> dict:
    environment.configure_logging()
    started = time.time()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "environment": describe_environment(),
                     "criteria": CRITERIA, "notes": [], "configurations": {}}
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
        summary["notes"].append("not every source image is 512 x 512; 'original size' then differs between photographs")

    summary["mamba_kernels"] = environment.install_mamba_kernels()
    repositories = environment.clone_repositories([UPSTREAM])
    evidence = verify_evidence(repositories[UPSTREAM])
    protocols = {name: dict(spec) for name, spec in PROTOCOLS.items()}
    if not evidence["all_verified"]:
        protocols["upstream_default"]["kind"] = "variant (the upstream evidence check failed; see protocol.upstream.items)"
        summary["notes"].append("upstream evidence check failed; the default protocol is labelled a variant")
    summary["protocol"] = {
        "upstream": evidence, "protocols": protocols, "style_size": STYLE_SIZE,
        "forward": "upstream two-input forward SaMam.forward(content, style) through the shared wrapper's forward_full; output clamped to [0, 1], saved as 8-bit PNG at model output size",
        "scan": "CUDA selective scan when the kernels install (matches the upstream default), otherwise the pure torch path",
        "fid_references": {"files": "the 40 paintings as files (512 x 512); Inception input Resize(512)",
                           "inputs": "the 40 paintings after the upstream style transform (short side 256), saved as PNG; Inception input Resize(512)"},
        "metric_suite": "shared suite: per-pair LPIPS (AlexNet), SSIM, CFSD, VGG content / style at the protocol's metric resolution (512 or 256); FID / ArtFID set-level",
        "differences_from_upstream_script": ["released checkpoints instead of the private default checkpoint path",
                                             "the patch-4 checkpoint (a variant on the patch-size default)",
                                             "the content_256 protocol (a variant, not a default)",
                                             "metrics are ours, not part of the upstream script"]}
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
    summary["inputs"]["style_input_sizes"] = sorted({tuple(tensor.shape[-2:]) for _, tensor in styles})
    contents_by_mode = {mode: [(Path(name).stem, load_content(str(content_root / name), mode)) for name in content_files]
                        for mode in sorted({spec["content"] for spec in PROTOCOLS.values()}, key=str)}
    summary["inputs"]["content_sizes"] = {str(mode): sorted({tuple(tensor.shape[-2:]) for _, tensor in items}) for mode, items in contents_by_mode.items()}
    save()

    models: dict = {}
    for key, protocol in CONFIG_ORDER:
        name = f"{key}__{protocol}"
        if time.time() - started > START_DEADLINE:
            summary["notes"].append(f"{name} skipped by the time box after {round(time.time() - started)} s")
            continue
        try:
            if key not in models:
                for other in list(models):
                    del models[other]
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                model, guard = build_guarded(repositories, weights, device, weights[CHECKPOINT_KEY[key]], summary["mamba_kernels"]["ok"])
                models[key] = (model, guard)
            model, guard = models[key]
            entry = evaluate_config(key, protocol, model, contents_by_mode[PROTOCOLS[protocol]["content"]], styles, eval_list,
                                    content_root, style_root, style_input_dir, weights, device, started + METRIC_DEADLINE)
            entry["cuda_guard"] = guard
            summary["configurations"][name] = entry
        except Exception as error:  # noqa: BLE001
            logger.exception("%s failed", name)
            summary["configurations"][name] = {"network": key, "protocol": protocol, "label": LABELS[key], "error": repr(error)[:400]}
            summary["notes"].append(f"{name} failed: {repr(error)[:200]}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        summary["criteria_result"] = judge(summary)
        save()

    try:
        summary["comparison_grid"] = write_grid(contents_by_mode["original"], styles)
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
from lab import protocol_eval  # noqa: E402

summary = protocol_eval.main()
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-dir", default="train/lab")
    parser.add_argument("--app-lab-dir", default="app/lab")
    parser.add_argument("--out", default="common/kernels/lab-quartz-05/main.ipynb")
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
        q4.cell("code", q4.writefile("protocol_eval.py", JOB_SOURCE)),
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
