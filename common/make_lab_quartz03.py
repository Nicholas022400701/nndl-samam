#!/usr/bin/env python3
"""Generate the lab-quartz-03 notebook: four networks on one nested painting pool, FID versus reference-pool size.

Reuses the proven pieces of lab-quartz-01 (in-memory Inception features, exact Frechet distance, bootstrap) and
lab-quartz-02 (module wiring, network wrappers). Pre-registered criterion: is the FID ranking of the networks at
N_r = 1000 the same as at N_r = 40?
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import make_lab_quartz as q1  # noqa: E402  (same directory)
import make_lab_quartz02 as q2  # noqa: E402

CONTENT_FILES = q1.CONTENT_FILES

MARKDOWN_INTRO = """# Lab Quartz 03

This notebook asks whether the ranking of four arbitrary style transfer networks by Frechet Inception Distance depends on the size of the reference set of paintings. The same twenty photographs are stylised by each network with the first forty paintings of one fixed, seeded ordering of a painting pool (800 images per network), and the resulting sets are scored against the first 40, 200 and 1000 paintings of that same ordering, and against paintings that were never used for stylisation. The criterion is fixed before the run: the order of the four networks at 1000 reference paintings is compared with the order at 40. A time-boxed extension continues the stylisation beyond forty paintings so that the curve can also be read with a growing stylised set. Results go to `artifacts/summary.json`, `artifacts/table.md`, `artifacts/report.md` and `artifacts/fid_vs_references.svg`.
"""

HELPERS = q1.CELL_MODEL[q1.CELL_MODEL.index("def quantise("):]  # quantise, FeatureBank, fid_fast, bootstrap helpers

JOB_HEAD = r'''"""FID of four networks against nested reference pools of 40, 200 and 1000 paintings.

Twenty photographs, one seeded ordering of a painting pool. Every network stylises the photographs with the
first forty paintings (800 images), Inception features are taken in memory after 8-bit quantisation, and the
Frechet distance is computed against the first N_r paintings of the ordering (the forty used ones are the first
forty) and against N_r paintings that were never used. A paired bootstrap resamples the same image rows and
reference columns for all networks to estimate how stable the ranking is at each N_r.
"""
from __future__ import annotations

import logging
import math
import statistics
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from lab import environment
from lab.environment import ARTIFACT_DIR, INPUT_ROOT, TMP_ROOT, describe_environment, short_path, write_json
from lab.metrics_suite import ArtInceptionFeatures, LpipsDistance, load_square
from lab.style_models import build_model

logger = logging.getLogger("pool_scan")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESOLUTION = 512
SEED = 0
K_MAIN = 40  # Paintings used for stylisation by every network (mandatory part, 800 images).
K_MAX = 100  # Upper bound of the time-boxed extension.
REFERENCE_SIZES = (40, 200, 1000)
SCAN_POOL = 1000  # First part of the seeded ordering: references that include the used paintings.
DISJOINT_POOL = 1000  # Second part of the ordering: references never used for stylisation.
STYLISE_DEADLINE = 1900.0  # No new painting is started in the extension after this many seconds.
ANALYSIS_DEADLINE = 2300.0  # Optional analyses are skipped after this many seconds.
BOOTSTRAP_REPLICATES = 200
NETWORKS = (("adain", "adain", None), ("samam_x8", "samam", "samam_x8"), ("stytr2", "stytr2", None),
            ("samam_x4", "samam", "samam_x4"))  # (key, wrapper name, checkpoint key)
LABELS = {"adain": "adaptive instance normalisation, released decoder",
          "samam_x8": "state-space network, released patch-8 weights",
          "stytr2": "transformer network, released iteration 160000 weights",
          "samam_x4": "state-space network, released patch-4 weights"}
WEIGHT_KEYS = ("samam_x8", "samam_x4", "vgg", "art_inception", "adain_decoder", "stytr2_embedding",
               "stytr2_transformer", "stytr2_decoder")
CRITERION = ("Pre-registered: rank the four networks by FID of the fixed 800 stylised images against the first "
             "N_r paintings of the seeded pool ordering. The ranking at N_r = 1000 is compared with the ranking at "
             "N_r = 40 (the forty paintings used for stylisation). Consistent means identical order; the pairwise "
             "orders patch-8 versus transformer, patch-8 versus adaptive instance normalisation and patch-4 versus "
             "patch-8 are reported separately with their paired-bootstrap frequencies. The disjoint-reference "
             "variant and the growing-set extension are secondary readings.")
CONTENT_FILES = __CONTENT_FILES__

STARTED_AT = time.time()


def elapsed() -> float:
    return time.time() - STARTED_AT


def find_input(name: str, max_depth: int = 6) -> Path:
    """Locate a file or directory by name under the input root without assuming the mount layout."""
    for depth in range(1, max_depth + 1):
        pattern = "/".join(["*"] * (depth - 1) + [name])
        hits = sorted(INPUT_ROOT.glob(pattern))
        if hits:
            logger.info("found %s at %s", name, short_path(hits[0]))
            return hits[0]
    raise FileNotFoundError(f"{name} not found under {INPUT_ROOT}")


def synchronise() -> None:
    if DEVICE == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def run_pair(model, wrapper: str, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    """One stylised image; the state-space wrappers use the upstream two-input forward."""
    if wrapper == "samam":
        return model.forward_full(content, style).clamp(0, 1)
    return model.stylize(content)


'''

JOB_BODY = r'''

def features_of_paths(bank: "FeatureBank", paths: list, batch: int = 20) -> np.ndarray:
    """Inception features of paintings read from files, in batches, with the same resize and crop as the inputs."""
    chunks = []
    for start in range(0, len(paths), batch):
        images = torch.cat([load_square(str(path), RESOLUTION) for path in paths[start:start + batch]])
        chunks.append(bank.features(images))
    return np.concatenate(chunks) if chunks else np.zeros((0, 2048))


def stylise_painting(model, wrapper: str, contents: torch.Tensor, style: torch.Tensor, bank: "FeatureBank",
                     store: dict) -> None:
    """Stylise all photographs with one painting; append features, LPIPS values and forward seconds."""
    if wrapper != "samam":
        model.set_style(style)
    outputs = []
    for index in range(contents.shape[0]):
        synchronise()
        tick = time.perf_counter()
        output = run_pair(model, wrapper, contents[index:index + 1], style)
        synchronise()
        store["seconds"].append(time.perf_counter() - tick)
        outputs.append(output)
    batch = quantise(torch.cat(outputs))
    store["features"].append(bank.features(batch))
    store["lpips"].append(bank.lpips_pairs(batch, contents))
    store["paintings"] += 1


def ranking(values: dict) -> list:
    """Network keys ordered by increasing FID."""
    return [key for key, _ in sorted(values.items(), key=lambda item: item[1])]


def main() -> dict:
    environment.configure_logging()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resolution": RESOLUTION,
                     "seed": SEED, "criterion": CRITERION, "environment": describe_environment(), "notes": [],
                     "networks": {}, "reference_sizes": list(REFERENCE_SIZES), "k_main": K_MAIN}

    def save() -> None:
        summary["elapsed_seconds"] = round(elapsed(), 1)
        write_json(ARTIFACT_DIR / "summary.json", summary)

    save()
    summary["mamba_kernels"] = environment.install_mamba_kernels()
    repositories = environment.clone_repositories(["SaMam", "StyTR-2", "pytorch-AdaIN"])
    weights = {key: str(find_input(environment.WEIGHT_FILES[key])) for key in WEIGHT_KEYS}
    content_root = find_input("coco2017") / "val2017"
    if not content_root.is_dir():
        content_root = find_input("val2017")
    pool_dir = find_input("lab-subset") / "data512" / "style"
    pool = sorted(path for path in pool_dir.iterdir() if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
    order = np.random.RandomState(SEED).permutation(len(pool))
    scan_paths = [pool[index] for index in order[:SCAN_POOL]]
    disjoint_paths = [pool[index] for index in order[SCAN_POOL:SCAN_POOL + DISJOINT_POOL]]
    summary["inputs"] = {"content_root": short_path(content_root), "painting_pool": short_path(pool_dir),
                         "painting_pool_size": len(pool), "scan_pool": len(scan_paths), "disjoint_pool": len(disjoint_paths),
                         "first_paintings": [path.name for path in scan_paths[:5]],
                         "weights": {key: short_path(path) for key, path in weights.items()}}
    device = torch.device(DEVICE)
    contents = torch.cat([load_square(str(content_root / name), RESOLUTION) for name in CONTENT_FILES]).to(device)
    logger.info("photographs %s, pool %d paintings, first five %s", tuple(contents.shape), len(pool),
                summary["inputs"]["first_paintings"])
    save()

    bank = FeatureBank(Path(weights["art_inception"]))
    started = time.time()
    scan_reference = features_of_paths(bank, scan_paths)
    disjoint_reference = features_of_paths(bank, disjoint_paths)
    summary["reference_features_seconds"] = round(time.time() - started, 1)
    logger.info("reference features: %d + %d paintings in %.0f s", scan_reference.shape[0], disjoint_reference.shape[0],
                time.time() - started)
    features_dir = ARTIFACT_DIR / "features"
    features_dir.mkdir(exist_ok=True)
    np.save(features_dir / "scan_references.npy", scan_reference.astype(np.float32))
    np.save(features_dir / "disjoint_references.npy", disjoint_reference.astype(np.float32))
    save()

    models: dict = {}
    stores: dict = {}
    for key, wrapper, checkpoint_key in NETWORKS:
        try:
            tick = time.time()
            model = build_model(wrapper, repositories, weights, device,
                                samam_checkpoint=weights[checkpoint_key] if checkpoint_key else None,
                                use_cuda_scan=bool(summary["mamba_kernels"]["ok"]))
            models[key] = (model, wrapper)
            stores[key] = {"features": [], "lpips": [], "seconds": [], "paintings": 0}
            summary["networks"][key] = {"label": LABELS[key], "parameters_m": round(model.parameter_count() / 1e6, 3),
                                        "build_seconds": round(time.time() - tick, 1)}
            style = load_square(str(scan_paths[0]), RESOLUTION).to(device)
            if wrapper != "samam":
                model.set_style(style)
            for _ in range(2):
                run_pair(model, wrapper, contents[:1], style)  # Warm-up so that timings are representative.
            logger.info("%s built: %.3f M parameters", key, summary["networks"][key]["parameters_m"])
        except Exception as error:  # noqa: BLE001
            logger.exception("%s could not be built", key)
            summary["networks"][key] = {"label": LABELS[key], "error": repr(error)[:400]}
            summary["notes"].append(f"{key} failed to build: {repr(error)[:200]}")
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
    save()

    # Mandatory pass: every network stylises the photographs with the first K_MAIN paintings.
    for key, (model, wrapper) in list(models.items()):
        started = time.time()
        try:
            for painting_index in range(K_MAIN):
                style = load_square(str(scan_paths[painting_index]), RESOLUTION).to(device)
                stylise_painting(model, wrapper, contents, style, bank, stores[key])
                if (painting_index + 1) % 10 == 0:
                    logger.info("%s: %d/%d paintings, %.0f s", key, painting_index + 1, K_MAIN, time.time() - started)
            entry = summary["networks"][key]
            entry["main_pass"] = {"paintings": stores[key]["paintings"], "n_stylised": 20 * stores[key]["paintings"],
                                  "wall_seconds": round(time.time() - started, 1),
                                  "forward_seconds_mean": statistics.fmean(stores[key]["seconds"]),
                                  "forward_seconds_median": statistics.median(stores[key]["seconds"])}
        except Exception as error:  # noqa: BLE001
            logger.exception("%s failed during the main pass", key)
            summary["networks"][key]["error"] = repr(error)[:400]
            summary["notes"].append(f"{key} failed in the main pass after {stores[key]['paintings']} paintings: {repr(error)[:200]}")
            models.pop(key, None)
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        save()

    # Time-boxed extension: more paintings for every network in turn, so the curve can be read with a growing set.
    extension_started = time.time()
    for painting_index in range(K_MAIN, K_MAX):
        if elapsed() > STYLISE_DEADLINE:
            summary["notes"].append(f"extension stopped by the time box before painting {painting_index}")
            break
        style = load_square(str(scan_paths[painting_index]), RESOLUTION).to(device)
        for key, (model, wrapper) in list(models.items()):
            try:
                stylise_painting(model, wrapper, contents, style, bank, stores[key])
            except Exception as error:  # noqa: BLE001
                logger.exception("%s failed in the extension", key)
                summary["notes"].append(f"{key} failed in the extension at painting {painting_index}: {repr(error)[:200]}")
                models.pop(key, None)
        if (painting_index + 1) % 10 == 0:
            logger.info("extension: %d paintings, %.0f s", painting_index + 1, time.time() - extension_started)
            save()
    summary["extension"] = {"paintings_reached": {key: stores[key]["paintings"] for key in stores},
                            "wall_seconds": round(time.time() - extension_started, 1)}
    if DEVICE == "cuda":
        summary["peak_memory_mb_all_networks_resident"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    save()

    # Analysis.
    scan_t = to_device(scan_reference)
    disjoint_t = to_device(disjoint_reference)
    features: dict = {}
    lpips_values: dict = {}
    for key, store in stores.items():
        if store["paintings"] < K_MAIN:
            summary["notes"].append(f"{key} has only {store['paintings']} paintings; excluded from the ranking")
            continue
        features[key] = to_device(np.concatenate(store["features"]))
        lpips_values[key] = np.concatenate(store["lpips"])
        np.save(features_dir / f"stylised_{key}.npy", np.concatenate(store["features"]).astype(np.float32))
        np.save(features_dir / f"lpips_{key}.npy", lpips_values[key].astype(np.float32))
        entry = summary["networks"][key]
        fixed = features[key][:20 * K_MAIN]
        lpips_mean = float(lpips_values[key][:20 * K_MAIN].mean())
        entry["lpips_mean_fixed_800"] = lpips_mean
        entry["by_reference_size"] = {}
        for n_r in REFERENCE_SIZES:
            fid_first = fid_fast(fixed, scan_t[:n_r])
            fid_disjoint = fid_fast(fixed, disjoint_t[:n_r])
            entry["by_reference_size"][str(n_r)] = {
                "fid_fixed_800_vs_first_references": fid_first,
                "art_fid_fixed_800_vs_first_references": art_fid(fid_first, lpips_mean),
                "fid_fixed_800_vs_disjoint_references": fid_disjoint,
                "art_fid_fixed_800_vs_disjoint_references": art_fid(fid_disjoint, lpips_mean)}
        entry["growing_set"] = {}
        for k in (40, 60, 80, 100):
            if k <= store["paintings"]:
                grown = features[key][:20 * k]
                fid_grown = fid_fast(grown, scan_t[:k])
                entry["growing_set"][str(k)] = {"n_stylised": 20 * k, "fid_vs_first_k_references": fid_grown,
                                                "lpips_mean": float(lpips_values[key][:20 * k].mean()),
                                                "art_fid": art_fid(fid_grown, float(lpips_values[key][:20 * k].mean())),
                                                "fid_vs_1000_disjoint": fid_fast(grown, disjoint_t)}
        logger.info("%s: %s", key, {n_r: round(v["fid_fixed_800_vs_first_references"], 3) for n_r, v in entry["by_reference_size"].items()})
    save()

    # Rankings and the pre-registered criterion.
    ranked = list(features)
    summary["ranking"] = {}
    for variant in ("fid_fixed_800_vs_first_references", "fid_fixed_800_vs_disjoint_references"):
        summary["ranking"][variant] = {}
        for n_r in REFERENCE_SIZES:
            values = {key: summary["networks"][key]["by_reference_size"][str(n_r)][variant] for key in ranked}
            summary["ranking"][variant][str(n_r)] = {"order": ranking(values), "values": values}
    first = summary["ranking"]["fid_fixed_800_vs_first_references"]
    if str(REFERENCE_SIZES[0]) in first and str(REFERENCE_SIZES[-1]) in first:
        order_small = first[str(REFERENCE_SIZES[0])]["order"]
        order_large = first[str(REFERENCE_SIZES[-1])]["order"]
        pairs = {"samam_x8_before_stytr2": ("samam_x8", "stytr2"), "samam_x8_before_adain": ("samam_x8", "adain"),
                 "samam_x4_before_samam_x8": ("samam_x4", "samam_x8")}
        pairwise = {}
        for name, (a, b) in pairs.items():
            if a in ranked and b in ranked:
                pairwise[name] = {str(n_r): first[str(n_r)]["values"][a] < first[str(n_r)]["values"][b] for n_r in REFERENCE_SIZES}
        summary["criterion_result"] = {"order_at_smallest": order_small, "order_at_largest": order_large,
                                       "consistent": order_small == order_large, "pairwise_first_references": pairwise}
        logger.info("criterion: %s", summary["criterion_result"])
    save()

    # Paired bootstrap: the same image rows and reference columns for every network at each N_r.
    if elapsed() < ANALYSIS_DEADLINE and len(ranked) >= 2:
        rng = np.random.RandomState(SEED + 3)
        summary["paired_bootstrap"] = {"replicates": BOOTSTRAP_REPLICATES, "by_reference_size": {}}
        n_images = 20 * K_MAIN
        for n_r in REFERENCE_SIZES:
            started = time.time()
            counts = {"same_order_as_point_estimate": 0}
            pair_counts = {name: 0 for name in ("samam_x8_before_stytr2", "samam_x8_before_adain", "samam_x4_before_samam_x8")}
            per_network = {key: [] for key in ranked}
            point_order = first[str(n_r)]["order"]
            for _ in range(BOOTSTRAP_REPLICATES):
                rows = torch.as_tensor(rng.randint(0, n_images, n_images), device=DEVICE)
                cols = torch.as_tensor(rng.randint(0, n_r, n_r), device=DEVICE)
                references = scan_t[:n_r][cols]
                values = {key: fid_fast(features[key][:n_images][rows], references) for key in ranked}
                for key in ranked:
                    per_network[key].append(values[key])
                if ranking(values) == point_order:
                    counts["same_order_as_point_estimate"] += 1
                for name, (a, b) in (("samam_x8_before_stytr2", ("samam_x8", "stytr2")),
                                     ("samam_x8_before_adain", ("samam_x8", "adain")),
                                     ("samam_x4_before_samam_x8", ("samam_x4", "samam_x8"))):
                    if a in values and b in values and values[a] < values[b]:
                        pair_counts[name] += 1
            summary["paired_bootstrap"]["by_reference_size"][str(n_r)] = {
                "frequency_same_order": counts["same_order_as_point_estimate"] / BOOTSTRAP_REPLICATES,
                "pairwise_frequency": {name: count / BOOTSTRAP_REPLICATES for name, count in pair_counts.items()
                                       if all(k in ranked for k in name.replace("_before_", " ").split())},
                "per_network": {key: percentile_summary(values) for key, values in per_network.items()},
                "seconds": round(time.time() - started, 1)}
            logger.info("paired bootstrap n_r=%d: %s", n_r, summary["paired_bootstrap"]["by_reference_size"][str(n_r)]["pairwise_frequency"])
            save()
            if elapsed() > ANALYSIS_DEADLINE:
                summary["notes"].append(f"paired bootstrap stopped by the time box after n_r={n_r}")
                break
    else:
        summary["notes"].append("paired bootstrap skipped by the time box")

    write_report(summary, ranked)
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    logger.info("done in %.0f s; artifacts: %s", elapsed(), sorted(path.name for path in ARTIFACT_DIR.iterdir()))
    return summary


def write_report(summary: dict, ranked: list) -> None:
    """Markdown table, report and one figure."""
    lines = ["| network | parameters M | forward s / image | LPIPS (800) | " +
             " | ".join(f"FID vs first {n_r}" for n_r in REFERENCE_SIZES) + " | " +
             " | ".join(f"FID vs {n_r} unused" for n_r in REFERENCE_SIZES) + " | ArtFID at 40 | ArtFID at 1000 |",
             "| --- | --- | --- | --- | " + " | ".join("---" for _ in REFERENCE_SIZES * 2) + " | --- | --- |"]
    for key in ranked:
        entry = summary["networks"][key]
        by = entry["by_reference_size"]
        lines.append(f"| {LABELS[key]} | {entry['parameters_m']:.3f} | {entry['main_pass']['forward_seconds_mean']:.3f} | "
                     f"{entry['lpips_mean_fixed_800']:.4f} | " +
                     " | ".join(f"{by[str(n_r)]['fid_fixed_800_vs_first_references']:.2f}" for n_r in REFERENCE_SIZES) + " | " +
                     " | ".join(f"{by[str(n_r)]['fid_fixed_800_vs_disjoint_references']:.2f}" for n_r in REFERENCE_SIZES) +
                     f" | {by[str(REFERENCE_SIZES[0])]['art_fid_fixed_800_vs_first_references']:.2f} | "
                     f"{by[str(REFERENCE_SIZES[-1])]['art_fid_fixed_800_vs_first_references']:.2f} |")
    with open(ARTIFACT_DIR / "table.md", "w") as handle:
        handle.write("\n".join(lines) + "\n")
    report = ["# Lab Quartz 03 - FID ranking of four networks versus the size of the reference pool", "",
              f"Resolution {RESOLUTION}, {len(CONTENT_FILES)} photographs, first {K_MAIN} paintings of a seeded pool ordering "
              f"(seed {SEED}) stylised by every network (800 images), features quantised to 8 bits before the Inception network.", "",
              "## Criterion", "", summary["criterion"], ""]
    result = summary.get("criterion_result")
    if result:
        report += [f"Order at N_r = {REFERENCE_SIZES[0]}: {result['order_at_smallest']}",
                   f"Order at N_r = {REFERENCE_SIZES[-1]}: {result['order_at_largest']}",
                   f"Consistent: {result['consistent']}", f"Pairwise (first references): {result['pairwise_first_references']}", ""]
    report += ["## Table", ""] + lines + [""]
    boot = summary.get("paired_bootstrap", {}).get("by_reference_size", {})
    if boot:
        report += ["## Paired bootstrap", "", f"{summary['paired_bootstrap']['replicates']} replicates, same rows and columns for every network.", ""]
        for n_r, entry in boot.items():
            report.append(f"- N_r = {n_r}: same order as the point estimate {entry['frequency_same_order']:.2f}; pairwise {entry['pairwise_frequency']}")
        report.append("")
    growing = {key: summary["networks"][key].get("growing_set", {}) for key in ranked}
    if any(growing.values()):
        report += ["## Growing stylised set (20 x K images versus the first K paintings)", "",
                   "| network | " + " | ".join(f"K = {k}" for k in (40, 60, 80, 100)) + " |", "| --- | --- | --- | --- | --- |"]
        for key in ranked:
            report.append(f"| {LABELS[key]} | " + " | ".join(
                f"{growing[key][str(k)]['fid_vs_first_k_references']:.2f}" if str(k) in growing[key] else "n/a" for k in (40, 60, 80, 100)) + " |")
        report.append("")
    if summary.get("notes"):
        report += ["## Notes", ""] + [f"- {note}" for note in summary["notes"]] + [""]
    report += ["## Environment", "", f"`{summary.get('environment')}`", f"CUDA selective scan: `{summary.get('mamba_kernels')}`", ""]
    with open(ARTIFACT_DIR / "report.md", "w") as handle:
        handle.write("\n".join(report))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for key in ranked:
            by = summary["networks"][key]["by_reference_size"]
            axes[0].plot(REFERENCE_SIZES, [by[str(n_r)]["fid_fixed_800_vs_first_references"] for n_r in REFERENCE_SIZES], marker="o", label=key)
            axes[1].plot(REFERENCE_SIZES, [by[str(n_r)]["fid_fixed_800_vs_disjoint_references"] for n_r in REFERENCE_SIZES], marker="s", label=key)
        for axis, title in zip(axes, ("fixed 800 stylised vs first N_r paintings (40 used)", "fixed 800 stylised vs N_r unused paintings")):
            axis.set_xscale("log")
            axis.set_xlabel("reference paintings N_r")
            axis.set_ylabel("FID")
            axis.set_title(title, fontsize=10)
            axis.grid(alpha=0.3)
            axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(ARTIFACT_DIR / "fid_vs_references.svg")
        plt.close(figure)
    except Exception as error:  # noqa: BLE001
        logger.warning("figure skipped: %r", error)
'''

CELL_RUN = '''import sys

sys.path.insert(0, "/kaggle/tmp")
from lab import pool_scan  # noqa: E402

summary = pool_scan.main()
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
    parser.add_argument("--out", default="common/kernels/lab-quartz-03/main.ipynb")
    args = parser.parse_args()
    lab, app_lab = Path(args.lab_dir), Path(args.app_lab_dir)
    assert len(CONTENT_FILES) == 20
    helpers = HELPERS.replace("DEVICE)", "DEVICE)")  # helpers refer to the module-level DEVICE string
    job = JOB_HEAD.replace("__CONTENT_FILES__", json.dumps(CONTENT_FILES, indent=None)) + helpers + JOB_BODY
    cells = [
        cell("markdown", MARKDOWN_INTRO),
        cell("code", q2.CELL_PIP),
        cell("code", q2.CELL_MKDIR),
        cell("code", writefile("__init__.py", q2.INIT_SOURCE)),
        cell("code", writefile("environment.py", (app_lab / "environment.py").read_text())),
        cell("code", writefile("style_models.py", (app_lab / "style_models.py").read_text())),
        cell("code", writefile("inception_artfid.py", (lab / "inception_artfid.py").read_text())),
        cell("code", writefile("metrics_suite.py", (lab / "metrics_suite.py").read_text())),
        cell("code", writefile("pool_scan.py", job)),
        cell("code", CELL_RUN),
    ]
    notebook = {"cells": cells,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False))
    Path(out.parent / "pool_scan_preview.py").write_text(job)
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(cells)} cells); job module {len(job)} chars")


if __name__ == "__main__":
    main()
