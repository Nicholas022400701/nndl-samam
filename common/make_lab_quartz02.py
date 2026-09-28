"""Generate common/kernels/lab-quartz-02/main.ipynb (same-protocol baseline evaluation) from the sources below.

Usage: python3 common/make_lab_quartz02.py [--lab-dir train/lab] [--app-lab-dir app/lab] [--style-list results/r1/eval_list.json]
The metric modules (train/lab) and the model wrappers (app/lab) are copied verbatim into %%writefile cells;
only the job module and the driver cell are specific to this notebook.
"""
import argparse
import json
import uuid
from pathlib import Path

CONTENT_FILES = ["000000000139.jpg", "000000000285.jpg", "000000000632.jpg", "000000000724.jpg", "000000000776.jpg",
                 "000000000785.jpg", "000000000802.jpg", "000000000872.jpg", "000000000885.jpg", "000000001000.jpg",
                 "000000001268.jpg", "000000001296.jpg", "000000001353.jpg", "000000001425.jpg", "000000001490.jpg",
                 "000000001503.jpg", "000000001532.jpg", "000000001584.jpg", "000000001761.jpg", "000000001818.jpg"]

MARKDOWN_INTRO = """# Lab Quartz 02

This notebook scores two reference arbitrary style transfer networks, adaptive instance normalisation and a transformer-based model, with their released weights on exactly the protocol used earlier for the state-space network: twenty photographs times forty paintings, both resized on the short side and centre-cropped to 512 x 512, every output stored as an 8-bit PNG and scored with the shared metric suite (VGG content and style distances, LPIPS, SSIM, the patch self-similarity distance, and at set level FID and ArtFID against the forty paintings). The state-space network is run again in the same session as an anchor, so any drift of the pipeline shows up as a difference to the earlier numbers. Results go to `artifacts/summary.json`, `artifacts/table.md` and `artifacts/report.md`.
"""

CELL_PIP = "%pip install -q lpips scikit-image einops\n"

CELL_MKDIR = '''from pathlib import Path

Path("/kaggle/tmp/lab").mkdir(parents=True, exist_ok=True)
'''

INIT_SOURCE = '"""Shared modules of this notebook: runtime helpers, model wrappers, metrics and the evaluation job."""\n'

JOB_SOURCE = r'''"""Same-protocol evaluation of two reference networks and the state-space network on a fixed set of 800 pairs.

Twenty photographs and forty paintings are resized on the short side and centre-cropped to 512 x 512. Each
network stylises every pair, the outputs are stored as PNG files and scored with the shared metric suite:
VGG content and style distances, LPIPS, SSIM and the patch self-similarity distance per pair, and FID and
ArtFID against the forty paintings at set level. The state-space network is included as an anchor so that
the numbers can be compared with an earlier run of the same protocol.
"""
from __future__ import annotations

import logging
import statistics
import time
from pathlib import Path
from typing import Optional

import torch
from torchvision.utils import make_grid, save_image

from lab import environment
from lab.environment import ARTIFACT_DIR, INPUT_ROOT, TMP_ROOT, describe_environment, short_path, write_json
from lab.metrics_suite import evaluate_directory, load_raw, load_square
from lab.style_models import build_model

logger = logging.getLogger("baseline_eval")
RESOLUTION = 512
MODEL_ORDER = ("adain", "samam", "stytr2")
MODEL_LABELS = {"adain": "adaptive instance normalisation, released decoder",
                "samam": "state-space network, released patch-8 weights (anchor)",
                "stytr2": "transformer network, released iteration 160000 weights"}
WEIGHT_KEYS = ("samam_x8", "vgg", "art_inception", "adain_decoder", "stytr2_embedding", "stytr2_transformer",
               "stytr2_decoder")
START_DEADLINE = 3000.0  # No further network is started after this many seconds.
METRIC_DEADLINE = 3900.0  # The metric suite stops scoring pairs after this many seconds.
GRID_PAIRS = ((0, 0), (5, 7), (10, 15), (15, 29))  # (content index, painting index) shown in the comparison grid.
PREVIOUS_RUN = {"lpips_alex": 0.4695, "fid": 24.11, "art_fid": 36.89, "cfsd": 0.1341, "ssim": 0.580,
                "content_upstream": 1.156, "style_upstream": 1.150, "forward_seconds": 0.133, "peak_memory_mb": 256}
CONTENT_FILES = %s
STYLE_FILES = %s


def find_input(name: str, max_depth: int = 6) -> Path:
    """Locate a file or directory by name under the input root without assuming the mount layout."""
    for depth in range(1, max_depth + 1):
        pattern = "/".join(["*"] * (depth - 1) + [name])
        hits = sorted(INPUT_ROOT.glob(pattern))
        if hits:
            logger.info("found %%s at %%s", name, short_path(hits[0]))
            return hits[0]
    raise FileNotFoundError(f"{name} not found under {INPUT_ROOT}")


def synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def run_pair(model, name: str, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    """One stylised image; the anchor uses the upstream two-input forward, the baselines the cached style branch."""
    if name == "samam":
        return model.forward_full(content, style).clamp(0, 1)
    return model.stylize(content)


def stylise_all(model, name: str, contents: list[tuple[str, torch.Tensor]], styles: list[tuple[str, str]],
                output_dir: Path, device: torch.device) -> dict:
    """Stylise every pair, save PNG files named <content>__<painting>.png and time the forward passes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    first_style = load_square(styles[0][1], RESOLUTION).to(device)
    if name != "samam":
        model.set_style(first_style)
    for _ in range(2):
        run_pair(model, name, contents[0][1].to(device), first_style)  # Warm-up so that timings are representative.
    synchronise(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seconds: list[float] = []
    started = time.time()
    for style_index, (style_stem, style_path) in enumerate(styles):
        style = load_square(style_path, RESOLUTION).to(device)
        if name != "samam":
            model.set_style(style)
        for content_stem, content in contents:
            content = content.to(device)
            synchronise(device)
            tick = time.perf_counter()
            output = run_pair(model, name, content, style)
            synchronise(device)
            seconds.append(time.perf_counter() - tick)
            save_image(output.cpu(), str(output_dir / f"{content_stem}__{style_stem}.png"))
        if (style_index + 1) %% 10 == 0:
            logger.info("%%s: %%d/%%d paintings, %%.0f s", name, style_index + 1, len(styles), time.time() - started)
    return {"n_pairs": len(seconds), "forward_seconds_mean": statistics.fmean(seconds),
            "forward_seconds_median": statistics.median(seconds), "wall_seconds": round(time.time() - started, 1),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None}


def evaluate_model(name: str, repositories: dict, weights: dict, device: torch.device, use_cuda_scan: bool,
                   contents: list, styles: list, eval_list: Path, content_root: Path, painting_root: Path,
                   metric_deadline: float) -> dict:
    """Build one network, stylise the 800 pairs and score the directory with the shared metric suite."""
    output_dir = TMP_ROOT / "stylised" / name
    model = build_model(name, repositories, weights, device, use_cuda_scan=use_cuda_scan)
    entry = {"label": MODEL_LABELS[name], "parameters_m": round(model.parameter_count() / 1e6, 3),
             "load_report": getattr(model, "load_report", None)}
    entry["stylise"] = stylise_all(model, name, contents, styles, output_dir, device)
    logger.info("%%s stylised: %%s", name, entry["stylise"])
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    try:
        metrics = evaluate_directory(str(output_dir), str(content_root), str(painting_root), weights["vgg"], RESOLUTION,
                                     list_path=str(eval_list), device=str(device), art_inception_path=weights["art_inception"],
                                     with_cfsd=True, deadline=metric_deadline)
    except Exception as error:  # noqa: BLE001
        logger.exception("%%s: the metric suite failed", name)
        entry["metrics_error"] = repr(error)[:400]
        return entry
    write_json(ARTIFACT_DIR / f"pairs_{name}.json", metrics["rows"])
    entry["metrics"] = {key: metrics[key] for key in ("n", "partial", "aggregate", "set_level", "seconds") if key in metrics}
    logger.info("%%s scored: n=%%d partial=%%s set_level=%%s", name, metrics["n"], metrics["partial"], metrics.get("set_level"))
    return entry


def mean_of(entry: dict, key: str) -> Optional[float]:
    aggregate = entry.get("metrics", {}).get("aggregate", {})
    return aggregate[key]["mean"] if key in aggregate else None


def std_of(entry: dict, key: str) -> Optional[float]:
    aggregate = entry.get("metrics", {}).get("aggregate", {})
    return aggregate[key]["std"] if key in aggregate else None


def fmt(value: Optional[float], digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def table_rows(summary: dict) -> list[str]:
    """Markdown rows with the same columns as the earlier metrics table."""
    header = ["| network | pairs | LPIPS (alex) | FID | ArtFID | CFSD | content loss (relu4_1 + relu5_1) | "
              "style loss (5 layers) | SSIM | forward s / image (T4) | peak memory MB | parameters M |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows = []
    for name in MODEL_ORDER:
        entry = summary["models"].get(name)
        if not entry or "metrics" not in entry:
            rows.append(f"| {MODEL_LABELS[name]} | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        set_level = entry["metrics"].get("set_level", {})
        stylise = entry["stylise"]
        rows.append(f"| {MODEL_LABELS[name]} | {entry['metrics']['n']} | {fmt(mean_of(entry, 'lpips_alex'), 4)} | "
                    f"{fmt(set_level.get('fid'), 2)} | {fmt(set_level.get('art_fid'), 2)} | {fmt(mean_of(entry, 'cfsd'), 4)} | "
                    f"{fmt(mean_of(entry, 'content_upstream'), 3)} +- {fmt(std_of(entry, 'content_upstream'), 3)} | "
                    f"{fmt(mean_of(entry, 'style_upstream'), 3)} +- {fmt(std_of(entry, 'style_upstream'), 3)} | "
                    f"{fmt(mean_of(entry, 'ssim'), 3)} | {fmt(stylise['forward_seconds_mean'], 3)} | "
                    f"{fmt(stylise['peak_memory_mb'], 0)} | {fmt(entry['parameters_m'], 3)} |")
    previous = PREVIOUS_RUN
    rows.append(f"| state-space network, earlier run of the same protocol | 800 | {previous['lpips_alex']:.4f} | "
                f"{previous['fid']:.2f} | {previous['art_fid']:.2f} | {previous['cfsd']:.4f} | {previous['content_upstream']:.3f} | "
                f"{previous['style_upstream']:.3f} | {previous['ssim']:.3f} | {previous['forward_seconds']:.3f} | "
                f"{previous['peak_memory_mb']} | 19.772 |")
    return header + rows


def anchor_deltas(summary: dict) -> dict:
    """Differences between the anchor and the earlier run, positive when this run is larger."""
    entry = summary["models"].get("samam")
    if not entry or "metrics" not in entry:
        return {}
    set_level = entry["metrics"].get("set_level", {})
    current = {"lpips_alex": mean_of(entry, "lpips_alex"), "fid": set_level.get("fid"), "art_fid": set_level.get("art_fid"),
               "cfsd": mean_of(entry, "cfsd"), "ssim": mean_of(entry, "ssim"), "content_upstream": mean_of(entry, "content_upstream"),
               "style_upstream": mean_of(entry, "style_upstream"), "forward_seconds": entry["stylise"]["forward_seconds_mean"]}
    return {key: {"this_run": value, "earlier": PREVIOUS_RUN[key], "delta": None if value is None else value - PREVIOUS_RUN[key]}
            for key, value in current.items()}


def write_report(summary: dict) -> None:
    lines = ["# Lab Quartz 02 - reference networks under the shared protocol", "",
             f"Resolution {RESOLUTION}, {len(CONTENT_FILES)} photographs x {len(STYLE_FILES)} paintings, short-side resize and centre crop "
             "for both inputs, outputs saved as 8-bit PNG, FID against the forty paintings.", ""]
    lines += table_rows(summary) + [""]
    if summary.get("anchor_deltas"):
        lines += ["## Anchor against the earlier run", "", "| quantity | this run | earlier | delta |", "| --- | --- | --- | --- |"]
        for key, value in summary["anchor_deltas"].items():
            lines.append(f"| {key} | {fmt(value['this_run'], 4)} | {value['earlier']:.4f} | {fmt(value['delta'], 4)} |")
        lines.append("")
    if summary.get("notes"):
        lines += ["## Notes", ""] + [f"- {note}" for note in summary["notes"]] + [""]
    lines += ["## Environment", "", f"`{summary.get('environment')}`", f"CUDA selective scan: `{summary.get('mamba_kernels')}`", ""]
    with open(ARTIFACT_DIR / "report.md", "w") as handle:
        handle.write("\n".join(lines))
    with open(ARTIFACT_DIR / "table.md", "w") as handle:
        handle.write("\n".join(table_rows(summary)) + "\n")


def write_grid(contents: list, styles: list, content_root: Path, painting_root: Path) -> Optional[str]:
    """A small JPEG: rows are (photograph, painting, one column per network) for a few pairs."""
    names = [name for name in MODEL_ORDER if (TMP_ROOT / "stylised" / name).is_dir()]
    if not names:
        return None
    tiles = []
    for content_index, style_index in GRID_PAIRS:
        content_stem, content = contents[content_index]
        style_stem, style_path = styles[style_index]
        row = [content, load_square(style_path, RESOLUTION)]
        for name in names:
            path = TMP_ROOT / "stylised" / name / f"{content_stem}__{style_stem}.png"
            row.append(load_raw(str(path)) if path.exists() else torch.zeros(1, 3, RESOLUTION, RESOLUTION))
        tiles += [torch.nn.functional.interpolate(tile, size=(192, 192), mode="area") for tile in row]
    grid = make_grid(torch.cat(tiles), nrow=2 + len(names), padding=4, pad_value=1.0)
    target = ARTIFACT_DIR / "comparison_grid.jpg"
    save_image(grid, str(target))
    return "photograph | painting | " + " | ".join(names)


def main() -> dict:
    environment.configure_logging()
    started = time.time()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"started_at": time.strftime("%%Y-%%m-%%dT%%H:%%M:%%SZ", time.gmtime()), "resolution": RESOLUTION,
                     "protocol": "short-side resize + centre crop to 512 for photograph and painting; PNG outputs; "
                                 "FID/ArtFID against the 40 paintings; per-pair VGG, LPIPS, SSIM, CFSD",
                     "environment": describe_environment(), "notes": [], "models": {}, "previous_run_anchor": PREVIOUS_RUN}

    def save() -> None:
        summary["elapsed_seconds"] = round(time.time() - started, 1)
        write_json(ARTIFACT_DIR / "summary.json", summary)

    summary["mamba_kernels"] = environment.install_mamba_kernels()
    repositories = environment.clone_repositories(["SaMam", "StyTR-2", "pytorch-AdaIN"])
    weights = {key: str(find_input(environment.WEIGHT_FILES[key])) for key in WEIGHT_KEYS}
    content_root = find_input("coco2017") / "val2017"
    if not content_root.is_dir():
        content_root = find_input("val2017")
    try:
        painting_root = find_input("classes.csv").parent
    except FileNotFoundError:
        painting_root = find_input("Impressionism").parent
    summary["inputs"] = {"content_root": short_path(content_root), "painting_root": short_path(painting_root),
                         "weights": {key: short_path(path) for key, path in weights.items()}}
    eval_list = TMP_ROOT / "eval_list.json"
    write_json(eval_list, {"content": {"files": CONTENT_FILES}, "style": {"files": STYLE_FILES}})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    contents = [(Path(name).stem, load_square(str(content_root / name), RESOLUTION)) for name in CONTENT_FILES]
    styles = [(Path(relative).stem, str(painting_root / relative)) for relative in STYLE_FILES]
    save()

    for name in MODEL_ORDER:
        if time.time() - started > START_DEADLINE:
            summary["notes"].append(f"{name} skipped by the time box after {round(time.time() - started)} s")
            continue
        try:
            summary["models"][name] = evaluate_model(name, repositories, weights, device, summary["mamba_kernels"]["ok"],
                                                     contents, styles, eval_list, content_root, painting_root,
                                                     started + METRIC_DEADLINE)
        except Exception as error:  # noqa: BLE001
            logger.exception("%%s failed", name)
            summary["models"][name] = {"label": MODEL_LABELS[name], "error": repr(error)[:400]}
            summary["notes"].append(f"{name} failed: {repr(error)[:200]}")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        save()

    summary["anchor_deltas"] = anchor_deltas(summary)
    try:
        summary["comparison_grid"] = write_grid(contents, styles, content_root, painting_root)
    except Exception as error:  # noqa: BLE001
        summary["notes"].append(f"comparison grid failed: {repr(error)[:200]}")
    write_report(summary)
    summary["finished_at"] = time.strftime("%%Y-%%m-%%dT%%H:%%M:%%SZ", time.gmtime())
    save()
    logger.info("done in %%.0f s; artifacts: %%s", time.time() - started, sorted(path.name for path in ARTIFACT_DIR.iterdir()))
    return summary
'''

CELL_RUN = '''import sys

sys.path.insert(0, "/kaggle/tmp")
from lab import baseline_eval  # noqa: E402

summary = baseline_eval.main()
'''


def cell(kind: str, source: str) -> dict:
    """One notebook cell with a stable id."""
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
    parser.add_argument("--lab-dir", default="train/lab", help="Directory holding metrics_suite.py and inception_artfid.py.")
    parser.add_argument("--app-lab-dir", default="app/lab", help="Directory holding environment.py and style_models.py.")
    parser.add_argument("--style-list", default="results/r1/eval_list.json", help="Evaluation list with the 40 painting paths.")
    parser.add_argument("--out", default="common/kernels/lab-quartz-02/main.ipynb")
    args = parser.parse_args()
    lab, app_lab = Path(args.lab_dir), Path(args.app_lab_dir)
    style_files = json.load(open(args.style_list))["style"]["files"]
    assert len(style_files) == 40 and len(CONTENT_FILES) == 20
    job = JOB_SOURCE % (json.dumps(CONTENT_FILES, indent=None), json.dumps(style_files, indent=1))
    cells = [
        cell("markdown", MARKDOWN_INTRO),
        cell("code", CELL_PIP),
        cell("code", CELL_MKDIR),
        cell("code", writefile("__init__.py", INIT_SOURCE)),
        cell("code", writefile("environment.py", (app_lab / "environment.py").read_text())),
        cell("code", writefile("style_models.py", (app_lab / "style_models.py").read_text())),
        cell("code", writefile("inception_artfid.py", (lab / "inception_artfid.py").read_text())),
        cell("code", writefile("metrics_suite.py", (lab / "metrics_suite.py").read_text())),
        cell("code", writefile("baseline_eval.py", job)),
        cell("code", CELL_RUN),
    ]
    notebook = {"cells": cells,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False))
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
