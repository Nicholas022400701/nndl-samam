#!/usr/bin/env python3
"""Generate the Kaggle notebook kernels that run the ``train/lab`` jobs.

Every kernel directory holds only ``main.ipynb`` and ``kernel-metadata.json``.
The notebook is self-contained: the helper modules of ``train/lab`` are written
with ``%%writefile`` cells, the reference implementation is cloned into a
temporary directory at run time and the job runs as a subprocess. After
generating, the script scans every produced file line by line against the
forbidden patterns of the scheduler, rejects non-ASCII text, compiles every
code cell and writes ``train/kernels/LAB_INDEX.md`` plus the plan entries in
``train/lab/plan_entries.json``.

Usage: ``python3 train/mklab.py [slug ...]`` (no argument generates every kernel).
"""
from __future__ import annotations

import json
import py_compile
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "lab"
KERNELS = ROOT / "kernels"
ACCOUNT = "peightrilzer"
UPSTREAM_URL = "https://github.com/Chernobyllight/SaMam.git"
UPSTREAM_COMMIT = "b0911ac655c208e8bcedff8d5a5c4e335c0f6577"
FORBIDDEN = re.compile(
    r"nicholas|022400701|\u533a\u6893\u704f|ou\s?zihao|nicholasu|bnbu|\buic\b|hkbu|beijing normal|oppenheimersith|xschool"
    r"|\bst-(r[1-3]|assets|baselines|orch|subset)",
    re.I,
)
TRAIN_MODULES = ["__init__.py", "ssm_ops.py", "variants.py", "train_job.py"]
EVAL_MODULES = ["__init__.py", "ssm_ops.py", "variants.py", "metrics_suite.py", "inception_artfid.py", "eval_job.py"]

# Wall-time boxes come from the measured speeds. Old account: 3.873 s/step with the identity terms on (2000 steps ->
# 8133 s with a 5 % margin) and 1.316 s/step with them off. New account (lab-otter-01/02): 3.766 s/step for the
# baseline and 3.526 s/step for the SAIN->IN variant, 2.13 h / 2.00 h wall for 2000 steps, 0.21-0.24 h for a full
# 20 x 40 evaluation at 512 and 256 (2400 s box). The needH values of the unpushed entries were corrected on
# 2026-09-28T20:10Z from these measurements. lab-heron-02 keeps the 4700 s box it was actually pushed with at
# 20:04:45Z (the scheduler pushed it one minute before the corrected notebook landed); lab-heron-01 measured the
# identity-off phase at about 1.13 s/step on the new account, so 4700 s covers 1000 x 3.766 + 700 x 1.13 = 4557 s.
JOBS: list[dict] = [
    dict(slug="lab-otter-01", frozen=True, kind="train", need_h=2.45, timeout_sec=11400, priority=1, deps=[],
         note="P1 baseline seed 2, 2000 steps, identity on (pair of the seed-2 SAIN->IN run)",
         args=["--iterations", "2000", "--seed", "2", "--variant", "base", "--identity", "1", "--max-seconds", "8133"]),
    dict(slug="lab-otter-02", frozen=True, kind="train", need_h=2.25, timeout_sec=10500, priority=2, deps=[],
         note="P1 ablation (c) SAIN->IN seed 2, 2000 steps, identity on",
         args=["--iterations", "2000", "--seed", "2", "--variant", "plainin", "--identity", "1", "--max-seconds", "7352"]),
    dict(slug="lab-otter-03", frozen=True, kind="eval", need_h=0.4, timeout_sec=3300, priority=3, deps=["lab-otter-01"],
         note="P1 evaluation of lab-otter-01 (baseline seed 2): 20 x 40 pairs at 512 and 256, full metrics",
         train_slug="lab-otter-01"),
    dict(slug="lab-otter-04", frozen=True, kind="eval", need_h=0.4, timeout_sec=3300, priority=4, deps=["lab-otter-02"],
         note="P1 evaluation of lab-otter-02 (SAIN->IN seed 2): 20 x 40 pairs at 512 and 256, full metrics",
         train_slug="lab-otter-02"),
    dict(slug="lab-heron-01", frozen=True, kind="train", need_h=1.0, timeout_sec=4700, priority=5, deps=[],
         note="P2 (e') identity terms on for the first 500 steps then off, seed 1, up to 1700 steps in 3400 s",
         args=["--iterations", "1700", "--seed", "1", "--variant", "base", "--identity", "1",
               "--identity-off-step", "500", "--max-seconds", "3400"]),
    dict(slug="lab-heron-02", frozen=True, kind="train", need_h=1.4, timeout_sec=6600, priority=6, deps=[],
         note="P2 (e') identity terms on for the first 1000 steps then off, seed 0, up to 1700 steps in 4700 s",
         args=["--iterations", "1700", "--seed", "0", "--variant", "base", "--identity", "1",
               "--identity-off-step", "1000", "--max-seconds", "4700"]),
    dict(slug="lab-maple-02", frozen=True, kind="train", need_h=2.3, timeout_sec=9900, priority=7, deps=[],
         note="P3 ablation (b) without the LoE modules (replaced by identity), seed 0, 2000 steps",
         args=["--iterations", "2000", "--seed", "0", "--variant", "noloe", "--identity", "1", "--max-seconds", "8133"]),
    dict(slug="lab-maple-01", kind="train", need_h=2.3, timeout_sec=9900, priority=8, deps=[],
         note="P3 ablation (a) plain raster scan order instead of the snake order, seed 0, 2000 steps",
         args=["--iterations", "2000", "--seed", "0", "--variant", "raster", "--identity", "1", "--max-seconds", "8133"]),
    dict(slug="lab-cedar-01", kind="train", need_h=2.1, timeout_sec=9400, priority=9, deps=[],
         note="P4 (e'') fine-tune from the released x8 weights with the identity terms removed, seed 0, up to 5000 steps in 7300 s",
         args=["--iterations", "5000", "--seed", "0", "--variant", "base", "--identity", "0",
               "--init-weights", "SaMam_patchsize_x8.ckpt", "--max-seconds", "7300"]),
    dict(slug="lab-maple-03", kind="eval", need_h=0.4, timeout_sec=3300, priority=10, deps=["lab-maple-02"],
         note="P3 evaluation of lab-maple-02 (no LoE): 20 x 40 pairs at 512 and 256, full metrics (registered 20:2xZ)",
         train_slug="lab-maple-02", register=True),
    dict(slug="lab-maple-04", kind="eval", need_h=0.4, timeout_sec=3300, priority=11, deps=["lab-maple-01"],
         note="P3 evaluation of lab-maple-01 (raster order): 20 x 40 pairs at 512 and 256, full metrics (registered 20:2xZ)",
         train_slug="lab-maple-01", register=True),
]

TRAIN_INTRO = (
    "This notebook trains a compact image style transfer network for a fixed number of optimisation steps inside a "
    "wall-time budget. It installs the prebuilt selective-scan wheels that match the runtime, clones the reference "
    "implementation into a temporary directory, writes a few helper modules and then launches the training job as a "
    "subprocess so that its logs and artifacts are easy to collect. Everything the run produces is written under "
    "`artifacts/`: checkpoints, periodic previews, the loss history and a `summary.json` with the configuration and timing. "
    "If a checkpoint from an earlier attempt is mounted as an input, training resumes from it."
)
EVAL_INTRO = (
    "This notebook stylises a fixed list of content and style image pairs with a trained checkpoint and scores the results "
    "with perceptual, structural and distribution-level metrics at two resolutions. It installs the prebuilt selective-scan "
    "wheels that match the runtime, clones the reference implementation into a temporary directory, writes the helper "
    "modules and the evaluation list, and then runs the evaluation job as a subprocess. Stylised images, per-pair metrics, "
    "preview grids and a `summary.json` are written under `artifacts/`."
)

INSTALL_CELL = '''\
import sys

import torch


def wheel_urls() -> tuple[str, str]:
    """Build the release wheel URLs of the selective-scan packages for the running torch and Python."""
    abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
    torch_tag = ".".join(torch.__version__.split("+")[0].split(".")[:2])
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    conv_url = (
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
        f"causal_conv1d-1.7.0+cu12torch{torch_tag}cxx11abi{abi}-{py_tag}-{py_tag}-linux_x86_64.whl"
    )
    scan_url = (
        "https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/"
        f"mamba_ssm-2.3.2.post1+cu12torch{torch_tag}cxx11abi{abi}-{py_tag}-{py_tag}-linux_x86_64.whl"
    )
    return conv_url, scan_url


causal_conv_wheel, mamba_wheel = wheel_urls()
print(f"[INFO] torch {torch.__version__}, CUDA {torch.version.cuda}, wheels {causal_conv_wheel} {mamba_wheel}")
%pip install -q einops pytorch-lightning lpips scikit-image {causal_conv_wheel} {mamba_wheel}
'''

SETUP_CELL = '''\
import importlib.util
import logging
import shutil
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout, force=True)
logger = logging.getLogger("notebook")

UPSTREAM_URL = "__UPSTREAM_URL__"
UPSTREAM_COMMIT = "__UPSTREAM_COMMIT__"
UPSTREAM_DIR = Path("/kaggle/tmp/upstream")
LAB_DIR = Path("/kaggle/tmp/lab")
ARTIFACTS = Path("/kaggle/working/artifacts")
INPUT_ROOT = Path("/kaggle/input")


def run(command: list[str]) -> None:
    """Run a command and stop the notebook if it fails."""
    logger.info("Running: %s", " ".join(command))
    subprocess.run(command, check=True)


def resolve_input(*relative_paths: str) -> Path:
    """Return the first mounted input matching one of the relative paths in either mount layout."""
    for relative in relative_paths:
        for pattern in (relative, f"*/*/{relative}"):
            hits = sorted(INPUT_ROOT.glob(pattern))
            if hits:
                return hits[0]
    # Fall back to a recursive search for the last path component; slow, but only used when the layout is unexpected.
    hits = sorted(INPUT_ROOT.rglob(Path(relative_paths[0]).name))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"None of {relative_paths} is mounted under {INPUT_ROOT}.")


def display_path(path: Path) -> str:
    """Show a mounted path relative to the input root without the account segment of the datasets layout."""
    parts = Path(path).parts
    if parts[:len(INPUT_ROOT.parts)] != INPUT_ROOT.parts:
        return str(path)
    rest = list(parts[len(INPUT_ROOT.parts):])
    if len(rest) > 2 and rest[0] in ("datasets", "notebooks", "models", "competitions"):
        del rest[1]
    return "/".join(rest)


def mounted_inputs() -> list[str]:
    """List the mounted input roots in both layouts without account names."""
    found = [path for path in INPUT_ROOT.glob("*") if path.is_dir() and path.name not in ("datasets", "notebooks", "models", "competitions")]
    found.extend(path for path in INPUT_ROOT.glob("*/*/*") if path.is_dir())
    return sorted(display_path(path) for path in found)


if importlib.util.find_spec("mamba_ssm") is None:
    raise RuntimeError("The selective-scan package did not install; check the wheel URLs above.")
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
if not (UPSTREAM_DIR / ".git").exists():
    run(["git", "clone", "--quiet", UPSTREAM_URL, str(UPSTREAM_DIR)])
run(["git", "-C", str(UPSTREAM_DIR), "checkout", "--quiet", UPSTREAM_COMMIT])
LAB_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS.mkdir(parents=True, exist_ok=True)
logger.info("Mounted inputs: %s", mounted_inputs())
'''

TRAIN_RUN_CELL = '''\
import shlex

JOB_ARGUMENTS = __JOB_ARGUMENTS__

content_dir = resolve_input("lab-subset/data512/content", "lab-subset/*/content", "lab-subset/content")
style_dir = resolve_input("lab-subset/data512/style", "lab-subset/*/style", "lab-subset/style")
vgg_path = resolve_input("lab-weights/vgg_normalised.pth")
logger.info("Content images: %d in %s.", len(list(content_dir.glob("*.jpg"))), display_path(content_dir))
logger.info("Style images: %d in %s.", len(list(style_dir.glob("*.jpg"))), display_path(style_dir))
command = [
    sys.executable, str(LAB_DIR / "train_job.py"),
    "--upstream", str(UPSTREAM_DIR),
    "--vgg", str(vgg_path),
    "--content-dir", str(content_dir),
    "--style-dir", str(style_dir),
    "--output-dir", str(ARTIFACTS),
    "--batch-size", "8",
    "--num-workers", "3",
    "--scan-backend", "cuda",
    "--auto-resume",
    *JOB_ARGUMENTS,
]
logger.info("Launching: %s", " ".join(display_path(Path(part)) if part.startswith("/kaggle/input/") else shlex.quote(part) for part in command))
completed = subprocess.run(command, check=False)
if completed.returncode != 0:
    raise RuntimeError(f"The training job exited with code {completed.returncode}.")
'''

EVAL_RUN_CELL = '''\
import shlex

import torch

TRAIN_SLUG = "__TRAIN_SLUG__"


def newest_checkpoint() -> Path:
    """Return the mounted model_only.pt of the training kernel, preferring the largest global step."""
    patterns = (f"{TRAIN_SLUG}*/artifacts/checkpoints/model_only.pt", f"*/*/{TRAIN_SLUG}*/artifacts/checkpoints/model_only.pt",
                "*/artifacts/checkpoints/model_only.pt", "*/*/*/artifacts/checkpoints/model_only.pt")
    hits: list[Path] = []
    for pattern in patterns:
        hits.extend(sorted(INPUT_ROOT.glob(pattern)))
        if hits:
            break
    if not hits:
        hits = sorted(path for path in INPUT_ROOT.rglob("model_only.pt") if "artifacts" in path.parts)
    if not hits:
        raise FileNotFoundError("No model_only.pt is mounted under the inputs.")
    if len(hits) == 1:
        return hits[0]

    def global_step(path: Path) -> int:
        return int(torch.load(path, map_location="cpu", weights_only=False).get("global_step", -1))

    return max(hits, key=global_step)


checkpoint_path = newest_checkpoint()
content_dir = resolve_input("coco-2017-dataset/coco2017/val2017", "*/coco2017/val2017")
style_dir = resolve_input("wikiart")
vgg_path = resolve_input("lab-weights/vgg_normalised.pth")
art_inception_path = resolve_input("lab-weights/art_inception.pth")
logger.info("Checkpoint %s, content %s, style %s.", display_path(checkpoint_path), display_path(content_dir), display_path(style_dir))
command = [
    sys.executable, str(LAB_DIR / "eval_job.py"),
    "--upstream", str(UPSTREAM_DIR),
    "--vgg", str(vgg_path),
    "--checkpoint", str(checkpoint_path),
    "--output-dir", str(ARTIFACTS),
    "--eval-list", str(LAB_DIR / "eval_list.json"),
    "--content-dir", str(content_dir),
    "--style-dir", str(style_dir),
    "--resolutions", "512,256",
    "--art-inception", str(art_inception_path),
    "--max-seconds", "2400",
    "--reserve-seconds", "150",
    "--scan-backend", "cuda",
]
logger.info("Launching: %s", " ".join(display_path(Path(part)) if part.startswith("/kaggle/input/") else shlex.quote(part) for part in command))
completed = subprocess.run(command, check=False)
if completed.returncode != 0:
    raise RuntimeError(f"The evaluation job exited with code {completed.returncode}.")
'''

TRAIN_SUMMARY_CELL = '''\
import json

summary = json.load(open(ARTIFACTS / "summary.json"))
keys = ("steps_done", "stop_reason", "train_seconds", "seconds_per_step", "peak_memory_gb", "scan_backend", "gpu", "last_losses")
logger.info("Summary: %s", json.dumps({key: summary.get(key) for key in keys}))
logger.info("Artifacts: %s", sorted(str(path.relative_to(ARTIFACTS)) for path in ARTIFACTS.rglob("*") if path.is_file()))
'''

EVAL_SUMMARY_CELL = '''\
import json

summary = json.load(open(ARTIFACTS / "summary.json"))
logger.info("Status %s, checkpoint %s at step %s.", summary.get("status"), summary.get("checkpoint"), summary.get("global_step"))
for tag, stage in summary.get("stages", {}).items():
    logger.info("Stage %s: %s", tag, json.dumps({key: stage.get(key) for key in ("n", "partial", "stylize_seconds", "metrics")}))
logger.info("Artifacts (without stylised images): %s",
            sorted(str(path.relative_to(ARTIFACTS)) for path in ARTIFACTS.rglob("*") if path.is_file() and "stylized" not in path.parts))
'''


def title_for(slug: str) -> str:
    """Turn ``lab-otter-01`` into ``Lab Otter 01``."""
    return " ".join(part.capitalize() for part in slug.split("-"))


def cell(kind: str, source: str, index: int) -> dict:
    """Build one nbformat cell."""
    lines = source.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1][:-1]
    item = {"cell_type": kind, "id": f"cell{index:02d}", "metadata": {}, "source": lines}
    if kind == "code":
        item.update({"execution_count": None, "outputs": []})
    return item


def writefile_cell(target: str, text: str, index: int) -> dict:
    """Build a ``%%writefile`` cell that recreates ``text`` at ``target`` on the notebook machine."""
    return cell("code", f"%%writefile {target}\n{text}", index)


def eval_list_text() -> str:
    """Return the evaluation list with only the fields the job needs, described in English."""
    source = json.load(open(ROOT / "ext_a" / "eval_list.json"))
    listing = {
        "version": "2026-09-27 v2: 20 content x 40 style = 800 pairs per resolution",
        "content": {"source": "MS-COCO val2017, the first 20 files in ascending file-name order",
                    "root": "coco2017/val2017", "files": source["content"]["files"]},
        "style": {"source": "WikiArt, 40 files chosen by a deterministic hash order with at most two per genre",
                  "root": "wikiart", "files": source["style"]["files"]},
        "preprocessing": "Content and style are resized on the short side to the resolution and centre-cropped.",
    }
    return json.dumps(listing, indent=1) + "\n"


def build_notebook(job: dict) -> dict:
    """Assemble the notebook of one job."""
    modules = TRAIN_MODULES if job["kind"] == "train" else EVAL_MODULES
    setup = SETUP_CELL.replace("__UPSTREAM_URL__", UPSTREAM_URL).replace("__UPSTREAM_COMMIT__", UPSTREAM_COMMIT)
    cells = [cell("markdown", TRAIN_INTRO if job["kind"] == "train" else EVAL_INTRO, 0),
             cell("code", INSTALL_CELL, 1), cell("code", setup, 2)]
    for name in modules:
        cells.append(writefile_cell(f"/kaggle/tmp/lab/{name}", (LAB / name).read_text(encoding="utf-8"), len(cells)))
    if job["kind"] == "train":
        arguments = json.dumps(job["args"])
        cells.append(cell("code", TRAIN_RUN_CELL.replace("__JOB_ARGUMENTS__", arguments), len(cells)))
        cells.append(cell("code", TRAIN_SUMMARY_CELL, len(cells)))
    else:
        cells.append(writefile_cell("/kaggle/tmp/lab/eval_list.json", eval_list_text(), len(cells)))
        cells.append(cell("code", EVAL_RUN_CELL.replace("__TRAIN_SLUG__", job["train_slug"]), len(cells)))
        cells.append(cell("code", EVAL_SUMMARY_CELL, len(cells)))
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_metadata(job: dict) -> dict:
    """Assemble kernel-metadata.json of one job."""
    if job["kind"] == "train":
        datasets = [f"{ACCOUNT}/lab-weights", f"{ACCOUNT}/lab-subset"]
        kernels: list[str] = []
    else:
        datasets = [f"{ACCOUNT}/lab-weights", "awsaf49/coco-2017-dataset", "steubk/wikiart"]
        kernels = [f"{ACCOUNT}/{job['train_slug']}"]
    return {
        "id": f"{ACCOUNT}/{job['slug']}",
        "title": title_for(job["slug"]),
        "code_file": "main.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": datasets,
        "competition_sources": [],
        "kernel_sources": kernels,
        "model_sources": [],
    }


def plan_entry(job: dict) -> dict:
    """Assemble the scheduler entry of one job."""
    entry = {"id": job["slug"], "kernelDir": f"train/kernels/{job['slug']}", "owner": "B", "needH": job["need_h"],
             "timeoutSec": job["timeout_sec"], "deps": job["deps"], "priority": job["priority"],
             "resume": job["kind"] == "train", "note": job["note"]}
    if job["kind"] == "eval":
        entry["fetchSkip"] = ["stylized/**"]
    return entry


def check_directory(directory: Path) -> list[str]:
    """Scan every file of a kernel directory; return the problems found."""
    problems = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), 1):
            hit = FORBIDDEN.search(line)
            if hit:
                problems.append(f"{path}:{number}: forbidden {hit.group(0)!r}")
            if re.search(r"[^\x00-\x7f]", line):
                problems.append(f"{path}:{number}: non-ASCII text")
        if path.suffix == ".ipynb":
            notebook = json.loads(text)
            for item in notebook["cells"]:
                if item["cell_type"] != "code":
                    continue
                source = "".join(item["source"])
                if source.startswith("%%writefile"):
                    body = source.split("\n", 1)[1]
                    target = source.split("\n", 1)[0].split()[-1]
                    if not target.endswith(".py"):
                        json.loads(body)
                        continue
                else:
                    body = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("%", "!")))
                with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
                    handle.write(body)
                try:
                    py_compile.compile(handle.name, doraise=True)
                except py_compile.PyCompileError as error:
                    problems.append(f"{path}: cell {item['id']} does not compile: {error.msg}")
                finally:
                    Path(handle.name).unlink()
    return problems


def main(argv: list[str]) -> int:
    """Generate the requested kernels (all when no slug is given)."""
    wanted = set(argv) or {job["slug"] for job in JOBS}
    problems: list[str] = []
    index_rows = ["| Slug | Kind | Purpose | needH | timeoutSec | deps | registered |", "| --- | --- | --- | --- | --- | --- | --- |"]
    entries = []
    for job in JOBS:
        if job["slug"] not in wanted:
            continue
        directory = KERNELS / job["slug"]
        directory.mkdir(parents=True, exist_ok=True)
        if job.get("frozen") and (directory / "main.ipynb").is_file():
            # The scheduler already pushed this notebook; keep the file exactly as it ran so that the repository
            # records what executed (later edits of the embedded modules must not rewrite it).
            print(f"{directory}: frozen, kept as pushed")
        else:
            (directory / "main.ipynb").write_text(json.dumps(build_notebook(job), indent=1) + "\n", encoding="utf-8")
            (directory / "kernel-metadata.json").write_text(json.dumps(build_metadata(job), indent=1) + "\n", encoding="utf-8")
        problems.extend(check_directory(directory))
        registered = job.get("register", True)
        index_rows.append(f"| {job['slug']} | {job['kind']} | {job['note']} | {job['need_h']} | {job['timeout_sec']} | "
                          f"{', '.join(job['deps']) or '-'} | {'yes' if registered else 'no (optional)'} |")
        if registered:
            entries.append(plan_entry(job))
        print(f"{directory}: {(directory / 'main.ipynb').stat().st_size} bytes notebook")
    (KERNELS / "LAB_INDEX.md").write_text(
        "# Notebook kernels of the lab package\n\nGenerated by `train/mklab.py`; the purpose column is the `note` field of the "
        "scheduler entry and never appears in the slug or the notebook.\n\n" + "\n".join(index_rows) + "\n", encoding="utf-8")
    (LAB / "plan_entries.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
