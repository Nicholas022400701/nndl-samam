"""Assemble the Kaggle notebooks of the application track from the modules in ``app/lab``.

Every notebook is self-contained: it installs the small dependencies, writes the shared modules into a
``lab`` package with ``%%writefile`` cells and calls one job. Run ``python app/build_notebook.py <slug>``
from the repository root; the script writes ``app/kernels/<slug>/main.ipynb`` and ``kernel-metadata.json``
and refuses to write anything that matches the forbidden-token list.
"""
from __future__ import annotations

import json
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "app" / "lab"
SHARED = ROOT / "train" / "lab"
ACCOUNT = "peightrilzer"
FORBIDDEN = re.compile(r"nicholas|022400701|区梓灏|ou\s?zihao|nicholasu|bnbu|\buic\b|hkbu|beijing normal|oppenheimersith|xschool"
                       r"|\bst-(r[1-3]|assets|baselines|orch|subset)", re.IGNORECASE)
PIP = "%pip install -q lpips thop einops"
KERNELS = {
    "lab-tern-01": {
        "title": "Lab Tern 01",
        "datasets": ["lab-weights", "lab-refnets", "lab-subset", "lennelenne/davis2017"],
        "modules": ["environment", "style_models", "optical_flow", "metrics_suite", "inception_artfid", "video_job"],
        "job": "video_job",
        "intro": (
            "This notebook measures how stable three arbitrary style transfer networks are on video. Five short "
            "sequences are stylised frame by frame with a state-space model, an adaptive-instance-normalisation "
            "baseline and a transformer baseline, each also with a pixel-level recursive blend along the optical flow, "
            "and the state-space model additionally with a feature-level blend in front of its decoder. For every stream "
            "the notebook reports the flow-warping error, VGG content and style distances, LPIPS, the patch "
            "self-similarity distance and per-frame latency, and at set level the FID and ArtFID against a fixed "
            "reference set of style images. Stylised frames are kept as PNG files under `frames/`; the summary and a "
            "few JPEG previews are written to `artifacts/`."
        ),
    },
    "lab-tern-03": {
        "title": "Lab Tern 03",
        "datasets": ["lab-weights", "lab-refnets", "lab-subset", "lennelenne/davis2017"],
        "modules": ["environment", "style_models", "optical_flow", "metrics_suite", "inception_artfid", "video_job"],
        "job": "video_job",
        "intro": (
            "This notebook measures how stable three arbitrary style transfer networks are on video. Five short "
            "sequences are stylised frame by frame with a state-space model, an adaptive-instance-normalisation "
            "baseline and a transformer baseline, each also with a pixel-level recursive blend along the optical flow, "
            "and the state-space model additionally with a feature-level blend in front of its decoder. For every stream "
            "the notebook reports the flow-warping error, VGG content and style distances, LPIPS, the patch "
            "self-similarity distance and per-frame latency, and at set level the FID and ArtFID against a fixed "
            "reference set of style images. Stylised frames are kept as PNG files under `frames/`; the summary and a "
            "few JPEG previews are written to `artifacts/`."
        ),
    },
    "lab-lynx-01": {
        "title": "Lab Lynx 01",
        "datasets": ["lab-weights", "lab-refnets"],
        "modules": ["environment", "style_models", "speed_job"],
        "job": "speed_job",
        "intro": (
            "This notebook measures the size and the cost of the state-space style transfer network for both released "
            "patch sizes and, for reference, of two baselines in the same session. It reports the exact parameter "
            "count, the multiply-accumulate count of a 512 x 512 content and style pair under the upstream profiling "
            "protocol, a second count from the torch flop counter, the median latency at several resolutions and the "
            "peak GPU memory, and stores the published figures next to the measured ones. Everything is written to "
            "`artifacts/summary.json`."
        ),
    },
    "lab-tern-02": {
        "title": "Lab Tern 02",
        "datasets": ["lab-weights", "lab-ckpt-a", "lab-subset"],
        "modules": ["environment", "style_models", "metrics_suite", "demo_job"],
        "job": "demo_job",
        "intro": (
            "This notebook is a visual demonstration of the state-space style transfer network. It stylises a handful "
            "of content and style pairs at three resolutions with the released weights and with two short training "
            "checkpoints, arranges the results in comparison grids, and records the per-image latency and the "
            "checkpoint provenance in `artifacts/summary.json`."
        ),
    },
    "lab-lynx-02": {
        "title": "Lab Lynx 02",
        "datasets": ["lab-weights"],
        "modules": ["environment", "checkpoint_job"],
        "job": "checkpoint_job",
        "gpu": False,
        "pip": None,
        "intro": (
            "This notebook reads the training metadata stored in the two released checkpoints of the state-space style "
            "transfer network on the CPU: the Lightning version, epoch and step counters, the loop progress counters, "
            "the optimizer and scheduler state, the saved hyper-parameters and the size of the state dict. It also "
            "records, with file and line numbers, the training defaults of the pinned upstream code and places the "
            "saved hyper-parameters next to them. No tensor contents are stored; everything goes to "
            "`artifacts/summary.json`."
        ),
    },
}
CPU_CHECK = """import os

import torch

print("torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| CPUs:", os.cpu_count())
"""
GPU_CHECK = """import os
import subprocess

import torch

assert torch.cuda.is_available(), "this notebook needs a GPU session"
assert torch.cuda.device_count() > 0, "torch.cuda.device_count() is zero"
probe = torch.zeros(1, device="cuda")
print("GPU:", torch.cuda.get_device_name(0), "| devices:", torch.cuda.device_count(),
      "| torch:", torch.__version__, "| CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip())
"""
MODULE_NOTES = {
    "environment": "Runtime helpers: dependency installation, pinned upstream checkouts, weight discovery and logging.",
    "style_models": "Inference wrappers with a common interface for the three networks.",
    "optical_flow": "Optical flow, backward warping, occlusion masks and the warping error.",
    "metrics_suite": "Shared image quality metrics (VGG distances, LPIPS, CFSD, FID and ArtFID).",
    "inception_artfid": "The Inception network used by the ArtFID metric.",
    "video_job": "The video job itself.",
    "speed_job": "The measurement job itself.",
    "demo_job": "The demonstration job itself.",
    "checkpoint_job": "The checkpoint metadata job itself.",
}


def cell(kind: str, source: str) -> dict:
    """Return one notebook cell with a stable identifier."""
    entry = {"cell_type": kind, "id": uuid.uuid5(uuid.NAMESPACE_URL, source[:200] + kind).hex[:8], "metadata": {},
             "source": source}
    if kind == "code":
        entry.update({"execution_count": None, "outputs": []})
    return entry


def module_source(name: str) -> str:
    """Read a module from the application directory or the shared metrics directory."""
    for directory in (LAB, SHARED):
        path = directory / f"{name}.py"
        if path.exists():
            return path.read_text()
    raise FileNotFoundError(name)


def build(slug: str) -> Path:
    """Write the notebook and its metadata; raise if a forbidden token appears anywhere."""
    spec = KERNELS[slug]
    gpu = spec.get("gpu", True)
    pip = spec.get("pip", PIP)
    cells = [cell("markdown", spec["intro"]), cell("code", GPU_CHECK if gpu else CPU_CHECK)]
    if pip:
        cells.append(cell("code", pip))
    cells += [cell("code", "from pathlib import Path\n\nPath(\"lab\").mkdir(exist_ok=True)\n"),
              cell("code", "%%writefile lab/__init__.py\n\"\"\"Shared modules of this notebook.\"\"\"\n")]
    for name in spec["modules"]:
        cells.append(cell("markdown", MODULE_NOTES[name]))
        cells.append(cell("code", f"%%writefile lab/{name}.py\n" + module_source(name)))
    cells.append(cell("markdown", "Run the job. Progress is logged with `[LEVEL] message` lines and the results are "
                                  "written to `artifacts/summary.json`."))
    cells.append(cell("code", f"from lab import {spec['job']}\n\nsummary = {spec['job']}.main()\n"))
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                             "language_info": {"name": "python", "version": "3.11"}},
                "nbformat": 4, "nbformat_minor": 5}
    metadata = {"id": f"{ACCOUNT}/{slug}", "title": spec["title"], "code_file": "main.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
                "enable_internet": True}
    if gpu:
        metadata["machine_shape"] = "NvidiaTeslaT4"
    metadata.update({"dataset_sources": [d if "/" in d else f"{ACCOUNT}/{d}" for d in spec["datasets"]],
                     "competition_sources": [], "kernel_sources": [], "model_sources": []})
    notebook_text = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
    metadata_text = json.dumps(metadata, indent=1) + "\n"
    for label, text in (("notebook", notebook_text), ("metadata", metadata_text)):
        hit = FORBIDDEN.search(text.replace(ACCOUNT, "") if label == "metadata" else text)
        if hit:
            raise ValueError(f"forbidden token {hit.group(0)!r} in {label} of {slug}")
    target = ROOT / "app" / "kernels" / slug
    target.mkdir(parents=True, exist_ok=True)
    (target / "main.ipynb").write_text(notebook_text)
    (target / "kernel-metadata.json").write_text(metadata_text)
    return target


if __name__ == "__main__":
    for requested in sys.argv[1:] or list(KERNELS):
        print(build(requested))
