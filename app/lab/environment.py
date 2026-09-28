"""Runtime setup shared by the notebooks: dependencies, pinned upstream checkouts, weight discovery and logging."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

import torch

INPUT_ROOT = Path("/kaggle/input")
TMP_ROOT = Path("/kaggle/tmp")
WORKING_DIR = Path("/kaggle/working")
ARTIFACT_DIR = WORKING_DIR / "artifacts"
REPOSITORIES = {
    "SaMam": ("https://github.com/Chernobyllight/SaMam", "b0911ac655c208e8bcedff8d5a5c4e335c0f6577"),
    "StyTR-2": ("https://github.com/diyiiyiii/StyTR-2", "c11ea32913d16dbf2f9a1f82ac077dbf90f143c6"),
    "pytorch-AdaIN": ("https://github.com/naoto0804/pytorch-AdaIN", "47950d0e6656a95a80a4b105c4c0f58d38ef785c"),
}
WEIGHT_FILES = {
    "samam_x8": "SaMam_patchsize_x8.ckpt",
    "samam_x4": "SaMam_patchsize_x4.ckpt",
    "vgg": "vgg_normalised.pth",
    "art_inception": "art_inception.pth",
    "adain_decoder": "adain_decoder.pth",
    "stytr2_embedding": "stytr2_embedding_iter_160000.pth",
    "stytr2_transformer": "stytr2_transformer_iter_160000.pth",
    "stytr2_decoder": "stytr2_decoder_iter_160000.pth",
    "raft": "raft_large_C_T_SKHT_V2-ff5fadd5.pth",
}
log = logging.getLogger("environment")


def configure_logging() -> None:
    """Use the plain [LEVEL] message format everywhere."""
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)


def run_command(args: list[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    """Run a command and return the completed process without raising."""
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def install_mamba_kernels() -> dict:
    """Install the CUDA selective-scan wheels that match the running torch build; report success."""
    started = time.time()
    abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
    torch_version = ".".join(torch.__version__.split("+")[0].split(".")[:2])
    python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = [
        f"https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
        f"causal_conv1d-1.7.0+cu12torch{torch_version}cxx11abi{abi}-{python_tag}-{python_tag}-linux_x86_64.whl",
        f"https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/"
        f"mamba_ssm-2.3.2.post1+cu12torch{torch_version}cxx11abi{abi}-{python_tag}-{python_tag}-linux_x86_64.whl",
    ]
    install = run_command([sys.executable, "-m", "pip", "install", "-q"] + wheels)
    check = run_command([sys.executable, "-c", "import mamba_ssm; from mamba_ssm.ops.selective_scan_interface import selective_scan_fn; print(mamba_ssm.__version__)"])
    report = {"ok": check.returncode == 0, "version": check.stdout.strip(), "seconds": round(time.time() - started, 1),
              "error": (install.stderr + check.stderr)[-300:] if check.returncode != 0 else ""}
    log.info("CUDA selective scan available: %s (%s, %.0f s)", report["ok"], report["version"], report["seconds"])
    return report


def clone_repositories(names: Iterable[str]) -> dict[str, Path]:
    """Clone the pinned upstream repositories into the temporary directory and return their paths."""
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name in names:
        url, commit = REPOSITORIES[name]
        target = TMP_ROOT / name
        if not target.exists():
            clone = run_command(["git", "clone", "-q", url, str(target)])
            checkout = run_command(["git", "-C", str(target), "checkout", "-q", commit])
            if clone.returncode or checkout.returncode:
                log.error("Clone of %s failed: %s", name, (clone.stderr + checkout.stderr)[-200:])
        paths[name] = target
    return paths


_FILE_INDEX: dict[str, list[Path]] = {}


def file_index() -> dict[str, list[Path]]:
    """Walk the attached inputs once and map every file name to its locations."""
    if not _FILE_INDEX:
        for root, _dirs, files in os.walk(INPUT_ROOT):
            for file_name in files:
                _FILE_INDEX.setdefault(file_name, []).append(Path(root) / file_name)
        for hits in _FILE_INDEX.values():
            hits.sort()
    return _FILE_INDEX


def find_file(name: str, must_exist: bool = True) -> Optional[Path]:
    """Locate a file by name anywhere under the attached inputs."""
    hits = file_index().get(name, [])
    if not hits and must_exist:
        raise FileNotFoundError(f"{name} is not attached under {INPUT_ROOT}")
    return hits[0] if hits else None


def find_directory(pattern: str) -> Optional[Path]:
    """Locate a directory by a glob pattern relative to the attached inputs."""
    hits = sorted(p for p in INPUT_ROOT.glob(pattern) if p.is_dir())
    return hits[0] if hits else None


def weight_paths(keys: Iterable[str]) -> dict[str, str]:
    """Resolve the requested weight files to absolute paths."""
    return {key: str(find_file(WEIGHT_FILES[key])) for key in keys}


def short_path(path: Path | str) -> str:
    """Describe an input path by its mount name and relative file path, without the account segment of the mount."""
    parts = Path(path).resolve().parts
    if str(INPUT_ROOT) in str(path) and len(parts) > 3:
        relative = parts[3:]
        if relative and relative[0] == "datasets" and len(relative) > 2:
            relative = relative[2:]
        return "/".join(relative)
    return Path(path).name


def describe_environment() -> dict:
    """Report the software and hardware the job ran on."""
    cuda = torch.cuda.is_available()
    return {"torch": torch.__version__, "cuda": torch.version.cuda if cuda else None,
            "gpu": torch.cuda.get_device_name(0) if cuda else None, "python": sys.version.split()[0],
            "device_count": torch.cuda.device_count() if cuda else 0,
            "runtime_device_count": torch._C._cuda_getDeviceCount() if cuda else 0,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def check_cuda_state(logger: logging.Logger, moment: str) -> dict:
    """Log the device count as seen by NVML and by the runtime, plus the visibility variable.

    ``torch.load`` with a CUDA map location validates the device index against ``torch.cuda.device_count()``,
    which follows ``CUDA_VISIBLE_DEVICES`` even after the runtime has been initialised.
    """
    state = {"moment": moment, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
             "device_count": torch.cuda.device_count(),
             "runtime_device_count": torch._C._cuda_getDeviceCount() if torch.cuda.is_available() else 0}
    level = logging.WARNING if state["device_count"] != state["runtime_device_count"] else logging.INFO
    logger.log(level, "CUDA state %s: device_count %d, runtime %d, CUDA_VISIBLE_DEVICES=%r", moment,
               state["device_count"], state["runtime_device_count"], state["visible_devices"])
    return state


def json_default(value):
    """Serialise the tensor, array and path values that end up in the summaries."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):  # numpy scalars and arrays
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    """Write a JSON file, creating the parent directory when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=1, default=json_default)
