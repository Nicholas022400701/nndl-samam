"""Generate common/kernels/lab-quartz-01/main.ipynb (FID sample-size study) from the cell sources below.

Usage: python3 common/make_lab_quartz.py [--lab-dir train/lab]
The two metric modules are copied verbatim from the lab package into %%writefile cells.
"""
import argparse
import json
import uuid
from pathlib import Path

CONTENT_FILES = ["000000000139.jpg", "000000000285.jpg", "000000000632.jpg", "000000000724.jpg", "000000000776.jpg",
                 "000000000785.jpg", "000000000802.jpg", "000000000872.jpg", "000000000885.jpg", "000000001000.jpg",
                 "000000001268.jpg", "000000001296.jpg", "000000001353.jpg", "000000001425.jpg", "000000001490.jpg",
                 "000000001503.jpg", "000000001532.jpg", "000000001584.jpg", "000000001761.jpg", "000000001818.jpg"]

MARKDOWN_INTRO = """# Lab Quartz 01

This notebook measures how the Frechet Inception Distance (FID) and its perceptual variant ArtFID = (1 + LPIPS)(1 + FID) depend on sample sizes when they score arbitrary style transfer. A pretrained transfer network stylises a fixed set of twenty photographs with a growing pool of paintings; Inception features are extracted once, and the distances are recomputed on random subsamples, on nested reference sets and on bootstrap replicates. Everything is written to `artifacts/`, with the headline numbers in `artifacts/summary.json` and a readable digest in `artifacts/report.md`.
"""

CELL_SETUP = r'''from __future__ import annotations

import json
import logging
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("quartz")
STARTED_AT = time.time()
STARTED_UTC = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

# Time boxes in seconds since the start of the notebook.
STYLISE_DEADLINE = 3800.0  # No new painting is started in the reference scan after this.
ANALYSIS_DEADLINE = 4700.0  # Optional analyses are skipped after this.
MAX_SCAN_STYLES = 1000  # Upper bound of the nested reference scan.
DISJOINT_POOL = 1000  # Paintings that are never used for stylisation, only as references.

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/kaggle/tmp")
ARTIFACTS = WORK_DIR / "artifacts"
LAB_DIR = TMP_DIR / "lab"
UPSTREAM_DIR = TMP_DIR / "upstream"
UPSTREAM_URL = "https://github.com/Chernobyllight/SaMam"
UPSTREAM_COMMIT = "b0911ac655c208e8bcedff8d5a5c4e335c0f6577"
RESOLUTION = 512
SEED = 0
for directory in (ARTIFACTS, LAB_DIR, TMP_DIR):
    directory.mkdir(parents=True, exist_ok=True)

summary: dict = {"started_at": STARTED_UTC, "resolution": RESOLUTION, "seed": SEED, "notes": []}


def elapsed() -> float:
    """Seconds since the notebook started."""
    return time.time() - STARTED_AT


def short_path(path: Path) -> str:
    """Path relative to the input root with the account segment removed; used for logging only."""
    parts = path.relative_to(INPUT_ROOT).parts if path.is_relative_to(INPUT_ROOT) else path.parts
    if len(parts) >= 2 and parts[0] == "datasets":
        parts = parts[2:]
    return "/".join(parts)


def find_input(name: str, max_depth: int = 6) -> Path:
    """Locate a file or directory by name under the input root without assuming the mount layout."""
    for depth in range(1, max_depth + 1):
        pattern = "/".join(["*"] * (depth - 1) + [name])
        hits = sorted(INPUT_ROOT.glob(pattern))
        if hits:
            logger.info("found %s at %s", name, short_path(hits[0]))
            return hits[0]
    raise FileNotFoundError(f"{name} not found under {INPUT_ROOT}")


def save_summary() -> None:
    """Write the running summary so that partial results survive an interruption."""
    summary["elapsed_seconds"] = round(elapsed(), 1)
    with open(ARTIFACTS / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=1)


logger.info("started %s, torch %s, cuda %s", STARTED_UTC, torch.__version__, torch.cuda.is_available())
'''

CELL_DEPS = r'''abi_flag = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
torch_tag = ".".join(torch.__version__.split("+")[0].split(".")[:2])
python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
causal_wheel = ("https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
                f"causal_conv1d-1.7.0+cu12torch{torch_tag}cxx11abi{abi_flag}-{python_tag}-{python_tag}-linux_x86_64.whl")
mamba_wheel = ("https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/"
               f"mamba_ssm-2.3.2.post1+cu12torch{torch_tag}cxx11abi{abi_flag}-{python_tag}-{python_tag}-linux_x86_64.whl")
%pip install -q lpips scikit-image einops
%pip install -q {causal_wheel} {mamba_wheel}
'''

CELL_IMPORTS = r'''try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn  # noqa: F401
    USE_MAMBA = 1
except Exception as error:  # noqa: BLE001
    logger.warning("mamba-ssm import failed (%s); falling back to the pure torch scan", error)
    USE_MAMBA = 0
if not UPSTREAM_DIR.exists():
    subprocess.run(["git", "clone", "-q", UPSTREAM_URL, str(UPSTREAM_DIR)], check=True)
    subprocess.run(["git", "-C", str(UPSTREAM_DIR), "checkout", "-q", UPSTREAM_COMMIT], check=True)
for extra in (UPSTREAM_DIR, LAB_DIR):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
summary["environment"] = {
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "python": sys.version.split()[0],
    "mamba_scan": bool(USE_MAMBA),
    "upstream_commit": UPSTREAM_COMMIT,
}
logger.info("environment %s", summary["environment"])
'''

CELL_MODEL = r'''import torch.nn.functional as F  # noqa: E402
from torchvision.utils import save_image  # noqa: E402

from metrics_suite import ArtInceptionFeatures, LpipsDistance, evaluate_directory, frechet_distance, load_square  # noqa: E402
from MODEL.SaMam_model import SaMam  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PATCH_SIZE = 8


def build_transfer_model(checkpoint: Path, use_mamba: int) -> torch.nn.Module:
    """Instantiate the transfer network with the released hyper-parameters and load the checkpoint strictly."""
    model = SaMam(nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=256, patch_size=PATCH_SIZE, representation_dim=64,
                  d_state=16, expand=2.0, compress_ratio=8, squeeze_factor=8, mamba_from_trion=use_mamba)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    state = {key[len("model."):]: value for key, value in state.items() if key.startswith("model.")}
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval()


@torch.no_grad()
def stylise(model: torch.nn.Module, content: torch.Tensor, style: torch.Tensor) -> tuple[torch.Tensor, float]:
    """One forward pass on square inputs whose side is a multiple of the patch size; returns the output and seconds."""
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    output = model(content.to(DEVICE), style.to(DEVICE))
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return output.clamp(0, 1), time.perf_counter() - started


def quantise(image: torch.Tensor) -> torch.Tensor:
    """Round to 8 bits exactly like an image saved to PNG and read back, so file and in-memory paths agree."""
    return image.mul(255).add(0.5).clamp(0, 255).floor().div(255)


class FeatureBank:
    """Inception features (ArtFID weights) and LPIPS distances computed in memory on batches."""

    def __init__(self, inception_weights: Path) -> None:
        self.inception = ArtInceptionFeatures(str(inception_weights), DEVICE)
        self.lpips = LpipsDistance(DEVICE)

    @torch.no_grad()
    def features(self, images: torch.Tensor) -> np.ndarray:
        """2048-d features for an (N, 3, R, R) batch in [0, 1]; the same network call as the file-based extractor."""
        return self.inception.network(images.to(DEVICE), return_features=True).double().cpu().numpy()

    @torch.no_grad()
    def lpips_pairs(self, images: torch.Tensor, references: torch.Tensor) -> np.ndarray:
        """LPIPS (AlexNet) between matching rows of two batches, inputs rescaled to [-1, 1]."""
        distances = self.lpips.model(images.to(DEVICE) * 2 - 1, references.to(DEVICE) * 2 - 1)
        return distances.flatten().double().cpu().numpy()


def gaussian_parts(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean, centred rows and covariance trace (unbiased, as numpy.cov) of a feature matrix."""
    mean = features.mean(0)
    centred = features - mean
    trace = centred.pow(2).sum() / (features.shape[0] - 1)
    return mean, centred, trace


def fid_fast(a: torch.Tensor, b: torch.Tensor) -> float:
    """Frechet distance between Gaussian fits, via the nuclear norm of the centred cross product.

    With centred matrices A (n_a x d) and B (n_b x d), the non-zero eigenvalues of S_a S_b are the squared
    singular values of A B^T / sqrt((n_a - 1)(n_b - 1)), so tr((S_a S_b)^(1/2)) is the nuclear norm of that
    n_a x n_b matrix. This is the quantity the reference implementation obtains from a 2048 x 2048 matrix
    square root, computed here without forming the product of the two covariances.
    """
    mean_a, centred_a, trace_a = gaussian_parts(a)
    mean_b, centred_b, trace_b = gaussian_parts(b)
    cross = centred_a @ centred_b.T / math.sqrt((a.shape[0] - 1) * (b.shape[0] - 1))
    gram = cross.T @ cross if cross.shape[0] > cross.shape[1] else cross @ cross.T
    nuclear = torch.linalg.eigvalsh(gram).clamp_min(0).sqrt().sum()
    return float((mean_a - mean_b).pow(2).sum() + trace_a + trace_b - 2 * nuclear)


def art_fid(fid: float, lpips_mean: float) -> float:
    """ArtFID as defined by the evaluation protocol."""
    return (1 + lpips_mean) * (1 + fid)


def to_device(array: np.ndarray) -> torch.Tensor:
    """Feature matrix as a float64 tensor on the compute device."""
    return torch.as_tensor(array, dtype=torch.float64, device=DEVICE)


def percentile_summary(values: list[float]) -> dict:
    """Mean, standard deviation, extremes and a 95 percent percentile interval of a list of numbers."""
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
            "min": float(array.min()), "max": float(array.max()),
            "p2_5": float(np.percentile(array, 2.5)), "p97_5": float(np.percentile(array, 97.5)), "n": int(array.size)}


def subsample_curve(stylised: torch.Tensor, lpips_values: np.ndarray, references: torch.Tensor, sizes: list[int],
                    repeats: int, rng: np.random.RandomState) -> dict:
    """FID and ArtFID over random subsets (without replacement) of the stylised set, references fixed."""
    total = stylised.shape[0]
    curve: dict = {}
    for size in sizes:
        if size > total:
            continue
        count = 1 if size == total else repeats
        fids, arts = [], []
        for _ in range(count):
            index = np.sort(rng.choice(total, size=size, replace=False))
            rows = torch.as_tensor(index, device=stylised.device)
            fid = fid_fast(stylised[rows], references)
            fids.append(fid)
            arts.append(art_fid(fid, float(lpips_values[index].mean())))
        curve[str(size)] = {"fid": percentile_summary(fids), "art_fid": percentile_summary(arts)}
    return curve


def fid_infinity(curve: dict) -> dict:
    """Ordinary least squares of mean FID against 1 / N; the intercept is the infinite-sample extrapolation."""
    sizes = np.array([int(key) for key in curve], dtype=np.float64)
    means = np.array([curve[key]["fid"]["mean"] for key in curve], dtype=np.float64)
    if sizes.size < 3:
        return {"intercept": None, "slope": None, "n_points": int(sizes.size)}
    design = np.stack([np.ones_like(sizes), 1.0 / sizes], axis=1)
    coefficients, *_ = np.linalg.lstsq(design, means, rcond=None)
    residual = float(np.sqrt(np.mean((design @ coefficients - means) ** 2)))
    return {"intercept": float(coefficients[0]), "slope": float(coefficients[1]), "n_points": int(sizes.size),
            "rms_residual": residual}


def bootstrap_fid(stylised: torch.Tensor, lpips_values: np.ndarray, references: torch.Tensor, replicates: int,
                  rng: np.random.RandomState, resample_stylised: bool = True, resample_references: bool = True) -> dict:
    """Percentile bootstrap of FID and ArtFID, resampling either set with replacement."""
    fids, arts = [], []
    for _ in range(replicates):
        rows = rng.randint(0, stylised.shape[0], stylised.shape[0]) if resample_stylised else np.arange(stylised.shape[0])
        cols = rng.randint(0, references.shape[0], references.shape[0]) if resample_references else np.arange(references.shape[0])
        fid = fid_fast(stylised[torch.as_tensor(rows, device=stylised.device)],
                       references[torch.as_tensor(cols, device=references.device)])
        fids.append(fid)
        arts.append(art_fid(fid, float(lpips_values[rows].mean())))
    return {"fid": percentile_summary(fids), "art_fid": percentile_summary(arts)}
'''

CELL_PHASE_A_HEAD = '''CONTENT_FILES = %s
STYLE_FILES = %s
'''

CELL_PHASE_A = r'''checkpoint_path = find_input("SaMam_patchsize_x8.ckpt")
inception_path = find_input("art_inception.pth")
vgg_path = find_input("vgg_normalised.pth")
content_root = find_input("coco2017") / "val2017"
if not content_root.is_dir():
    content_root = find_input("val2017", max_depth=6)
try:
    painting_root = find_input("classes.csv").parent
except FileNotFoundError:
    painting_root = find_input("Impressionism").parent
summary["inputs"] = {"checkpoint": short_path(checkpoint_path), "inception": short_path(inception_path),
                     "vgg": short_path(vgg_path), "content_root": short_path(content_root),
                     "painting_root": short_path(painting_root)}

model = build_transfer_model(checkpoint_path, USE_MAMBA)
bank = FeatureBank(inception_path)
contents = torch.cat([load_square(str(content_root / name), RESOLUTION) for name in CONTENT_FILES]).to(DEVICE)
content_stems = [Path(name).stem for name in CONTENT_FILES]
for _ in range(2):
    stylise(model, contents[:1], contents[:1])  # Warm-up so that the first timed pass is representative.

png_dir = TMP_DIR / "stylised_fixed"
png_dir.mkdir(exist_ok=True)
png_files: list[str] = []
fixed_features, fixed_lpips, forward_seconds = [], [], []
if DEVICE == "cuda":
    torch.cuda.reset_peak_memory_stats()
phase_started = time.time()
for style_index, relative in enumerate(STYLE_FILES):
    style_stem = Path(relative).stem
    style = load_square(str(painting_root / relative), RESOLUTION).to(DEVICE)
    outputs = []
    for content_index in range(contents.shape[0]):
        output, seconds = stylise(model, contents[content_index:content_index + 1], style)
        forward_seconds.append(seconds)
        target = png_dir / f"{content_stems[content_index]}__{style_stem}.png"
        save_image(output.cpu(), str(target))
        png_files.append(str(target))
        outputs.append(output)
    batch = quantise(torch.cat(outputs))
    fixed_features.append(bank.features(batch))
    fixed_lpips.append(bank.lpips_pairs(batch, contents))
    if (style_index + 1) % 10 == 0:
        logger.info("fixed set: %d/%d paintings, %.0f s", style_index + 1, len(STYLE_FILES), time.time() - phase_started)
fixed_features = np.concatenate(fixed_features)
fixed_lpips = np.concatenate(fixed_lpips)
summary["phase_a"] = {
    "n_stylised": int(fixed_features.shape[0]),
    "n_references": len(STYLE_FILES),
    "forward_seconds": {"mean": float(np.mean(forward_seconds)), "median": float(np.median(forward_seconds))},
    "peak_memory_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20) if DEVICE == "cuda" else None,
    "seconds": round(time.time() - phase_started, 1),
}
logger.info("fixed set done: %s", summary["phase_a"])
save_summary()
'''

CELL_PHASE_A_METRICS = r'''# The reference implementation reads images from files one at a time; run it on the same PNGs for parity.
eval_list_path = TMP_DIR / "eval_list.json"
with open(eval_list_path, "w") as handle:
    json.dump({"content": {"files": CONTENT_FILES}, "style": {"files": STYLE_FILES}}, handle)
reference_files = [str(painting_root / relative) for relative in STYLE_FILES]
file_features = bank.inception.extract(png_files, RESOLUTION)
reference_features = bank.inception.extract(reference_files, RESOLUTION)
fid_file = frechet_distance(file_features, reference_features)
fid_memory_scipy = frechet_distance(fixed_features, reference_features)
fid_memory_fast = fid_fast(to_device(fixed_features), to_device(reference_features))
fid_file_fast = fid_fast(to_device(file_features), to_device(reference_features))
parity = {
    "fid_file_scipy": fid_file,
    "fid_memory_scipy": fid_memory_scipy,
    "fid_memory_fast": fid_memory_fast,
    "fid_file_fast": fid_file_fast,
    "feature_abs_diff_max": float(np.abs(file_features - fixed_features).max()),
    "feature_abs_diff_mean": float(np.abs(file_features - fixed_features).mean()),
    "note": "file = PNG round trip and single-image extraction (reference implementation); memory = batched in-memory path; "
            "scipy = matrix square root; fast = nuclear-norm formula.",
}
summary["phase_a"]["parity"] = parity
logger.info("parity %s", parity)
suite = evaluate_directory(str(png_dir), str(content_root), str(painting_root), str(vgg_path), RESOLUTION,
                           list_path=str(eval_list_path), device=DEVICE, art_inception_path=str(inception_path),
                           with_cfsd=False, deadline=time.time() + 420)
summary["phase_a"]["metrics_suite"] = {"n": suite["n"], "partial": suite["partial"], "seconds": suite["seconds"],
                                       "aggregate": {key: value["mean"] for key, value in suite["aggregate"].items()},
                                       "set_level": suite.get("set_level")}
summary["phase_a"]["lpips_mean_memory"] = float(fixed_lpips.mean())
summary["phase_a"]["previous_evaluation_same_pairs"] = {
    "lpips_alex": 0.4695, "fid": 24.11, "art_fid": 36.89, "ssim": 0.580, "content_upstream": 1.156,
    "style_upstream": 1.150, "forward_seconds": 0.133, "note": "Values reported earlier for the same 800 pairs, "
    "same weights and the same metric code on the same GPU model; they should be reproduced here."}
logger.info("metrics suite %s", summary["phase_a"]["metrics_suite"])
save_summary()
'''

CELL_PHASE_A_ANALYSIS = r'''rng = np.random.RandomState(SEED)
fixed_t = to_device(file_features)
reference_t = to_device(reference_features)
subsample_sizes = [50, 100, 200, 300, 400, 600, 800]
curve_a = subsample_curve(fixed_t, fixed_lpips, reference_t, subsample_sizes, repeats=50, rng=rng)
summary["phase_a"]["subsample"] = curve_a
summary["phase_a"]["fid_infinity"] = fid_infinity(curve_a)
summary["phase_a"]["bootstrap"] = {
    "both": bootstrap_fid(fixed_t, fixed_lpips, reference_t, 1000, rng),
    "stylised_only": bootstrap_fid(fixed_t, fixed_lpips, reference_t, 1000, rng, resample_references=False),
    "references_only": bootstrap_fid(fixed_t, fixed_lpips, reference_t, 1000, rng, resample_stylised=False),
}
logger.info("subsample curve %s", {key: round(value["fid"]["mean"], 2) for key, value in curve_a.items()})
logger.info("fid infinity %s", summary["phase_a"]["fid_infinity"])
logger.info("bootstrap %s", {key: value["fid"] for key, value in summary["phase_a"]["bootstrap"].items()})
save_summary()
'''

CELL_PHASE_B = r'''pool_dir = find_input("lab-subset") / "data512" / "style"
pool = sorted(path for path in pool_dir.iterdir() if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
order = np.random.RandomState(SEED).permutation(len(pool))
scan_paths = [pool[index] for index in order[:MAX_SCAN_STYLES]]
disjoint_paths = [pool[index] for index in order[MAX_SCAN_STYLES:MAX_SCAN_STYLES + DISJOINT_POOL]]
summary["inputs"]["painting_pool"] = short_path(pool_dir)
summary["inputs"]["painting_pool_size"] = len(pool)

scan_features, scan_lpips, scan_reference, scan_seconds = [], [], [], []
phase_started = time.time()
for style_index, style_path in enumerate(scan_paths):
    if elapsed() > STYLISE_DEADLINE:
        summary["notes"].append(f"reference scan stopped by the time box after {style_index} paintings")
        break
    style = load_square(str(style_path), RESOLUTION).to(DEVICE)
    scan_reference.append(bank.features(style))
    outputs = []
    for content_index in range(contents.shape[0]):
        output, seconds = stylise(model, contents[content_index:content_index + 1], style)
        scan_seconds.append(seconds)
        outputs.append(output)
    batch = quantise(torch.cat(outputs))
    scan_features.append(bank.features(batch))
    scan_lpips.append(bank.lpips_pairs(batch, contents))
    if (style_index + 1) % 50 == 0:
        logger.info("reference scan: %d paintings, %d images, %.0f s", style_index + 1,
                    20 * (style_index + 1), time.time() - phase_started)
        summary["phase_b_progress"] = {"paintings": style_index + 1, "seconds": round(time.time() - phase_started, 1)}
        save_summary()
if scan_features:
    scan_features = np.concatenate(scan_features)
    scan_lpips = np.concatenate(scan_lpips)
    scan_reference = np.concatenate(scan_reference)
else:
    scan_features, scan_reference = np.zeros((0, 2048)), np.zeros((0, 2048))
    scan_lpips, scan_seconds = np.zeros(0), [float("nan")]
summary["phase_b"] = {
    "paintings": int(scan_reference.shape[0]),
    "n_stylised": int(scan_features.shape[0]),
    "seconds": round(time.time() - phase_started, 1),
    "forward_seconds": {"mean": float(np.mean(scan_seconds)), "median": float(np.median(scan_seconds))},
    "seconds_per_painting": round((time.time() - phase_started) / max(1, scan_reference.shape[0]), 2),
}
logger.info("reference scan done: %s", summary["phase_b"])
features_dir = ARTIFACTS / "features"
features_dir.mkdir(exist_ok=True)
np.save(features_dir / "fixed_stylised.npy", file_features.astype(np.float32))
np.save(features_dir / "fixed_references.npy", reference_features.astype(np.float32))
np.save(features_dir / "scan_stylised.npy", scan_features.astype(np.float32))
np.save(features_dir / "scan_references.npy", scan_reference.astype(np.float32))
np.save(features_dir / "fixed_lpips.npy", fixed_lpips.astype(np.float32))
np.save(features_dir / "scan_lpips.npy", scan_lpips.astype(np.float32))
save_summary()
'''

CELL_PHASE_B_DISJOINT = r'''disjoint_features: Optional[np.ndarray] = None
if elapsed() < ANALYSIS_DEADLINE - 300:
    started = time.time()
    chunks = []
    for start in range(0, len(disjoint_paths), 20):
        batch = torch.cat([load_square(str(path), RESOLUTION) for path in disjoint_paths[start:start + 20]])
        chunks.append(bank.features(batch))
    disjoint_features = np.concatenate(chunks)
    np.save(features_dir / "disjoint_references.npy", disjoint_features.astype(np.float32))
    logger.info("disjoint reference pool: %d paintings in %.0f s", disjoint_features.shape[0], time.time() - started)
else:
    summary["notes"].append("disjoint reference pool skipped by the time box")
'''

CELL_PHASE_B_ANALYSIS = r'''rng = np.random.RandomState(SEED + 1)
scan_t = to_device(scan_features)
scan_ref_t = to_device(scan_reference)
disjoint_t = to_device(disjoint_features) if disjoint_features is not None else None
paintings = int(scan_reference.shape[0])
points = [size for size in (40, 100, 200, 400, 700, 1000) if size <= paintings]
if paintings not in points:
    points.append(paintings)
results_b = []
for n_r in points:
    n_s = 20 * n_r
    stylised = scan_t[:n_s]
    lpips_values = scan_lpips[:n_s]
    references = scan_ref_t[:n_r]
    fid_value = fid_fast(stylised, references)
    replicates = 300 if n_r <= 200 else 100
    entry = {
        "n_references": n_r,
        "n_stylised": n_s,
        "fid": fid_value,
        "lpips_mean": float(lpips_values.mean()),
        "art_fid": art_fid(fid_value, float(lpips_values.mean())),
        "bootstrap_both": bootstrap_fid(stylised, lpips_values, references, replicates, rng),
        "fid_fixed_800_vs_first_references": fid_fast(scan_t[:800], references),
    }
    if disjoint_t is not None:
        entry["fid_fixed_800_vs_disjoint_references"] = fid_fast(scan_t[:800], disjoint_t[:n_r])
        entry["fid_vs_disjoint_pool"] = fid_fast(stylised, disjoint_t)
    sizes = [size for size in (100, 200, 400, 800, 1600, 4000, 8000, 14000, 20000) if size <= n_s]
    if n_s not in sizes:
        sizes.append(n_s)
    entry["subsample"] = subsample_curve(stylised, lpips_values, references, sizes, repeats=20, rng=rng)
    entry["fid_infinity"] = fid_infinity(entry["subsample"])
    results_b.append(entry)
    logger.info("n_r=%d n_s=%d fid=%.3f art_fid=%.3f ci=[%.3f, %.3f] fixed800=%.3f", n_r, n_s, fid_value,
                entry["art_fid"], entry["bootstrap_both"]["fid"]["p2_5"], entry["bootstrap_both"]["fid"]["p97_5"],
                entry["fid_fixed_800_vs_first_references"])
    if elapsed() > ANALYSIS_DEADLINE:
        summary["notes"].append(f"reference scan analysis stopped by the time box after n_r={n_r}")
        break
if paintings >= 40:
    scipy_check = frechet_distance(scan_features[:800], scan_reference[:40])
    summary["phase_b"]["parity_first_40"] = {"fid_scipy": scipy_check, "fid_fast": results_b[0]["fid"]}
summary["phase_b"]["points"] = results_b
summary["phase_b"]["disjoint_pool"] = int(disjoint_features.shape[0]) if disjoint_features is not None else 0
save_summary()
'''

CELL_REPORT = r'''import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["svg.fonttype"] = "none"


def draw_subsample(curve: dict, infinity: dict, title: str, target: Path) -> None:
    """FID against the number of stylised images with the spread over random subsets."""
    sizes = np.array([int(key) for key in curve])
    means = np.array([curve[key]["fid"]["mean"] for key in curve])
    lows = np.array([curve[key]["fid"]["min"] for key in curve])
    highs = np.array([curve[key]["fid"]["max"] for key in curve])
    figure, axis = plt.subplots(figsize=(5.2, 3.6))
    axis.fill_between(sizes, lows, highs, alpha=0.2, label="min-max over subsets")
    axis.plot(sizes, means, marker="o", label="mean FID")
    if infinity.get("intercept") is not None:
        axis.axhline(infinity["intercept"], linestyle="--", color="grey", label=f"1/N extrapolation {infinity['intercept']:.2f}")
    axis.set_xscale("log")
    axis.set_xlabel("stylised images N_s")
    axis.set_ylabel("FID")
    axis.set_title(title)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(target)
    plt.close(figure)


def draw_reference_scan(points: list[dict], target: Path) -> None:
    """FID and ArtFID against the number of reference paintings."""
    n_r = np.array([point["n_references"] for point in points])
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    fid_values = np.array([point["fid"] for point in points])
    low = fid_values - np.array([point["bootstrap_both"]["fid"]["p2_5"] for point in points])
    high = np.array([point["bootstrap_both"]["fid"]["p97_5"] for point in points]) - fid_values
    axes[0].errorbar(n_r, fid_values, yerr=np.vstack([np.clip(low, 0, None), np.clip(high, 0, None)]), marker="o",
                     capsize=3, label="20 x N_r stylised vs the N_r paintings used")
    axes[0].plot(n_r, [point["fid_fixed_800_vs_first_references"] for point in points], marker="s",
                 label="fixed 800 stylised vs first N_r paintings")
    if all("fid_fixed_800_vs_disjoint_references" in point for point in points):
        axes[0].plot(n_r, [point["fid_fixed_800_vs_disjoint_references"] for point in points], marker="^",
                     label="fixed 800 stylised vs N_r unused paintings")
        axes[0].plot(n_r, [point["fid_vs_disjoint_pool"] for point in points], marker="v",
                     label="20 x N_r stylised vs 1000 unused paintings")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("reference paintings N_r")
    axes[0].set_ylabel("FID")
    axes[0].legend(fontsize=7)
    axes[1].plot(n_r, [point["art_fid"] for point in points], marker="o", label="ArtFID")
    extrapolated = [point["fid_infinity"]["intercept"] if point["fid_infinity"].get("intercept") is not None else np.nan
                    for point in points]
    axes[1].plot(n_r, extrapolated, marker="x", linestyle="--", label="FID, 1/N_s extrapolation")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("reference paintings N_r")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(target)
    plt.close(figure)


def draw_bootstrap(bootstrap: dict, target: Path) -> None:
    """Spread of the bootstrap FID replicates at the fixed 800 / 40 protocol."""
    figure, axis = plt.subplots(figsize=(5.2, 3.4))
    labels = {"both": "both sets", "stylised_only": "stylised only", "references_only": "references only"}
    for key, label in labels.items():
        entry = bootstrap[key]["fid"]
        axis.errorbar([entry["mean"]], [label], xerr=[[entry["mean"] - entry["p2_5"]], [entry["p97_5"] - entry["mean"]]],
                      fmt="o", capsize=4)
    axis.set_xlabel("FID, mean and 95 percent bootstrap interval")
    figure.tight_layout()
    figure.savefig(target)
    plt.close(figure)


def write_report(target: Path) -> None:
    """Human-readable digest of the summary."""
    lines = ["# Lab Quartz 01 - sample-size sensitivity of FID and ArtFID", ""]
    phase_a = summary.get("phase_a", {})
    if "metrics_suite" in phase_a:
        set_level = phase_a["metrics_suite"].get("set_level") or {}
        aggregate = phase_a["metrics_suite"].get("aggregate", {})
        lines += ["## Fixed protocol: 20 photographs x 40 paintings = 800 stylised images, 40 references", "",
                  "| quantity | this run | earlier evaluation |", "| --- | --- | --- |"]
        previous = phase_a.get("previous_evaluation_same_pairs", {})
        for key, label in (("lpips_alex", "LPIPS (alex)"), ("ssim", "SSIM"), ("content_upstream", "content loss"),
                           ("style_upstream", "style loss")):
            lines.append(f"| {label} | {aggregate.get(key, float('nan')):.4f} | {previous.get(key, float('nan')):.4f} |")
        lines.append(f"| FID | {set_level.get('fid', float('nan')):.3f} | {previous.get('fid', float('nan')):.3f} |")
        lines.append(f"| ArtFID | {set_level.get('art_fid', float('nan')):.3f} | {previous.get('art_fid', float('nan')):.3f} |")
        lines.append(f"| forward seconds per image | {phase_a['forward_seconds']['mean']:.3f} | {previous.get('forward_seconds', float('nan')):.3f} |")
        lines.append("")
    if "subsample" in phase_a:
        lines += ["### FID against the number of stylised images (references fixed at 40)", "",
                  "| N_s | mean FID | std | min | max | mean ArtFID |", "| --- | --- | --- | --- | --- | --- |"]
        for key, value in phase_a["subsample"].items():
            fid_entry, art_entry = value["fid"], value["art_fid"]
            lines.append(f"| {key} | {fid_entry['mean']:.3f} | {fid_entry['std']:.3f} | {fid_entry['min']:.3f} | "
                         f"{fid_entry['max']:.3f} | {art_entry['mean']:.3f} |")
        infinity = phase_a.get("fid_infinity", {})
        lines += ["", f"1/N extrapolation: intercept {infinity.get('intercept')}, slope {infinity.get('slope')}, "
                  f"rms residual {infinity.get('rms_residual')}", ""]
    if "bootstrap" in phase_a:
        lines += ["### Bootstrap at 800 / 40 (1000 replicates)", "", "| resampled | mean FID | 95 percent interval | mean ArtFID | 95 percent interval |",
                  "| --- | --- | --- | --- | --- |"]
        for key, value in phase_a["bootstrap"].items():
            fid_entry, art_entry = value["fid"], value["art_fid"]
            lines.append(f"| {key} | {fid_entry['mean']:.3f} | [{fid_entry['p2_5']:.3f}, {fid_entry['p97_5']:.3f}] | "
                         f"{art_entry['mean']:.3f} | [{art_entry['p2_5']:.3f}, {art_entry['p97_5']:.3f}] |")
        lines.append("")
    phase_b = summary.get("phase_b", {})
    if phase_b.get("points"):
        lines += [f"## Reference scan: same 20 photographs, nested pool of paintings ({phase_b['paintings']} reached)", "",
                  "| N_r | N_s = 20 N_r | FID | 95 percent bootstrap | ArtFID | LPIPS mean | FID 1/N_s extrapolation | "
                  "fixed 800 vs first N_r | fixed 800 vs N_r unused | 20 N_r vs 1000 unused |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for point in phase_b["points"]:
            interval = point["bootstrap_both"]["fid"]
            lines.append(f"| {point['n_references']} | {point['n_stylised']} | {point['fid']:.3f} | "
                         f"[{interval['p2_5']:.3f}, {interval['p97_5']:.3f}] | {point['art_fid']:.3f} | {point['lpips_mean']:.4f} | "
                         f"{point['fid_infinity'].get('intercept') if point['fid_infinity'].get('intercept') is None else round(point['fid_infinity']['intercept'], 3)} | "
                         f"{point['fid_fixed_800_vs_first_references']:.3f} | "
                         f"{point.get('fid_fixed_800_vs_disjoint_references', float('nan')):.3f} | "
                         f"{point.get('fid_vs_disjoint_pool', float('nan')):.3f} |")
        lines.append("")
    if summary.get("notes"):
        lines += ["## Notes", ""] + [f"- {note}" for note in summary["notes"]] + [""]
    with open(target, "w") as handle:
        handle.write("\n".join(lines))


try:
    if "subsample" in summary.get("phase_a", {}):
        draw_subsample(summary["phase_a"]["subsample"], summary["phase_a"]["fid_infinity"],
                       "800 stylised vs 40 references, subsets", ARTIFACTS / "fig_subsample_fixed.svg")
        draw_bootstrap(summary["phase_a"]["bootstrap"], ARTIFACTS / "fig_bootstrap_fixed.svg")
    if summary.get("phase_b", {}).get("points"):
        draw_reference_scan(summary["phase_b"]["points"], ARTIFACTS / "fig_reference_scan.svg")
        last = summary["phase_b"]["points"][-1]
        draw_subsample(last["subsample"], last["fid_infinity"], f"20 x {last['n_references']} stylised vs {last['n_references']} references, subsets",
                       ARTIFACTS / "fig_subsample_scan.svg")
except Exception as error:  # noqa: BLE001
    summary["notes"].append(f"figure drawing failed: {error}")
    logger.warning("figure drawing failed: %s", error)
write_report(ARTIFACTS / "report.md")
summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save_summary()
logger.info("done in %.0f s; artifacts: %s", elapsed(), sorted(path.name for path in ARTIFACTS.iterdir()))
'''


def cell(kind: str, source: str) -> dict:
    """One notebook cell with a stable id."""
    lines = source.splitlines(keepends=True)
    entry = {"cell_type": kind, "id": uuid.uuid5(uuid.NAMESPACE_URL, source[:200] + str(len(source))).hex[:8],
             "metadata": {}, "source": lines}
    if kind == "code":
        entry.update({"execution_count": None, "outputs": []})
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-dir", default="train/lab", help="Directory holding metrics_suite.py and inception_artfid.py.")
    parser.add_argument("--style-list", default="tmp/evalfiles/common/eval_list.json", help="Evaluation list with the 40 painting paths.")
    parser.add_argument("--out", default="common/kernels/lab-quartz-01/main.ipynb")
    args = parser.parse_args()
    lab = Path(args.lab_dir)
    style_files = json.load(open(args.style_list))["style"]["files"]
    assert len(style_files) == 40 and len(CONTENT_FILES) == 20
    writefile_inception = f"%%writefile /kaggle/tmp/lab/inception_artfid.py\n" + (lab / "inception_artfid.py").read_text()
    writefile_metrics = f"%%writefile /kaggle/tmp/lab/metrics_suite.py\n" + (lab / "metrics_suite.py").read_text()
    head = CELL_PHASE_A_HEAD % (json.dumps(CONTENT_FILES, indent=None), json.dumps(style_files, indent=1))
    cells = [
        cell("markdown", MARKDOWN_INTRO),
        cell("code", CELL_SETUP),
        cell("code", CELL_DEPS),
        cell("code", writefile_inception),
        cell("code", writefile_metrics),
        cell("code", CELL_IMPORTS),
        cell("code", CELL_MODEL),
        cell("code", head + CELL_PHASE_A),
        cell("code", CELL_PHASE_A_METRICS),
        cell("code", CELL_PHASE_A_ANALYSIS),
        cell("code", CELL_PHASE_B),
        cell("code", CELL_PHASE_B_DISJOINT),
        cell("code", CELL_PHASE_B_ANALYSIS),
        cell("code", CELL_REPORT),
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
