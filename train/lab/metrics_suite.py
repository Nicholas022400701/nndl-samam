"""Image quality metrics for a directory of stylised images.

The directory holds files named ``<content_stem>__<style_stem>.png``; the
content and style sources are looked up by stem in their own directories.
Per pair the suite reports perceptual VGG content/style distances (the same
layer split and statistics as the training objective), LPIPS (AlexNet), SSIM
and the patch self-similarity distance (CFSD); at set level it reports FID
between the stylised images and the style images using the ArtFID Inception
features, plus ArtFID = (1 + LPIPS) * (1 + FID).
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("metrics_suite")
PAIR_KEYS = ["content_upstream", "content_relu4_1", "content_relu5_1", "style_upstream", "style_relu1_4",
             "lpips_alex", "ssim", "cfsd"]


def vgg_layers() -> nn.Sequential:
    """Return the normalised VGG-19 trunk in the layout expected by the weights file."""
    return nn.Sequential(
        nn.Conv2d(3, 3, 1), nn.ReflectionPad2d(1), nn.Conv2d(3, 64, 3), nn.ReLU(), nn.ReflectionPad2d(1),
        nn.Conv2d(64, 64, 3), nn.ReLU(), nn.MaxPool2d(2, 2, 0, ceil_mode=True),
        nn.ReflectionPad2d(1), nn.Conv2d(64, 128, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(128, 128, 3), nn.ReLU(),
        nn.MaxPool2d(2, 2, 0, ceil_mode=True),
        nn.ReflectionPad2d(1), nn.Conv2d(128, 256, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(256, 256, 3), nn.ReLU(),
        nn.ReflectionPad2d(1), nn.Conv2d(256, 256, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(256, 256, 3), nn.ReLU(),
        nn.MaxPool2d(2, 2, 0, ceil_mode=True),
        nn.ReflectionPad2d(1), nn.Conv2d(256, 512, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(),
        nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(),
        nn.MaxPool2d(2, 2, 0, ceil_mode=True),
        nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(),
        nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(), nn.ReflectionPad2d(1), nn.Conv2d(512, 512, 3), nn.ReLU(),
    )


def channel_mean_std(features: torch.Tensor, eps: float = 1e-5):
    """Per-channel mean and standard deviation over the spatial axes."""
    batch, channels = features.shape[:2]
    flat = features.view(batch, channels, -1)
    variance = flat.var(dim=2) + eps
    return flat.mean(dim=2).view(batch, channels, 1, 1), variance.sqrt().view(batch, channels, 1, 1)


def normalise(features: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Standardise each channel of a feature map."""
    mean, std = channel_mean_std(features, eps)
    return (features - mean) / std


class VggFeatures(nn.Module):
    """Frozen VGG-19 that returns the relu1_1 to relu5_1 activations."""

    cuts = [(0, 4), (4, 11), (11, 18), (18, 31), (31, 44)]

    def __init__(self, weights_path: str) -> None:
        super().__init__()
        trunk = vgg_layers()
        trunk.load_state_dict(torch.load(weights_path, map_location="cpu"))
        layers = list(trunk.children())[:44]
        self.stages = nn.ModuleList([nn.Sequential(*layers[start:end]) for start, end in self.cuts])
        for parameter in self.parameters():
            parameter.requires_grad = False
        self.eval()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs = []
        for stage in self.stages:
            x = stage(x)
            outputs.append(x)
        return outputs


def style_terms(output_feats: list[torch.Tensor], style_feats: list[torch.Tensor]) -> list[float]:
    """Mean-and-std distance per layer, as in the training style loss."""
    terms = []
    for output_layer, style_layer in zip(output_feats, style_feats):
        output_mean, output_std = channel_mean_std(output_layer)
        style_mean, style_std = channel_mean_std(style_layer)
        terms.append((F.mse_loss(output_mean, style_mean) + F.mse_loss(output_std, style_std)).item())
    return terms


@torch.no_grad()
def vgg_metrics(vgg: VggFeatures, output: torch.Tensor, content: torch.Tensor, style: torch.Tensor) -> dict:
    """Content and style distances for one (1, 3, H, W) triple in [0, 1]."""
    output_feats, content_feats, style_feats = vgg(output), vgg(content), vgg(style)
    content_relu4_1 = F.mse_loss(normalise(output_feats[3]), normalise(content_feats[3])).item()
    content_relu5_1 = F.mse_loss(normalise(output_feats[4]), normalise(content_feats[4])).item()
    terms = style_terms(output_feats, style_feats)
    return {
        "content_upstream": content_relu4_1 + content_relu5_1,
        "content_relu4_1": content_relu4_1,
        "content_relu5_1": content_relu5_1,
        "style_upstream": sum(terms),
        "style_relu1_4": sum(terms[:4]),
        "style_layers": terms,
    }


class LpipsDistance:
    """LPIPS with the AlexNet backbone on inputs rescaled to [-1, 1]."""

    def __init__(self, device: str) -> None:
        import lpips

        self.model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> float:
        return self.model(a * 2 - 1, b * 2 - 1).item()


def ssim_score(a: torch.Tensor, b: torch.Tensor) -> float:
    """Structural similarity on RGB images in [0, 1]."""
    from skimage.metrics import structural_similarity

    x = a[0].permute(1, 2, 0).cpu().numpy()
    y = b[0].permute(1, 2, 0).cpu().numpy()
    return float(structural_similarity(x, y, channel_axis=2, data_range=1.0))


class PatchSimilarityDistance:
    """CFSD: KL divergence between patch self-similarity maps of relu3_1 features."""

    def __init__(self, device: str) -> None:
        from torchvision.models import VGG19_Weights, vgg19

        self.network = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:12].to(device).eval()
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def similarity(self, features: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = features.shape
        flat = features.permute(0, 3, 2, 1).reshape(batch, height * width, channels).div(channels)
        return torch.bmm(flat, flat.transpose(1, 2))

    @torch.no_grad()
    def __call__(self, output: torch.Tensor, content: torch.Tensor) -> float:
        output_feats = self.network((output - self.mean) / self.std)
        content_feats = self.network((content - self.mean) / self.std)
        log_q = F.log_softmax(self.similarity(output_feats), dim=-1).reshape(1, -1)
        p = F.softmax(self.similarity(content_feats), dim=-1).reshape(1, -1)
        return F.kl_div(log_q, p, reduction="batchmean").item()


class ArtInceptionFeatures:
    """2048-d features from the ArtFID Inception-v3 network."""

    def __init__(self, weights_path: str, device: str) -> None:
        import importlib.util

        module_path = Path(__file__).resolve().parent / "inception_artfid.py"
        spec = importlib.util.spec_from_file_location("inception_artfid", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.network = module.Inception3().to(device)
        # Load on the CPU and copy into the network that already lives on `device`. This keeps the loader
        # independent of torch.cuda.device_count(), which a caller may have poisoned (for example by setting
        # CUDA_VISIBLE_DEVICES after CUDA initialisation); the numbers are identical either way.
        self.network.load_state_dict(torch.load(weights_path, map_location="cpu"), strict=False)
        self.network.eval()
        self.device = device

    @torch.no_grad()
    def extract(self, files: list[str], resolution: int = 512):
        from PIL import Image
        from torchvision import transforms

        transform = transforms.Compose([transforms.Resize(resolution), transforms.ToTensor()])
        features = []
        for path in files:
            image = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(self.device)
            features.append(self.network(image, return_features=True).cpu().double())
        return torch.cat(features).numpy()


def frechet_distance(a, b, eps: float = 1e-6) -> float:
    """Frechet distance between two Gaussian fits of feature sets."""
    import numpy as np
    from scipy import linalg

    mean_a, mean_b = a.mean(0), b.mean(0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cov_mean = linalg.sqrtm(cov_a.dot(cov_b))
    cov_mean = cov_mean[0] if isinstance(cov_mean, tuple) else cov_mean
    if not np.isfinite(cov_mean).all():
        offset = np.eye(cov_a.shape[0]) * eps
        cov_mean = linalg.sqrtm((cov_a + offset).dot(cov_b + offset))
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real
    diff = mean_a - mean_b
    return float(diff.dot(diff) + np.trace(cov_a) + np.trace(cov_b) - 2 * np.trace(cov_mean))


def load_square(path: str, resolution: int) -> torch.Tensor:
    """Resize the short side, centre-crop to a square and convert to a (1, 3, R, R) tensor."""
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose([transforms.Resize(resolution), transforms.CenterCrop(resolution), transforms.ToTensor()])
    return transform(Image.open(path).convert("RGB")).unsqueeze(0)


def load_raw(path: str) -> torch.Tensor:
    """Load an image without resizing."""
    from PIL import Image
    from torchvision import transforms

    return transforms.ToTensor()(Image.open(path).convert("RGB")).unsqueeze(0)


class SourceIndex:
    """Map image stems to files, preferring the relative paths of an evaluation list."""

    def __init__(self, list_path: Optional[str] = None) -> None:
        self.relative: dict[str, str] = {}
        if list_path:
            listing = json.load(open(list_path))
            for group in ("content", "style"):
                for relative in listing[group]["files"]:
                    self.relative[Path(relative).stem] = relative

    def find(self, directory: str, stem: str) -> str:
        base = Path(directory)
        if stem in self.relative and (base / self.relative[stem]).exists():
            return str(base / self.relative[stem])
        for pattern in (f"{stem}.*", f"*/{stem}.*", f"**/{stem}.*"):
            hits = sorted(base.glob(pattern))
            if hits:
                return str(hits[0])
        raise FileNotFoundError(f"{stem} not found under {directory}")


def aggregate(rows: list[dict], keys: list[str]) -> dict:
    """Mean, population standard deviation and count per key."""
    result = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            result[key] = {"mean": statistics.fmean(values), "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
                           "n": len(values)}
    return result


def evaluate_directory(output_dir: str, content_dir: str, style_dir: str, vgg_path: str, resolution: int,
                       list_path: Optional[str] = None, device: Optional[str] = None,
                       art_inception_path: Optional[str] = None, with_cfsd: bool = True,
                       deadline: Optional[float] = None) -> dict:
    """Score every ``<content>__<style>`` image in a directory; stop early at the deadline."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()
    index = SourceIndex(list_path)
    vgg = VggFeatures(vgg_path).to(device)
    lpips_distance = LpipsDistance(device)
    cfsd = PatchSimilarityDistance(device) if with_cfsd else None
    files = sorted(list(Path(output_dir).glob("*.png")) + list(Path(output_dir).glob("*.jpg")))
    rows: list[dict] = []
    cache: dict[str, torch.Tensor] = {}
    partial = False
    for path in files:
        if "__" not in path.stem:
            continue
        if deadline is not None and time.time() > deadline:
            partial = True
            break
        content_stem, style_stem = path.stem.split("__")[:2]
        if content_stem not in cache:
            cache[content_stem] = load_square(index.find(content_dir, content_stem), resolution).to(device)
        if style_stem not in cache:
            cache[style_stem] = load_square(index.find(style_dir, style_stem), resolution).to(device)
        output = load_raw(str(path)).to(device)
        content, style = cache[content_stem], cache[style_stem]
        if output.shape[-2:] != content.shape[-2:]:
            output = F.interpolate(output, size=content.shape[-2:], mode="bilinear", align_corners=False)
        row = {"content": content_stem, "style": style_stem, "file": path.name}
        row.update(vgg_metrics(vgg, output, content, style))
        row["lpips_alex"] = lpips_distance(output, content)
        row["ssim"] = ssim_score(output, content)
        if cfsd is not None:
            row["cfsd"] = cfsd(output, content)
        rows.append(row)
    result = {"output_dir": str(output_dir), "resolution": resolution, "n": len(rows), "partial": partial,
              "aggregate": aggregate(rows, PAIR_KEYS), "rows": rows}
    if art_inception_path and rows and not (deadline is not None and time.time() > deadline):
        style_files = [index.find(style_dir, stem) for stem in sorted({row["style"] for row in rows})]
        output_files = [str(Path(output_dir) / row["file"]) for row in rows]
        extractor = ArtInceptionFeatures(art_inception_path, device)
        fid = frechet_distance(extractor.extract(output_files), extractor.extract(style_files))
        lpips_mean = result["aggregate"]["lpips_alex"]["mean"]
        result["set_level"] = {
            "fid": fid,
            "art_fid": (1 + lpips_mean) * (1 + fid),
            "lpips_mean": lpips_mean,
            "n_stylized": len(output_files),
            "n_style": len(style_files),
            "note": "Inception-v3 (ArtFID weights) 2048-d features, Resize(512) + ToTensor, plain FID.",
        }
    result["seconds"] = round(time.time() - started, 1)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--content-dir", required=True)
    parser.add_argument("--style-dir", required=True)
    parser.add_argument("--vgg", required=True)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--list", default=None, help="Evaluation list with relative content/style paths.")
    parser.add_argument("--art-inception", default=None, help="ArtFID Inception weights; enables FID and ArtFID.")
    parser.add_argument("--no-cfsd", action="store_true")
    parser.add_argument("--save", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    result = evaluate_directory(args.output_dir, args.content_dir, args.style_dir, args.vgg, args.resolution,
                                list_path=args.list, art_inception_path=args.art_inception, with_cfsd=not args.no_cfsd)
    target = Path(args.save) if args.save else Path(args.output_dir) / "metrics.json"
    with open(target, "w") as handle:
        json.dump(result, handle, indent=1)
    logger.info("n=%d aggregate=%s set_level=%s", result["n"],
                {key: round(value["mean"], 5) for key, value in result["aggregate"].items()}, result.get("set_level"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
