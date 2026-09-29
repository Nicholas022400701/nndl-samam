"""Single-image style transfer on the CPU with an official checkpoint — the smallest live-demo command.

  python app/lab/infer_cpu.py --checkpoint /path/to/SaMam_patchsize_x8.ckpt --content c.jpg --style s.jpg --out out.jpg
                              [--upstream /path/to/SaMam] [--size 512] [--threads 0] [--triptych out_triptych.jpg]

The upstream checkout is pinned to the commit in ``environment.REPOSITORIES`` (cloned into ``tmp/SaMam`` next to the
repository when ``--upstream`` is not given). The checkpoint is the authors' release file (or the copy in the group's
Kaggle dataset). Runs the pure-torch selective scan, so it needs only ``torch``, ``einops`` and ``Pillow``; no GPU.
Content and style are resized on the shorter side and centre-cropped to ``--size`` x ``--size``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab.environment import REPOSITORIES  # noqa: E402
from lab.style_models import SamamModel  # noqa: E402


def load_square(path: Path, size: int) -> torch.Tensor:
    """Shorter side to ``size`` then centre crop; (1, 3, size, size) float tensor in [0, 1]."""
    image = Image.open(path).convert("RGB")
    width, height = image.size
    scale = size / min(width, height)
    image = image.resize((max(size, round(width * scale)), max(size, round(height * scale))), Image.LANCZOS)
    left, top = (image.width - size) // 2, (image.height - size) // 2
    image = image.crop((left, top, left + size, top + size))
    return torch.from_numpy(__import__("numpy").asarray(image, dtype="float32") / 255.0).permute(2, 0, 1)[None]


def to_image(tensor: torch.Tensor) -> Image.Image:
    array = (tensor[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    return Image.fromarray(array)


def ensure_upstream(path: Path | None) -> Path:
    """Use the given checkout or clone the pinned commit into tmp/SaMam."""
    url, commit = REPOSITORIES["SaMam"]
    target = path or ROOT / "tmp" / "SaMam"
    if not (target / "MODEL" / "SaMam_model.py").exists():
        print(f"cloning {url} @ {commit[:7]} into {target}", file=sys.stderr)
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", url, str(target)], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "-q", commit], check=True)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--content", required=True, type=Path)
    parser.add_argument("--style", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--upstream", type=Path, default=None)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    parser.add_argument("--triptych", type=Path, default=None, help="also write content | style | output side by side")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    upstream = ensure_upstream(args.upstream)
    started = time.time()
    model = SamamModel(upstream, str(args.checkpoint), torch.device("cpu"), use_cuda_scan=False)
    build_seconds = time.time() - started
    content, style = load_square(args.content, args.size), load_square(args.style, args.size)
    started = time.time()
    model.set_style(style)
    style_seconds = time.time() - started
    started = time.time()
    output = model.stylize(content)
    stylize_seconds = time.time() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    to_image(output).save(args.out, quality=95)
    if args.triptych:
        strip = Image.new("RGB", (args.size * 3 + 16, args.size), (12, 12, 12))
        for index, tensor in enumerate((content, style, output)):
            strip.paste(to_image(tensor), (index * (args.size + 8), 0))
        strip.save(args.triptych, quality=92)
    report = {"out": str(args.out), "size": args.size, "threads": torch.get_num_threads(), "torch": torch.__version__,
              "upstream": str(upstream), "checkpoint": args.checkpoint.name, "load_report": model.load_report,
              "parameters": model.parameter_count(), "patch_size": model.patch_size, "cuda_scan": model.use_cuda_scan,
              "seconds": {"build": round(build_seconds, 2), "set_style": round(style_seconds, 2), "stylize": round(stylize_seconds, 2)}}
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
