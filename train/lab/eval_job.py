"""Evaluate a trained checkpoint on the fixed content/style evaluation list.

The job loads ``model_only.pt`` (or a Lightning ``last.ckpt``), rebuilds the
network with the hyper-parameters stored in the checkpoint, stylises every
content/style pair of the evaluation list at each requested resolution and
scores the results with ``metrics_suite``. Everything is written under one
artifacts directory: ``stylized/r<res>/<content>__<style>.png``,
``metrics_r<res>.json``, ``previews/grid_r<res>.jpg`` and ``summary.json``.
Each resolution is saved as soon as it finishes so a wall-time stop keeps
the completed part.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("eval_job")
MODEL_DEFAULTS = dict(nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=256, patch_size=8, representation_dim=64, d_state=16,
                      expand=2.0, compress_ratio=8, squeeze_factor=8)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", required=True, help="Path of the upstream repository checkout.")
    parser.add_argument("--vgg", required=True, help="VGG weights for the perceptual metrics (name or path).")
    parser.add_argument("--checkpoint", default="model_only.pt", help="Checkpoint file name or path.")
    parser.add_argument("--output-dir", required=True, help="Artifacts directory.")
    parser.add_argument("--eval-list", required=True, help="JSON list of content and style files.")
    parser.add_argument("--content-dir", required=True)
    parser.add_argument("--style-dir", required=True)
    parser.add_argument("--resolutions", default="512,256", help="Comma separated; the first one is finished first.")
    parser.add_argument("--max-styles", type=int, default=0, help="Use only the first N styles (0 = all).")
    parser.add_argument("--art-inception", default=None, help="ArtFID Inception weights (name or path).")
    parser.add_argument("--max-seconds", type=float, default=2700)
    parser.add_argument("--reserve-seconds", type=float, default=150, help="Stop stylising when less time than this is left.")
    parser.add_argument("--grid", type=int, default=6, help="Preview grid size (first N contents x first N styles) at 256.")
    parser.add_argument("--scan-backend", default="cuda", choices=["cuda", "torch"])
    parser.add_argument("--allow-torch-fallback", action="store_true")
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def find_checkpoint(name: str, find_input):
    """Locate the checkpoint by name; fall back to the newest mounted last.ckpt."""
    import torch

    direct = Path(name)
    if direct.is_file():
        return direct
    found = find_input(name)
    if found is not None:
        return found
    hits = sorted(Path("/kaggle/input").rglob("last.ckpt"))
    if len(hits) > 1:
        def global_step(path: Path) -> int:
            try:
                return int(torch.load(path, map_location="cpu", weights_only=False).get("global_step", -1))
            except Exception:
                return -1
        hits.sort(key=global_step)
    return hits[-1] if hits else None


def main(argv: Optional[list[str]] = None) -> int:
    """Run the evaluation job and return a process exit code."""
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout, force=True)
    args = parse_args(argv)
    started = time.time()
    sys.path.insert(0, args.upstream)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import torch
    from torchvision import transforms
    from torchvision.utils import save_image

    from lab import metrics_suite, ssm_ops, variants
    from MODEL.SaMam_model import SaMam
    from TRAIN.lightning_module.dataset import load

    def seconds_left() -> float:
        return args.max_seconds - (time.time() - started)

    output_dir = Path(args.output_dir)
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    summary: dict = {"config": ssm_ops.sanitize_config(vars(args)), "torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "device": device,
                     "stages": {}, "status": "running"}

    def write_summary() -> None:
        summary["elapsed_seconds"] = round(time.time() - started, 1)
        with open(output_dir / "summary.json", "w") as handle:
            json.dump(summary, handle, indent=1)

    write_summary()
    checkpoint_path = find_checkpoint(args.checkpoint, ssm_ops.find_input)
    if checkpoint_path is None:
        logger.error("Checkpoint %s not found under the mounted inputs.", args.checkpoint)
        summary["status"] = "error: checkpoint not found"
        write_summary()
        return 2
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hyper = dict(checkpoint.get("hyper_parameters", {}))
    weights = {key[6:]: value for key, value in checkpoint["state_dict"].items() if key.startswith("model.")}
    summary.update({"checkpoint": ssm_ops.display_path(checkpoint_path), "global_step": checkpoint.get("global_step"),
                    "hyper_parameters": {k: v for k, v in hyper.items() if isinstance(v, (int, float, str, bool))}})
    logger.info("Checkpoint %s at step %s with %d tensors.", ssm_ops.display_path(checkpoint_path),
                checkpoint.get("global_step"), len(weights))

    use_cuda_scan, scan_info = False, {}
    if args.scan_backend == "cuda" and device == "cuda":
        use_cuda_scan, scan_info = ssm_ops.install_cuda_scan()
        logger.info("CUDA scan kernel: %s %s", use_cuda_scan, scan_info)
        if not use_cuda_scan and not args.allow_torch_fallback:
            logger.error("The CUDA scan kernel is unavailable and the fallback is not allowed; stopping early.")
            return 3
    ssm_ops.install(checkpoint=False)
    ssm_ops.set_cuda_scan(use_cuda_scan)
    variant = hyper.get("variant", "base")
    variants.apply_before_build(variant)
    model_kwargs = {key: hyper.get(key, default) for key, default in MODEL_DEFAULTS.items()}
    model_kwargs["mamba_from_trion"] = 0
    network = SaMam(**model_kwargs)
    ssm_ops.bind_scan(network)
    replaced = variants.apply_after_build(variant, network)
    missing, unexpected = network.load_state_dict(weights, strict=False)
    summary.update({"model": model_kwargs, "variant": variant, "replaced_modules": replaced,
                    "missing_keys": list(missing)[:20], "unexpected_keys": list(unexpected)[:20],
                    "parameters_m": round(sum(p.numel() for p in network.parameters()) / 1e6, 3),
                    "scan_backend": "cuda" if use_cuda_scan else "torch", "scan_install": scan_info})
    if missing:
        logger.error("Missing keys in the checkpoint: %s", list(missing)[:5])
        summary["status"] = "error: missing keys"
        write_summary()
        return 2
    network = network.to(device).eval()
    del checkpoint, weights
    write_summary()

    listing = json.load(open(args.eval_list))
    index = metrics_suite.SourceIndex(args.eval_list)
    vgg_path = ssm_ops.find_input(args.vgg)
    art_inception_path = ssm_ops.find_input(args.art_inception) if args.art_inception else None
    summary.update({"vgg": ssm_ops.display_path(vgg_path),
                    "art_inception": ssm_ops.display_path(art_inception_path) if art_inception_path else None})

    def locate(directory: str, relative: str) -> Optional[str]:
        try:
            return index.find(directory, Path(relative).stem)
        except FileNotFoundError:
            return None

    contents = [(Path(f).stem, locate(args.content_dir, f)) for f in listing["content"]["files"]]
    styles = [(Path(f).stem, locate(args.style_dir, f)) for f in listing["style"]["files"][:args.max_styles or None]]
    summary["missing_content"] = [stem for stem, path in contents if not path]
    summary["missing_style"] = [stem for stem, path in styles if not path]
    contents = [pair for pair in contents if pair[1]]
    styles = [pair for pair in styles if pair[1]]
    logger.info("Pairs %d x %d, missing %s %s.", len(contents), len(styles), summary["missing_content"], summary["missing_style"])

    def load_square(path: str, resolution: int) -> torch.Tensor:
        transform = transforms.Compose([transforms.Resize(resolution), transforms.CenterCrop(resolution), transforms.ToTensor()])
        return transform(load(path)).unsqueeze(0)

    for resolution in [int(value) for value in args.resolutions.split(",")]:
        tag = f"r{resolution}"
        stage = {"resolution": resolution, "n_content": len(contents), "n_style": len(styles), "n": 0, "partial": False}
        summary["stages"][tag] = stage
        if seconds_left() < args.reserve_seconds + 60:
            stage["skipped"] = "out of time"
            write_summary()
            continue
        stylized_dir = output_dir / "stylized" / tag
        stylized_dir.mkdir(parents=True, exist_ok=True)
        stage_started = time.time()
        style_cache: dict[str, torch.Tensor] = {}
        grid_rows = []
        try:
            with torch.no_grad():
                for content_index, (content_stem, content_path) in enumerate(contents):
                    content = load_square(content_path, resolution).to(device)
                    for style_index, (style_stem, style_path) in enumerate(styles):
                        if seconds_left() < args.reserve_seconds:
                            stage["partial"] = True
                            break
                        if style_stem not in style_cache:
                            style_cache[style_stem] = load_square(style_path, resolution).to(device)
                        output = network(content, style_cache[style_stem]).clamp(0, 1)
                        save_image(output.cpu(), str(stylized_dir / f"{content_stem}__{style_stem}.png"))
                        stage["n"] += 1
                        if resolution <= 256 and content_index < args.grid and style_index < args.grid:
                            grid_rows.append(torch.cat([content, style_cache[style_stem], output], 0).cpu())
                    if stage["partial"]:
                        break
                    if (content_index + 1) % 5 == 0:
                        logger.info("%s: %d/%d contents, %d pairs, %.0fs elapsed, %.0fs left.", tag, content_index + 1,
                                    len(contents), stage["n"], time.time() - stage_started, seconds_left())
        except Exception as error:
            # One resolution failing must not prevent the other resolutions from being saved.
            stage["error"] = repr(error)[:500]
            summary["status"] = "error"
            logger.error("Stage %s failed: %s", tag, stage["error"])
        stage["stylize_seconds"] = round(time.time() - stage_started, 1)
        stage["seconds_per_pair"] = round(stage["stylize_seconds"] / max(1, stage["n"]), 4)
        stage["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3) if device == "cuda" else None
        if grid_rows:
            save_image(torch.cat(grid_rows, 0), str(preview_dir / f"grid_{tag}.jpg"), nrow=3 * args.grid, padding=2)
        logger.info("Stylised %s: %s", tag, {k: stage[k] for k in ("n", "partial", "stylize_seconds", "seconds_per_pair")})
        write_summary()
        if stage["n"] and vgg_path is not None:
            metrics_started = time.time()
            deadline = time.time() + max(60.0, seconds_left() - 30.0)
            result = metrics_suite.evaluate_directory(
                str(stylized_dir), args.content_dir, args.style_dir, str(vgg_path), resolution, list_path=args.eval_list,
                device=device, art_inception_path=str(art_inception_path) if art_inception_path else None, deadline=deadline)
            with open(output_dir / f"metrics_{tag}.json", "w") as handle:
                json.dump(result, handle, indent=1)
            stage["metrics"] = {"n": result["n"], "partial": result["partial"],
                                "aggregate": {k: round(v["mean"], 5) for k, v in result["aggregate"].items()},
                                "set_level": result.get("set_level"), "seconds": round(time.time() - metrics_started, 1)}
            logger.info("Metrics %s: %s", tag, json.dumps(stage["metrics"]))
            write_summary()
    if summary["status"] == "running":
        summary["status"] = "done"
    write_summary()
    logger.info("Done: %s", json.dumps({tag: {k: stage.get(k) for k in ("n", "partial", "stylize_seconds", "seconds_per_pair")}
                                        for tag, stage in summary["stages"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
