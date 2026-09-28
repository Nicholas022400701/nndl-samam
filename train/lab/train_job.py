"""Short training job for the arbitrary style-transfer model on a fixed image subset.

The job subclasses the upstream Lightning module without editing the upstream
repository, trains for a fixed number of optimisation steps or seconds, and
writes everything under one artifacts directory:

* ``checkpoints/last.ckpt`` (overwritten periodically), ``checkpoints/step_XXXXXX.ckpt``
  milestones and ``checkpoints/model_only.pt`` (weights plus hyper-parameters);
* ``losses.json`` with one row per step (content, style and identity terms,
  output pixel standard deviation, identity switch state);
* ``previews/step_XXXXXX.jpg`` for five fixed content/style pairs;
* ``summary.json`` with the configuration, throughput and stop reason.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("train_job")
UPSTREAM_COMMIT = "b0911ac655c208e8bcedff8d5a5c4e335c0f6577"
LOSS_COLUMNS = ["step", "loss_content", "loss_style", "id_loss1", "id_loss2", "out_std", "identity_on"]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", required=True, help="Path of the upstream repository checkout.")
    parser.add_argument("--vgg", required=True, help="VGG weights used by the perceptual losses (name or path).")
    parser.add_argument("--content-dir", required=True, help="Directory with the content training images.")
    parser.add_argument("--style-dir", required=True, help="Directory with the style training images.")
    parser.add_argument("--output-dir", required=True, help="Artifacts directory.")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--milestone-every", type=int, default=2000)
    parser.add_argument("--preview-every", type=int, default=1000)
    parser.add_argument("--max-seconds", type=float, default=8 * 3600, help="Stop training after this wall time.")
    parser.add_argument("--resume-from", default=None, help="Lightning checkpoint to resume from (optimizer and step included).")
    parser.add_argument("--auto-resume", action="store_true", help="Resume from the newest mounted checkpoints/last.ckpt if any.")
    parser.add_argument("--previous-losses", default=None, help="losses.json of the previous segment to prepend when resuming.")
    parser.add_argument("--init-weights", default=None, help="Checkpoint whose model weights initialise the network (fresh optimizer).")
    parser.add_argument("--variant", default="base", choices=["base", "raster", "noloe", "plainin"])
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--identity", type=int, default=1, help="1 keeps the identity terms, 0 removes them.")
    parser.add_argument("--identity-off-step", type=int, default=0,
                        help="When positive, the identity terms are active only while global_step is below this value.")
    parser.add_argument("--style-weight", type=float, default=7.0)
    parser.add_argument("--content-weight", type=float, default=7.0)
    parser.add_argument("--lambda1", type=float, default=70.0)
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--d-state", type=int, default=16)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--no-grad-checkpoint", action="store_true", help="Disable activation checkpointing in the scan blocks.")
    parser.add_argument("--scan-backend", default="cuda", choices=["cuda", "torch"],
                        help="cuda uses the prebuilt CUDA scan kernel, torch the pure PyTorch scan.")
    parser.add_argument("--allow-torch-fallback", action="store_true",
                        help="Continue with the pure PyTorch scan when the CUDA kernel is unavailable.")
    parser.add_argument("--tiny", action="store_true", help="Use a very small model for CPU smoke tests.")
    return parser.parse_args(argv)


def configure_logging() -> None:
    """Log to stdout with a level prefix."""
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout, force=True)


def find_resume_checkpoint(root: str = "/kaggle/input"):
    """Return the mounted checkpoints/last.ckpt with the largest global step, if any."""
    import torch

    from lab import ssm_ops

    root_path = Path(root)
    hits = set()
    for depth in range(1, 7):
        hits.update(root_path.glob("/".join(["*"] * depth + ["checkpoints", "last.ckpt"])))
    best, best_step = None, -1
    for path in sorted(hits):
        try:
            step = torch.load(path, map_location="cpu", weights_only=False).get("global_step", 0)
        except Exception as error:
            logger.warning("Cannot read %s: %r", ssm_ops.display_path(path), error)
            continue
        logger.info("Resume candidate %s at step %d.", ssm_ops.display_path(path), step)
        if step > best_step:
            best, best_step = path, step
    return best


def strip_loss_weights(state_dict: dict) -> dict:
    """Drop the frozen loss network from a Lightning state dict."""
    return {key: value for key, value in state_dict.items() if not key.startswith("loss_func.")}


def main(argv: Optional[list[str]] = None) -> int:
    """Run the training job and return a process exit code."""
    configure_logging()
    args = parse_args(argv)
    started = time.time()
    sys.path.insert(0, args.upstream)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    import torch
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from torchvision.utils import save_image

    from lab import ssm_ops, variants
    from TRAIN.lightning_module.lightningmodel import LightningModel
    from TRAIN.lightning_module.dataset import EndlessDataset, files_in, style_transforms, load

    vgg_path = ssm_ops.find_input(args.vgg)
    if vgg_path is None:
        logger.error("VGG weights %s not found.", args.vgg)
        return 2
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    preview_dir = output_dir / "previews"
    for directory in (checkpoint_dir, preview_dir):
        directory.mkdir(parents=True, exist_ok=True)

    pl.seed_everything(args.seed, workers=True)
    torch.backends.cudnn.benchmark = True
    scan_info: dict = {}
    use_cuda_scan = False
    if args.scan_backend == "cuda":
        use_cuda_scan, scan_info = ssm_ops.install_cuda_scan()
        logger.info("CUDA scan kernel: %s %s", use_cuda_scan, scan_info)
        if not use_cuda_scan and not args.allow_torch_fallback:
            logger.error("The CUDA scan kernel is unavailable and the fallback is not allowed; stopping early.")
            return 3
    ssm_ops.install(checkpoint=not args.no_grad_checkpoint)
    ssm_ops.set_cuda_scan(use_cuda_scan)
    variants.apply_before_build(args.variant)

    class ShortTrainingModule(LightningModel):
        """Upstream Lightning module with switchable identity terms and per-step logging."""

        def __init__(self, identity: int = 1, identity_off_step: int = 0, variant: str = "base", **kwargs) -> None:
            super().__init__(**kwargs)
            self.save_hyperparameters()
            self.identity = identity
            self.identity_off_step = identity_off_step
            ssm_ops.bind_scan(self.model)
            self.replaced_modules = variants.apply_after_build(variant, self.model)
            self.history: list[list] = []

        def shared_step(self, batch, step):
            content, style = batch["content"], batch["style"]
            stylized = self.model(content, style)
            identity_on = bool(self.identity) and (self.identity_off_step <= 0 or self.global_step < self.identity_off_step)
            if identity_on:
                content_identity, style_identity = self.model(content, content), self.model(style, style)
            else:
                content_identity, style_identity = None, None
            terms = ssm_ops.loss_terms(self.loss_func, stylized, content, style, content_identity, style_identity)
            content_loss = self.content_weight * terms[0]
            style_loss = self.style_weight * terms[1]
            identity_loss1 = self.lambda1 * terms[2]
            identity_loss2 = self.lambda2 * terms[3]
            loss = content_loss + style_loss + identity_loss1 + identity_loss2
            # The per-sample pixel standard deviation of the output is close to zero for a constant image.
            output_std = stylized.detach().flatten(1).std(1).mean().item()
            self.history.append([
                self.global_step, round(content_loss.item(), 5), round(style_loss.item(), 5),
                round(identity_loss1.item(), 5), round(identity_loss2.item(), 5), round(output_std, 6), int(identity_on),
            ])
            self.log_dict({"loss_content": content_loss, "loss_style": style_loss, "id_loss1": identity_loss1,
                           "id_loss2": identity_loss2, "loss": loss}, prog_bar=True)
            return loss

    model_kwargs = dict(
        nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=args.embed_dim, patch_size=args.patch_size, representation_dim=64,
        d_state=args.d_state, expand=2.0, compress_ratio=8, squeeze_factor=8, mamba_from_trion=0,
        style_weight=args.style_weight, content_weight=args.content_weight, lambda1=args.lambda1, lambda2=args.lambda2,
        lr=args.lr, identity=args.identity, identity_off_step=args.identity_off_step, variant=args.variant,
    )
    if args.tiny:
        model_kwargs.update(embed_dim=32, representation_dim=16, d_state=4)
    import LOSS.losses as loss_module

    loss_module.vgg_ckp = str(vgg_path)
    model = ShortTrainingModule(**model_kwargs)
    if args.init_weights:
        init_path = ssm_ops.find_input(args.init_weights)
        if init_path is None:
            logger.error("Initial weights %s not found.", args.init_weights)
            return 2
        checkpoint = torch.load(init_path, map_location="cpu", weights_only=False)
        weights = {key[6:]: value for key, value in checkpoint["state_dict"].items() if key.startswith("model.")}
        model.model.load_state_dict(weights, strict=True)
        logger.info("Initialised %d tensors from %s (global step %s).", len(weights), ssm_ops.display_path(init_path),
                    checkpoint.get("global_step"))
        del checkpoint, weights

    train_transform = transforms.Compose([transforms.Resize((512, 512)), transforms.RandomCrop(args.crop), transforms.ToTensor()])
    content_files, style_files = files_in(args.content_dir), files_in(args.style_dir)
    dataset = EndlessDataset(content_files, style_files, content_transform=train_transform, style_transform=train_transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=args.num_workers > 0)
    test_content = files_in(str(Path(args.upstream) / "TRAIN" / "test_images" / "content"))
    test_style = files_in(str(Path(args.upstream) / "TRAIN" / "test_images" / "style"))
    preview_pairs = [(test_content[i % len(test_content)], test_style[i % len(test_style)]) for i in range(5)]
    content_transform = transforms.Compose([transforms.Resize(512), transforms.CenterCrop(args.crop), transforms.ToTensor()])
    style_transform = style_transforms(args.crop)

    def save_preview(tag: str) -> None:
        """Stylise the fixed preview pairs and save a content/style/output grid."""
        model.eval()
        rows = []
        with torch.no_grad():
            for content_file, style_file in preview_pairs:
                content = content_transform(load(content_file)).unsqueeze(0).to(model.device)
                style = style_transform(load(style_file)).unsqueeze(0).to(model.device)
                output = model.model(content, style).clamp(0, 1)
                rows.append(torch.cat([content, style, output], 0))
        save_image(torch.cat(rows, 0).cpu(), str(preview_dir / f"{tag}.jpg"), nrow=3, padding=2)
        model.train()

    previous_rows: list = []
    resume_path = args.resume_from
    if args.auto_resume and not resume_path:
        found = find_resume_checkpoint()
        if found is not None:
            resume_path = str(found)
            if not args.previous_losses:
                candidate = found.parent.parent / "losses.json"
                args.previous_losses = str(candidate) if candidate.is_file() else None
            logger.info("Resuming from %s with previous losses %s.", ssm_ops.display_path(resume_path),
                        ssm_ops.display_path(args.previous_losses or ""))
        else:
            logger.info("No mounted checkpoint found; starting from scratch.")
    if args.previous_losses and Path(args.previous_losses).is_file():
        previous_rows = json.load(open(args.previous_losses))["rows"]
        logger.info("Loaded %d previous loss rows.", len(previous_rows))
    if resume_path:
        resume_step = torch.load(resume_path, map_location="cpu", weights_only=False).get("global_step", 0)
        pl.seed_everything(args.seed + resume_step, workers=True)
        logger.info("Resuming at step %d with data seed %d.", resume_step, args.seed + resume_step)

    class PeriodicCallback(pl.Callback):
        """Checkpoints, previews, loss dumps and the wall-time stop."""

        def __init__(self) -> None:
            self.started = time.time()
            self.stop_reason: Optional[str] = None

        def save(self, trainer, name: str) -> None:
            target = checkpoint_dir / name
            trainer.save_checkpoint(str(target) + ".tmp")
            Path(str(target) + ".tmp").replace(target)

        def flush(self) -> None:
            with open(output_dir / "losses.json", "w") as handle:
                json.dump({"columns": LOSS_COLUMNS, "rows": previous_rows + model.history}, handle)

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx) -> None:
            step = trainer.global_step
            if step % 100 == 0:
                self.flush()
                logger.info("step %d elapsed %.0fs losses %s", step, time.time() - self.started, json.dumps(model.history[-1][1:]))
            if step % args.preview_every == 0:
                save_preview(f"step_{step:06d}")
            if step % args.milestone_every == 0:
                self.save(trainer, f"step_{step:06d}.ckpt")
            if step % args.checkpoint_every == 0:
                self.save(trainer, "last.ckpt")
            if time.time() - started > args.max_seconds:
                self.stop_reason = "max_seconds"
                trainer.should_stop = True

    callback = PeriodicCallback()
    trainer = pl.Trainer(accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1, max_epochs=-1,
                         max_steps=args.iterations, logger=False, enable_checkpointing=False, callbacks=[callback],
                         enable_progress_bar=False, log_every_n_steps=100, num_sanity_val_steps=0)
    parameter_count = sum(p.numel() for p in model.model.parameters())
    logger.info("Parameters %.3fM, replaced modules %d, images %dx%d, setup %.0fs.", parameter_count / 1e6,
                model.replaced_modules, len(content_files), len(style_files), time.time() - started)
    train_started = time.time()
    trainer.fit(model, train_dataloaders=loader, ckpt_path=resume_path)
    train_seconds = time.time() - train_started
    if torch.cuda.is_available():
        # Lightning moves the model back to the CPU after fit; the previews below need the GPU.
        model.cuda()
    steps_done = trainer.global_step
    callback.save(trainer, "last.ckpt")
    callback.flush()
    save_preview(f"step_{steps_done:06d}")
    torch.save({"state_dict": strip_loss_weights(model.state_dict()), "hyper_parameters": dict(model.hparams),
                "global_step": steps_done}, checkpoint_dir / "model_only.pt")
    first_step = previous_rows[-1][0] + 1 if previous_rows else 0
    summary = {
        "config": ssm_ops.sanitize_config(vars(args)),
        "model": model_kwargs,
        "parameters_m": round(parameter_count / 1e6, 3),
        "upstream_commit": UPSTREAM_COMMIT,
        "scan_backend": "cuda" if use_cuda_scan else "torch",
        "scan_install": scan_info,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "steps_done": steps_done,
        "stop_reason": callback.stop_reason or ("max_steps" if steps_done >= args.iterations else "unknown"),
        "train_seconds": round(train_seconds, 1),
        "seconds_per_step": round(train_seconds / max(1, steps_done - first_step), 3),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None,
        "last_losses": model.history[-1] if model.history else None,
        "n_content": len(content_files),
        "n_style": len(style_files),
        "total_seconds": round(time.time() - started, 1),
    }
    with open(output_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=1)
    logger.info("Done: %s", json.dumps({key: summary[key] for key in (
        "steps_done", "stop_reason", "train_seconds", "seconds_per_step", "peak_memory_gb", "last_losses")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
