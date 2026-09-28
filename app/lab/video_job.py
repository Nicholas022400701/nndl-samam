"""Temporal consistency of arbitrary style transfer on video sequences.

Five DAVIS 2017 sequences (thirty frames each, short side 480 pixels) are stylised frame by frame with
three networks: the state-space model, the adaptive-instance-normalisation baseline and the transformer
baseline. Every network is also run with a pixel-level recursive blend, and the state-space model in
addition with a feature-level recursive blend applied to the token map in front of its decoder:

  blend: O~_t = O_t + alpha * M_t * (W_t(O~_{t-1}) - O_t)
  feat:  r~_t = r_t + alpha * M_t^(1/p) * (W_t^(1/p)(r~_{t-1}) - r_t) and O_t = decoder(r~_t)

where W_t warps with the RAFT backward flow, M_t is the occlusion mask, p is the patch size and
alpha = 0.5. Per stream the job reports the warping error, the VGG content and style distances of the
training objective, LPIPS against the content frame, the patch self-similarity distance (CFSD) on a
subset of frames and the per-frame latency. At set level it reports the FID of all stylised frames
against a fixed reference set of style images plus ArtFID = (1 + LPIPS) * (1 + FID). Frames are written
as PNG files under the working directory; the artifacts directory holds the JSON summary and a few JPEG
previews.
"""
from __future__ import annotations

import logging
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from lab import environment as env
from lab import optical_flow as flow
from lab.metrics_suite import (ArtInceptionFeatures, LpipsDistance, PatchSimilarityDistance, VggFeatures,
                               frechet_distance, normalise, style_terms)
from lab.style_models import build_model

log = logging.getLogger("video_job")
STREAM_ORDER = ["samam", "samam+feat", "samam+blend", "adain", "adain+blend", "stytr2", "stytr2+blend"]
PAIR_KEYS = ["content_upstream", "content_relu4_1", "content_relu5_1", "style_upstream", "style_relu1_4",
             "lpips_alex", "cfsd"]


@dataclass
class VideoConfig:
    """All knobs of the job; the defaults reproduce the reported run."""

    sequences: tuple[str, ...] = ("blackswan", "camel", "cows", "dog", "kite-surf")
    frames_per_sequence: int = 30
    short_side: int = 480
    style_count: int = 3
    style_resolution: int = 512
    seed: int = 2026
    alpha: float = 0.5
    methods: tuple[str, ...] = ("samam", "adain", "stytr2")
    cfsd_stride: int = 5
    cfsd_crop: int = 480
    reference_count: int = 1000
    raft_iterations: int = 12
    stylize_budget_seconds: float = 2100.0
    set_level_deadline_seconds: float = 2900.0
    frame_root: str = str(env.WORKING_DIR / "frames")


def load_frame(path: Path, short_side: int) -> torch.Tensor:
    """Resize a frame so that its height equals the short side and its width is a multiple of eight."""
    image = Image.open(path).convert("RGB")
    width, height = image.size
    new_width = max(8, int(round(width * short_side / height / 8)) * 8)
    return TF.to_tensor(TF.resize(image, [short_side, new_width], antialias=True)).unsqueeze(0)


def load_style(path: Path, resolution: int) -> torch.Tensor:
    """Resize the short side and centre-crop a style image to a square."""
    image = Image.open(path).convert("RGB")
    return TF.to_tensor(TF.center_crop(TF.resize(image, resolution, antialias=True), resolution)).unsqueeze(0)


def to_pil(x: torch.Tensor) -> Image.Image:
    """Convert a (1, 3, H, W) tensor in [0, 1] to an eight-bit image."""
    array = (x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    return Image.fromarray(array)


def save_png(x: torch.Tensor, path: Path) -> None:
    """Write a frame losslessly with a fast compression level."""
    path.parent.mkdir(parents=True, exist_ok=True)
    to_pil(x).save(path, compress_level=1)


def tile(images: list[torch.Tensor], labels: list[str], columns: int = 4, tile_width: int = 320) -> Image.Image:
    """Arrange labelled thumbnails on a grid."""
    thumbs = []
    for image in images:
        pil = to_pil(image)
        height = int(round(pil.height * tile_width / pil.width))
        thumbs.append(pil.resize((tile_width, height), Image.LANCZOS))
    label_height = 18
    tile_height = max(t.height for t in thumbs) + label_height
    rows = (len(thumbs) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_width, rows * tile_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (thumb, label) in enumerate(zip(thumbs, labels)):
        x, y = (index % columns) * tile_width, (index // columns) * tile_height
        canvas.paste(thumb, (x, y + label_height))
        draw.text((x + 4, y + 2), label, fill="black")
    return canvas


def nan_mean(values: list[float]) -> float:
    """Mean of the finite values; NaN for an empty list."""
    finite = [v for v in values if v == v]
    return statistics.fmean(finite) if finite else float("nan")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def center_crop(x: torch.Tensor, size: int) -> torch.Tensor:
    """Crop the central square of a (1, 3, H, W) tensor."""
    height, width = x.shape[-2:]
    size = min(size, height, width)
    top, left = (height - size) // 2, (width - size) // 2
    return x[..., top:top + size, left:left + size]


def choose_styles(style_dir: Path, config: VideoConfig) -> tuple[list[Path], list[Path]]:
    """Pick the style images used for stylisation and a disjoint reference set for the FID."""
    files = sorted(style_dir.glob("*.jpg")) + sorted(style_dir.glob("*.png"))
    generator = random.Random(config.seed)
    chosen = generator.sample(files, config.style_count)
    remaining = [f for f in files if f not in set(chosen)]
    reference = generator.sample(remaining, min(config.reference_count, len(remaining)))
    return chosen, reference


class FrameScorer:
    """Per-frame quality metrics with the style features cached across frames."""

    def __init__(self, vgg_path: str, device: torch.device, with_cfsd: bool = True) -> None:
        self.vgg = VggFeatures(vgg_path).to(device)
        self.lpips = LpipsDistance(str(device))
        self.cfsd: Optional[PatchSimilarityDistance] = None
        self.cfsd_error = ""
        if with_cfsd:
            try:
                self.cfsd = PatchSimilarityDistance(str(device))
            except Exception as error:  # noqa: BLE001 - the metric is optional, the job must go on.
                self.cfsd_error = str(error)[-200:]
                log.warning("CFSD unavailable: %s", self.cfsd_error)
        self.style_features: list[torch.Tensor] = []

    @torch.no_grad()
    def set_style(self, style: torch.Tensor) -> None:
        self.style_features = self.vgg(style)

    @torch.no_grad()
    def content_features(self, frame: torch.Tensor) -> list[torch.Tensor]:
        return self.vgg(frame)

    @torch.no_grad()
    def score(self, output: torch.Tensor, frame: torch.Tensor, content_features: list[torch.Tensor],
              with_cfsd: bool, crop: int) -> dict:
        """The same quantities as ``metrics_suite.vgg_metrics`` plus LPIPS and, optionally, CFSD."""
        output_features = self.vgg(output)
        content_relu4_1 = F.mse_loss(normalise(output_features[3]), normalise(content_features[3])).item()
        content_relu5_1 = F.mse_loss(normalise(output_features[4]), normalise(content_features[4])).item()
        terms = style_terms(output_features, self.style_features)
        row = {"content_upstream": content_relu4_1 + content_relu5_1, "content_relu4_1": content_relu4_1,
               "content_relu5_1": content_relu5_1, "style_upstream": sum(terms), "style_relu1_4": sum(terms[:4]),
               "lpips_alex": self.lpips(output, frame)}
        if with_cfsd and self.cfsd is not None:
            try:
                row["cfsd"] = self.cfsd(center_crop(output, crop), center_crop(frame, crop))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.cfsd = None
                self.cfsd_error = "disabled after an out-of-memory error"
                log.warning("CFSD %s", self.cfsd_error)
        return row


def sequence_flows(raft, frames: list[torch.Tensor], iterations: int) -> tuple[list, list, list[float], list[float]]:
    """Backward flows, occlusion masks, input warping errors and mask ratios for consecutive frame pairs."""
    backward: list = [None]
    masks: list = [None]
    errors: list[float] = []
    ratios: list[float] = []
    for t in range(1, len(frames)):
        forward_flow = flow.estimate_flow(raft, frames[t - 1], frames[t], iterations)
        backward_flow = flow.estimate_flow(raft, frames[t], frames[t - 1], iterations)
        mask = flow.occlusion_mask(forward_flow, backward_flow)
        backward.append(backward_flow)
        masks.append(mask)
        errors.append(flow.warping_error(frames[t], flow.warp(frames[t - 1], backward_flow), mask))
        ratios.append(mask.mean().item())
    return backward, masks, errors, ratios


def run_streams(model, method: str, frames: list[torch.Tensor], backward: list, masks: list, alpha: float,
                timing: dict[str, list[float]], device: torch.device) -> dict[str, list[torch.Tensor]]:
    """Stylise a sequence with one network and return the plain, blended and (state-space) feature streams."""
    streams: dict[str, list[torch.Tensor]] = {method: [], f"{method}+blend": []}
    if method == "samam":
        streams["samam+feat"] = []
    previous_blend = previous_feature = None
    for t, frame in enumerate(frames):
        synchronize(device)
        started = time.perf_counter()
        if method == "samam":
            features, size = model.encode(frame)
            output = model.decode(features, size)
        else:
            output = model.stylize(frame)
        synchronize(device)
        timing[method].append(time.perf_counter() - started)
        streams[method].append(output)
        started = time.perf_counter()
        if t == 0:
            blended = output
        else:
            blended = output + alpha * masks[t] * (flow.warp(previous_blend, backward[t]) - output)
        synchronize(device)
        timing[f"{method}+blend"].append(time.perf_counter() - started)
        streams[f"{method}+blend"].append(blended.clamp(0, 1))
        previous_blend = blended
        if method == "samam":
            started = time.perf_counter()
            if t == 0:
                fused = features
            else:
                factor = model.patch_size
                warped = flow.warp(previous_feature, flow.downscale_flow(backward[t], factor))
                fused = features + alpha * flow.downscale_mask(masks[t], factor) * (warped - features)
            output_feature = model.decode(fused, size)
            synchronize(device)
            timing["samam+feat"].append(time.perf_counter() - started)
            streams["samam+feat"].append(output_feature)
            previous_feature = fused
    return streams


def score_streams(scorer: FrameScorer, streams: dict[str, list[torch.Tensor]], frames: list[torch.Tensor],
                  backward: list, masks: list, config: VideoConfig) -> dict[str, dict]:
    """Warping errors and per-frame quality metrics for every stream of one sequence-style pair."""
    per_stream = {name: {"warping_error_per_frame": [], "rows": []} for name in streams}
    for name, outputs in streams.items():
        for t in range(1, len(frames)):
            warped = flow.warp(outputs[t - 1], backward[t])
            per_stream[name]["warping_error_per_frame"].append(flow.warping_error(outputs[t], warped, masks[t]))
    for t, frame in enumerate(frames):
        content_features = scorer.content_features(frame)
        with_cfsd = t % config.cfsd_stride == 0
        for name, outputs in streams.items():
            per_stream[name]["rows"].append(scorer.score(outputs[t], frame, content_features, with_cfsd, config.cfsd_crop))
    return per_stream


def summarise_run(sequence: str, style: str, name: str, scored: dict) -> dict:
    """Collapse the per-frame numbers of one stream into a run record."""
    rows = scored["rows"]
    record = {"sequence": sequence, "style": style, "stream": name, "method": name.split("+")[0],
              "variant": name.split("+")[1] if "+" in name else "plain", "frames": len(rows),
              "warping_error": nan_mean(scored["warping_error_per_frame"]),
              "warping_error_per_frame": scored["warping_error_per_frame"]}
    for key in PAIR_KEYS:
        values = [row[key] for row in rows if key in row]
        record[key] = nan_mean(values) if values else None
    record["cfsd_frames"] = sum("cfsd" in row for row in rows)
    return record


def aggregate_runs(runs: list[dict]) -> dict[str, dict]:
    """Mean of every metric per stream over all sequence-style pairs."""
    result: dict[str, dict] = {}
    for name in sorted({run["stream"] for run in runs}):
        rows = [run for run in runs if run["stream"] == name]
        entry = {"runs": len(rows), "warping_error": nan_mean([row["warping_error"] for row in rows])}
        for key in PAIR_KEYS:
            values = [row[key] for row in rows if row.get(key) is not None]
            entry[key] = nan_mean(values) if values else None
        result[name] = entry
    return result


def timing_summary(timing: dict[str, list[float]]) -> dict[str, dict]:
    """Median and mean latency in milliseconds per stream."""
    return {name: {"median_ms": 1000 * statistics.median(values) if values else None,
                   "mean_ms": 1000 * statistics.fmean(values) if values else None, "n": len(values)}
            for name, values in timing.items()}


def set_level_scores(extractor: ArtInceptionFeatures, frame_root: Path, reference_features,
                     stream_summary: dict[str, dict]) -> dict[str, dict]:
    """FID of every stream (and of the input frames) against the reference style set, plus ArtFID."""
    result: dict[str, dict] = {}
    for name in ["input"] + STREAM_ORDER:
        files = sorted(str(path) for path in (frame_root / name).glob("**/*.png"))
        if len(files) < 2:
            continue
        started = time.time()
        features = extractor.extract(files)
        fid = frechet_distance(features, reference_features)
        lpips_mean = 0.0 if name == "input" else stream_summary.get(name, {}).get("lpips_alex") or 0.0
        result[name] = {"fid": fid, "art_fid": (1 + lpips_mean) * (1 + fid), "lpips_mean": lpips_mean,
                        "n_frames": len(files), "seconds": round(time.time() - started, 1)}
        log.info("set level %-13s frames %4d FID %8.2f ArtFID %8.2f", name, len(files), fid, result[name]["art_fid"])
    return result


def build_inception(weights_path: str, device: torch.device) -> ArtInceptionFeatures:
    """Load the ArtFID Inception network on the CPU and move it; no ``torch.load`` with a CUDA map location."""
    extractor = ArtInceptionFeatures(weights_path, "cpu")
    extractor.network.to(device)
    extractor.device = str(device)
    return extractor


def main(config: Optional[VideoConfig] = None) -> dict:
    """Run the whole job and return the summary that is also written to ``artifacts/summary.json``."""
    config = config or VideoConfig()
    env.configure_logging()
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env.check_cuda_state(log, "at start")
    env.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    frame_root = Path(config.frame_root)
    summary_path = env.ARTIFACT_DIR / "summary.json"

    mamba = env.install_mamba_kernels()
    repositories = env.clone_repositories(["SaMam", "StyTR-2", "pytorch-AdaIN"])
    weights = env.weight_paths(["samam_x8", "vgg", "adain_decoder", "stytr2_embedding", "stytr2_transformer",
                                "stytr2_decoder", "raft", "art_inception"])
    davis = env.find_directory("**/JPEGImages/480p")
    style_dir = env.find_directory("**/data512/style")
    if davis is None or style_dir is None:
        raise FileNotFoundError("the video frames or the style images are not attached")
    chosen, reference = choose_styles(style_dir, config)
    style_names = [path.stem for path in chosen]
    styles = [load_style(path, config.style_resolution).to(device) for path in chosen]
    log.info("styles %s, %d reference style images, frames from %s", style_names, len(reference), env.short_path(davis))

    models = {name: build_model(name, repositories, weights, device, use_cuda_scan=mamba["ok"]) for name in config.methods}
    raft = flow.build_raft(weights["raft"], device)
    scorer = FrameScorer(weights["vgg"], device)
    extractor = build_inception(weights["art_inception"], device)
    env.check_cuda_state(log, "after loading the models")
    reference_features = extractor.extract([str(path) for path in reference])
    log.info("setup done in %.0f s", time.time() - started)

    summary: dict = {
        "job": "video_temporal_consistency", "environment": env.describe_environment(), "cuda_selective_scan": mamba,
        "upstream_commits": {name: commit for name, (_url, commit) in env.REPOSITORIES.items()},
        "config": asdict(config), "styles": style_names,
        "inputs": {"frames": env.short_path(davis), "styles": [env.short_path(path) for path in chosen],
                   "weights": {key: env.short_path(path) for key, path in weights.items()},
                   "reference_style_count": len(reference)},
        "parameters": {name: model.parameter_count() for name, model in models.items()},
        "samam_load_report": models["samam"].load_report if "samam" in models else None,
        "cfsd_note": scorer.cfsd_error or f"relu3_1 self-similarity KL on the central {config.cfsd_crop} px square of every "
                                          f"{config.cfsd_stride}th frame",
        "timing_note": "plain streams: full per-frame stylisation; +blend and +feat: the extra time of the blend "
                       "(and of the second decoder pass) on top of the plain stream",
        "sequences": {}, "runs": [], "truncated": False,
    }
    timing: dict[str, list[float]] = {name: [] for name in STREAM_ORDER if name.split("+")[0] in config.methods}

    def dump() -> None:
        summary["streams"] = aggregate_runs(summary["runs"])
        summary["timing"] = timing_summary(timing)
        summary["elapsed_seconds"] = round(time.time() - started, 1)
        env.write_json(summary_path, summary)

    preview_dir = env.ARTIFACT_DIR / "previews"
    strip_done = False
    for sequence in config.sequences:
        files = sorted((davis / sequence).glob("*.jpg"))[:config.frames_per_sequence]
        if len(files) < 2:
            log.warning("sequence %s has %d frames; skipped", sequence, len(files))
            continue
        frames = [load_frame(path, config.short_side).to(device) for path in files]
        height, width = frames[0].shape[-2:]
        summary["frame_size"] = [height, width]
        for t, frame in enumerate(frames):
            save_png(frame, frame_root / "input" / sequence / f"{t:05d}.png")
        flow_started = time.time()
        backward, masks, input_errors, ratios = sequence_flows(raft, frames, config.raft_iterations)
        synchronize(device)
        summary["sequences"][sequence] = {"frames": len(frames), "warping_error": nan_mean(input_errors),
                                          "warping_error_per_frame": input_errors, "mask_ratio": statistics.fmean(ratios),
                                          "flow_seconds": round(time.time() - flow_started, 1)}
        log.info("[%s] %d frames %dx%d, flow %.1f s, input warping error %.5f, mask ratio %.3f", sequence, len(frames),
                 height, width, time.time() - flow_started, nan_mean(input_errors), statistics.fmean(ratios))
        for style_index, (style, style_name) in enumerate(zip(styles, style_names)):
            scorer.set_style(style)
            streams: dict[str, list[torch.Tensor]] = {}
            for method in config.methods:
                models[method].set_style(style)
                streams.update(run_streams(models[method], method, frames, backward, masks, config.alpha, timing, device))
            scored = score_streams(scorer, streams, frames, backward, masks, config)
            for name in STREAM_ORDER:
                if name not in streams:
                    continue
                record = summarise_run(sequence, style_name, name, scored[name])
                summary["runs"].append(record)
                for t, output in enumerate(streams[name]):
                    save_png(output, frame_root / name / sequence / style_name / f"{t:05d}.png")
                log.info("  %-12s %-13s warp %.5f content %.3f style %.3f lpips %.3f cfsd %s ms/frame %.1f", style_name, name,
                         record["warping_error"], record["content_upstream"], record["style_upstream"], record["lpips_alex"],
                         f"{record['cfsd']:.4f}" if record.get("cfsd") is not None else "n/a",
                         1000 * statistics.median(timing[name]))
            order = [name for name in STREAM_ORDER if name in streams]
            middle = len(frames) // 2
            if style_index == 0:
                preview = tile([frames[middle]] + [streams[name][middle] for name in order], ["input"] + order)
                preview_dir.mkdir(parents=True, exist_ok=True)
                preview.save(preview_dir / f"compare_{sequence}_{style_name}_f{middle:03d}.jpg", quality=85)
            if not strip_done:
                picks = [t for t in (0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1)]
                rows = ["input"] + order
                images = [frames[t] if row == "input" else streams[row][t] for row in rows for t in picks]
                labels = [f"{row} t={t}" for row in rows for t in picks]
                tile(images, labels, columns=len(picks), tile_width=240).save(
                    preview_dir / f"strip_{sequence}_{style_name}.jpg", quality=85)
                strip_done = True
            del streams, scored
            dump()
            if time.time() - started > config.stylize_budget_seconds:
                summary["truncated"] = True
                log.warning("time budget reached after %s / %s", sequence, style_name)
                break
        del frames, backward, masks
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if summary["truncated"]:
            break

    if time.time() - started < config.set_level_deadline_seconds:
        summary["set_level"] = set_level_scores(extractor, frame_root, reference_features, summary.get("streams", {}))
        summary["set_level_note"] = ("FID: ArtFID Inception-v3 2048-d features of every saved frame of a stream versus the "
                                     f"{len(reference)} reference style images (disjoint from the styles used); "
                                     "ArtFID = (1 + mean LPIPS to the content frame) * (1 + FID)")
    else:
        summary["set_level"] = {}
        summary["set_level_note"] = "skipped: the deadline for the set-level metrics had passed"
    dump()
    log.info("done in %.0f s, truncated=%s", time.time() - started, summary["truncated"])
    return summary
