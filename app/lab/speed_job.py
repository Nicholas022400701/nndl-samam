"""Size and cost of the state-space style transfer network for both released patch sizes.

The protocol follows the upstream ``__main__`` block of the model file: a random 512 x 512 content image
and a random 512 x 512 style image are pushed through the two-input forward, ``thop.profile`` reports the
multiply-accumulate count of the standard layers and the parameter count is the sum over all tensors.
Two caveats are recorded next to every number: ``thop`` counts convolutions, linear layers and
normalisation only, so neither the selective-scan kernel nor the attention products of the transformer
baseline are included; the torch flop counter is reported as a second opinion because it also sees
matrix products, yet it cannot see the fused CUDA scan either. Latency is the median of thirty timed
forward passes after ten warm-up passes with the device synchronised, and peak allocated memory is read
after the timed passes. The published values (77.1 G MACs, 18.50 M parameters, 0.034 s per 512 x 512
image) are stored in the summary for a side-by-side comparison; they were measured on different hardware.
"""
from __future__ import annotations

import logging
import statistics
import time
from typing import Callable

import torch
import torch.nn as nn

from lab import environment as env
from lab.style_models import AdainModel, SamamModel, StytrModel

log = logging.getLogger("speed_job")
PAPER_REFERENCE = {"macs_g_full_512": 77.1, "params_m": 18.50, "seconds_full_512": 0.034,
                   "note": "values reported by the authors for 512 x 512 inputs; the hardware differs from this run"}
RESOLUTIONS = (256, 512, 1024)


class WrapperModule(nn.Module):
    """Expose the networks inside an inference wrapper as sub-modules so that profilers can hook them."""

    def __init__(self, wrapper) -> None:
        super().__init__()
        object.__setattr__(self, "wrapper", wrapper)
        for name, value in vars(wrapper).items():
            if isinstance(value, nn.Module):
                self.add_module(name, value)

    def forward(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        return self.wrapper.forward_full(content, style)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def time_call(function: Callable[[], torch.Tensor], device: torch.device, warmup: int = 10, iterations: int = 30) -> dict:
    """Median latency and peak memory of a callable; an out-of-memory error is recorded, not raised."""
    try:
        for _ in range(warmup):
            function()
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(iterations):
            synchronize(device)
            started = time.perf_counter()
            function()
            synchronize(device)
            samples.append(time.perf_counter() - started)
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None
        return {"median_ms": 1000 * statistics.median(samples), "mean_ms": 1000 * statistics.fmean(samples),
                "min_ms": 1000 * min(samples), "iterations": iterations, "peak_memory_mb": peak}
    except torch.OutOfMemoryError as error:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"error": "out of memory", "detail": str(error)[:120]}


@torch.no_grad()
def count_thop(module: nn.Module, content: torch.Tensor, style: torch.Tensor) -> dict:
    """Multiply-accumulate and parameter counts as reported by thop for the two-input forward."""
    from thop import profile

    macs, params = profile(module, inputs=(content, style), verbose=False)
    return {"macs_g": macs / 1e9, "params_m": params / 1e6}


@torch.no_grad()
def count_torch_flops(module: nn.Module, content: torch.Tensor, style: torch.Tensor) -> dict:
    """Floating point operations seen by the torch flop counter; MACs are half of that."""
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        module(content, style)
    flops = counter.get_total_flops()
    return {"flops_g": flops / 1e9, "macs_g": flops / 2e9}


def parameters_by_module(network: nn.Module) -> dict[str, int]:
    """Parameter count of every direct child of the network."""
    return {name: sum(p.numel() for p in child.parameters()) for name, child in network.named_children()}


def random_pair(resolution: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(0)
    content = torch.rand(1, 3, resolution, resolution, generator=generator).to(device)
    style = torch.rand(1, 3, resolution, resolution, generator=generator).to(device)
    return content, style


def profile_model(name: str, wrapper, device: torch.device, resolutions: tuple[int, ...],
                  count_resolution: int = 512) -> dict:
    """Counts at the count resolution (512 x 512 by default) plus latency at every resolution for one wrapper."""
    module = WrapperModule(wrapper).eval()
    content, style = random_pair(count_resolution, device)
    entry: dict = {"parameters": wrapper.parameter_count(), "parameters_m": wrapper.parameter_count() / 1e6}
    if isinstance(wrapper, SamamModel):
        entry["patch_size"] = wrapper.patch_size
        entry["cuda_selective_scan"] = wrapper.use_cuda_scan
        entry["load_report"] = wrapper.load_report
        entry["parameters_by_module"] = parameters_by_module(wrapper.network)
    try:
        entry["thop_full_512"] = count_thop(module, content, style)
    except Exception as error:  # noqa: BLE001 - a profiler failure must not stop the measurements.
        entry["thop_full_512"] = {"error": str(error)[:200]}
    try:
        entry["flop_counter_full_512"] = count_torch_flops(module, content, style)
    except Exception as error:  # noqa: BLE001
        entry["flop_counter_full_512"] = {"error": str(error)[:200]}
    entry["latency"] = {}
    for resolution in resolutions:
        content, style = random_pair(resolution, device)
        entry["latency"][f"full_{resolution}"] = time_call(lambda: wrapper.forward_full(content, style), device)
        if "error" in entry["latency"][f"full_{resolution}"]:
            log.warning("%s full forward at %d: %s", name, resolution, entry["latency"][f"full_{resolution}"]["error"])
            continue
        wrapper.set_style(style)
        entry["latency"][f"content_only_{resolution}"] = time_call(lambda: wrapper.stylize(content), device)
        full = entry["latency"][f"full_{resolution}"]
        log.info("%-9s %4d px: full %.1f ms, content only %.1f ms, peak %.0f MB", name, resolution, full["median_ms"],
                 entry["latency"][f"content_only_{resolution}"]["median_ms"], full["peak_memory_mb"] or 0)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return entry


def main() -> dict:
    """Run the measurements and write ``artifacts/summary.json``."""
    env.configure_logging()
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env.check_cuda_state(log, "at start")
    env.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mamba = env.install_mamba_kernels()
    repositories = env.clone_repositories(["SaMam", "StyTR-2", "pytorch-AdaIN"])
    weights = env.weight_paths(["samam_x8", "samam_x4", "vgg", "adain_decoder", "stytr2_embedding",
                                "stytr2_transformer", "stytr2_decoder"])
    summary: dict = {"job": "speed_and_size", "environment": env.describe_environment(), "cuda_selective_scan": mamba,
                     "upstream_commits": {name: commit for name, (_url, commit) in env.REPOSITORIES.items()},
                     "protocol": {"counts": "thop.profile(net, (content, style)) with random 512 x 512 inputs, as in the "
                                            "upstream __main__ block; parameters = sum of numel over all tensors",
                                  "latency": "median of 30 timed passes after 10 warm-up passes, device synchronised; "
                                             "content_only re-uses a cached style embedding",
                                  "memory": "torch.cuda.max_memory_allocated after the timed passes, MiB"},
                     "paper_reference": PAPER_REFERENCE, "weights": {key: env.short_path(path) for key, path in weights.items()},
                     "models": {}, "torch_scan": {}}
    summary_path = env.ARTIFACT_DIR / "summary.json"

    for name, key, patch_size in (("samam_x4", "samam_x4", 4), ("samam_x8", "samam_x8", 8)):
        wrapper = SamamModel(repositories["SaMam"], weights[key], device, patch_size=patch_size, use_cuda_scan=mamba["ok"])
        log.info("%s: %.3f M parameters, load report %s", name, wrapper.parameter_count() / 1e6, wrapper.load_report)
        summary["models"][name] = profile_model(name, wrapper, device, RESOLUTIONS)
        torch.cuda.empty_cache()
        env.write_json(summary_path, summary)

    for name, key, patch_size in (("samam_x4", "samam_x4", 4), ("samam_x8", "samam_x8", 8)):
        wrapper = SamamModel(repositories["SaMam"], weights[key], device, patch_size=patch_size, use_cuda_scan=False)
        module = WrapperModule(wrapper).eval()
        content, style = random_pair(512, device)
        entry: dict = {"note": "pure torch selective scan, so the scan's matrix products are visible to the counters"}
        try:
            entry["thop_full_512"] = count_thop(module, content, style)
            entry["flop_counter_full_512"] = count_torch_flops(module, content, style)
            entry["latency_full_512"] = time_call(lambda: wrapper.forward_full(content, style), device, warmup=2, iterations=5)
        except Exception as error:  # noqa: BLE001
            entry["error"] = str(error)[:200]
        summary["torch_scan"][name] = entry
        log.info("%s with the torch scan: %s", name, entry)
        torch.cuda.empty_cache()
        env.write_json(summary_path, summary)

    baselines = {
        "adain": lambda: AdainModel(repositories["pytorch-AdaIN"], weights["vgg"], weights["adain_decoder"], device),
        "stytr2": lambda: StytrModel(repositories["StyTR-2"], weights["stytr2_embedding"], weights["stytr2_transformer"],
                                     weights["stytr2_decoder"], device),
    }
    for name, factory in baselines.items():
        wrapper = factory()
        env.check_cuda_state(log, f"after loading {name}")
        summary["models"][name] = profile_model(name, wrapper, device, (256, 512))
        torch.cuda.empty_cache()
        env.write_json(summary_path, summary)

    summary["comparison"] = {"paper": PAPER_REFERENCE}
    for name in ("samam_x4", "samam_x8"):
        entry = summary["models"][name]
        full = entry.get("latency", {}).get("full_512", {})
        summary["comparison"][name] = {
            "macs_g_full_512": entry.get("thop_full_512", {}).get("macs_g"), "params_m": entry["parameters_m"],
            "params_m_thop": entry.get("thop_full_512", {}).get("params_m"),
            "seconds_full_512": (full.get("median_ms") or 0) / 1000}
    summary["elapsed_seconds"] = round(time.time() - started, 1)
    env.write_json(summary_path, summary)
    for name, row in summary["comparison"].items():
        log.info("%-9s MACs %6.2f G  params %6.2f M  full 512 %.4f s", name, row.get("macs_g_full_512") or float("nan"),
                 row["params_m"], row.get("seconds_full_512") or float("nan"))
    return summary
