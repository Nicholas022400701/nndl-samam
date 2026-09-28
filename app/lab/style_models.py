"""Unified inference wrappers for the three arbitrary style transfer networks used in the jobs.

Every wrapper exposes ``set_style(style)`` (the style branch is computed once and cached) and
``stylize(content)``; both take (1, 3, H, W) tensors in [0, 1] and inputs are padded to a multiple of
eight and cropped back. The state-space model additionally exposes ``encode`` / ``decode`` so that the
feature map in front of the decoder can be blended across video frames.
"""
from __future__ import annotations

import collections.abc
import logging
import os
import sys
import types
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger("style_models")
SAMAM_DEFAULTS = dict(nVSSMs=2, nSAVSSMs=2, nSAVSSGs=2, embed_dim=256, representation_dim=64, d_state=16,
                      expand=2.0, compress_ratio=8, squeeze_factor=8)


def pad_to_multiple(x: torch.Tensor, multiple: int = 8) -> tuple[torch.Tensor, tuple[int, int]]:
    """Reflect-pad the bottom and right borders so both sides are multiples of the given number."""
    height, width = x.shape[-2:]
    pad_h, pad_w = (-height) % multiple, (-width) % multiple
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, (height, width)


class RepositoryImports:
    """Temporarily put a repository first on sys.path; both baselines ship same-named top-level modules.

    The transformer baseline's ``models/transformer.py`` assigns ``CUDA_VISIBLE_DEVICES`` ("2, 3") at import
    time. The CUDA runtime is already initialised by then and keeps working, but ``torch.cuda.device_count()``
    re-reads the variable through NVML and reports zero devices, which breaks every later ``torch.load`` with a
    CUDA ``map_location``. The variable is therefore restored to its previous value (or removed) on exit.
    """

    module_names = ("function", "net", "models", "models.transformer", "models.StyTR", "models.ViT_helper", "sampler")

    def __init__(self, directory: Path) -> None:
        self.directory = str(directory)
        self.visible_devices: Optional[str] = None

    def __enter__(self) -> "RepositoryImports":
        self.visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        for name in self.module_names:
            sys.modules.pop(name, None)
        sys.path.insert(0, self.directory)
        return self

    def __exit__(self, *exc_info) -> None:
        sys.path.remove(self.directory)
        for name in self.module_names:
            sys.modules.pop(name, None)
        if os.environ.get("CUDA_VISIBLE_DEVICES") != self.visible_devices:
            log.warning("an upstream module changed CUDA_VISIBLE_DEVICES to %r; restoring %r",
                        os.environ.get("CUDA_VISIBLE_DEVICES"), self.visible_devices)
            if self.visible_devices is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = self.visible_devices


def load_samam_weights(checkpoint_path: str) -> tuple[dict, dict]:
    """Return the network weights and the stored hyper-parameters of an official or a short-run checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    weights = {key[6:]: value for key, value in state.items() if key.startswith("model.")} or state
    hyper = {key: value for key, value in dict(checkpoint.get("hyper_parameters", {})).items()
             if isinstance(value, (int, float, str, bool))}
    hyper["global_step"] = checkpoint.get("global_step")
    return weights, hyper


class SamamModel:
    """The state-space style transfer network with the CUDA selective scan when it is installed."""

    name = "samam"

    def __init__(self, upstream: Path, checkpoint_path: str, device: torch.device, patch_size: int = 8,
                 use_cuda_scan: bool = True, strict: bool = True) -> None:
        if str(upstream) not in sys.path:
            sys.path.insert(0, str(upstream))
        from MODEL.SaMam_model import SaMam

        weights, hyper = load_samam_weights(checkpoint_path)
        patch_size = int(hyper.get("patch_size", patch_size))
        kwargs = {key: hyper.get(key, default) for key, default in SAMAM_DEFAULTS.items()}
        self.network = SaMam(patch_size=patch_size, mamba_from_trion=int(use_cuda_scan), **kwargs)
        missing, unexpected = self.network.load_state_dict(weights, strict=strict)
        self.network.to(device).eval()
        self.device = device
        self.patch_size = patch_size
        self.use_cuda_scan = use_cuda_scan
        self.hyper_parameters = hyper
        self.load_report = {"missing_keys": len(missing), "unexpected_keys": len(unexpected), "global_step": hyper.get("global_step")}
        self.style_embedding: Optional[torch.Tensor] = None

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.network.parameters())

    @torch.no_grad()
    def set_style(self, style: torch.Tensor) -> None:
        padded, _ = pad_to_multiple(style.to(self.device))
        self.style_embedding = self.network.global_embedder(self.network.style_encoder(padded))

    @torch.no_grad()
    def encode(self, content: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Run the content encoder and the style-aware blocks; return the pre-decoder feature map."""
        padded, size = pad_to_multiple(content.to(self.device))
        features = self.network.content_encoder(padded)
        for group in self.network.SAVSSGs:
            features = group(features, self.style_embedding)
        return features, size

    @torch.no_grad()
    def decode(self, features: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        height, width = size
        return self.network.decoder(features)[..., :height, :width].clamp(0, 1)

    def stylize(self, content: torch.Tensor) -> torch.Tensor:
        features, size = self.encode(content)
        return self.decode(features, size)

    @torch.no_grad()
    def forward_full(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """The upstream two-input forward, used for the full-cost measurements."""
        return self.network(content.to(self.device), style.to(self.device))


class AdainModel:
    """Adaptive instance normalisation with the released VGG encoder and decoder."""

    name = "adain"

    def __init__(self, repository: Path, vgg_path: str, decoder_path: str, device: torch.device) -> None:
        with RepositoryImports(repository):
            import net as adain_net
            from function import adaptive_instance_normalization

        self.adain = adaptive_instance_normalization
        vgg = adain_net.vgg
        vgg.load_state_dict(torch.load(vgg_path, map_location="cpu"))
        self.encoder = nn.Sequential(*list(vgg.children())[:31]).to(device).eval()
        self.decoder = adain_net.decoder
        self.decoder.load_state_dict(torch.load(decoder_path, map_location="cpu"))
        self.decoder.to(device).eval()
        self.device = device
        self.style_features: Optional[torch.Tensor] = None

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.encoder.parameters()) + sum(p.numel() for p in self.decoder.parameters())

    @torch.no_grad()
    def set_style(self, style: torch.Tensor) -> None:
        padded, _ = pad_to_multiple(style.to(self.device))
        self.style_features = self.encoder(padded)

    @torch.no_grad()
    def stylize(self, content: torch.Tensor) -> torch.Tensor:
        padded, (height, width) = pad_to_multiple(content.to(self.device))
        features = self.adain(self.encoder(padded), self.style_features)
        return self.decoder(features)[..., :height, :width].clamp(0, 1)

    @torch.no_grad()
    def forward_full(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        self.set_style(style)
        return self.stylize(content)


def stub_detr_utilities() -> None:
    """Provide empty stand-ins for modules the transformer baseline imports but never uses at inference."""
    if "torch._six" not in sys.modules:
        six = types.ModuleType("torch._six")
        six.container_abcs = collections.abc
        sys.modules["torch._six"] = six
    if "util.misc" in sys.modules:
        return
    util = types.ModuleType("util")
    misc = types.ModuleType("util.misc")
    for name in ("NestedTensor", "nested_tensor_from_tensor_list", "accuracy", "get_world_size", "interpolate",
                 "is_dist_avail_and_initialized"):
        setattr(misc, name, None)
    box_ops = types.ModuleType("util.box_ops")
    util.misc, util.box_ops = misc, box_ops
    sys.modules["util"], sys.modules["util.misc"], sys.modules["util.box_ops"] = util, misc, box_ops


class StytrModel:
    """The transformer baseline; the forward is re-implemented to accept non-square content."""

    name = "stytr2"

    def __init__(self, repository: Path, embedding_path: str, transformer_path: str, decoder_path: str,
                 device: torch.device) -> None:
        stub_detr_utilities()
        if device.type == "cuda":
            torch.zeros(1, device=device)
        with RepositoryImports(repository):
            import models.transformer as transformer_module
            import models.StyTR as stytr_module

        self.embedding = stytr_module.PatchEmbed()
        self.embedding.load_state_dict(torch.load(embedding_path, map_location="cpu"))
        self.transformer = transformer_module.Transformer()
        self.transformer.load_state_dict(torch.load(transformer_path, map_location="cpu"))
        self.decoder = stytr_module.decoder
        self.decoder.load_state_dict(torch.load(decoder_path, map_location="cpu"))
        for module in (self.embedding, self.transformer, self.decoder):
            module.to(device).eval()
        self.device = device
        self.style_tokens: Optional[torch.Tensor] = None

    def parameter_count(self) -> int:
        return sum(p.numel() for module in (self.embedding, self.transformer, self.decoder) for p in module.parameters())

    @torch.no_grad()
    def set_style(self, style: torch.Tensor) -> None:
        padded, _ = pad_to_multiple(style.to(self.device))
        tokens = self.embedding(padded).flatten(2).permute(2, 0, 1)
        self.style_tokens = self.transformer.encoder_s(tokens, src_key_padding_mask=None, pos=None)

    @torch.no_grad()
    def stylize(self, content: torch.Tensor) -> torch.Tensor:
        """Follow the upstream forward but interpolate the positional encoding to the content grid."""
        padded, (height, width) = pad_to_multiple(content.to(self.device))
        content_map = self.embedding(padded)
        batch, channels, h, w = content_map.shape
        position = F.interpolate(self.transformer.new_ps(self.transformer.averagepooling(content_map)), mode="bilinear", size=(h, w))
        position = position.flatten(2).permute(2, 0, 1)
        tokens = content_map.flatten(2).permute(2, 0, 1)
        encoded = self.transformer.encoder_c(tokens, src_key_padding_mask=None, pos=position)
        hidden = self.transformer.decoder(encoded, self.style_tokens, memory_key_padding_mask=None, pos=None, query_pos=position)[0]
        hidden = hidden.permute(1, 2, 0).reshape(batch, channels, h, w)
        return self.decoder(hidden)[..., :height, :width].clamp(0, 1)

    @torch.no_grad()
    def forward_full(self, content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        self.set_style(style)
        return self.stylize(content)


def build_model(name: str, repositories: dict[str, Path], weights: dict[str, str], device: torch.device,
                samam_checkpoint: Optional[str] = None, use_cuda_scan: bool = True):
    """Construct one of the three wrappers from the repository checkouts and the resolved weight paths."""
    if name == "samam":
        return SamamModel(repositories["SaMam"], samam_checkpoint or weights["samam_x8"], device, use_cuda_scan=use_cuda_scan)
    if name == "adain":
        return AdainModel(repositories["pytorch-AdaIN"], weights["vgg"], weights["adain_decoder"], device)
    if name == "stytr2":
        return StytrModel(repositories["StyTR-2"], weights["stytr2_embedding"], weights["stytr2_transformer"],
                          weights["stytr2_decoder"], device)
    raise ValueError(f"unknown model {name}")
