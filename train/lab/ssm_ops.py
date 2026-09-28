"""Batched selective-scan helpers for the upstream style-transfer code base.

The upstream decoder evaluates its four-direction scan one sample at a time,
because the CUDA kernel it wraps expects the ``A`` and ``D`` parameters to be
shared across the batch while the decoder generates them per style image.
This module provides a batched implementation with per-sample ``A``/``D``
(pure PyTorch, or the CUDA kernel with the batch folded into the channel
axis), optional gradient checkpointing for the scan blocks, and a few small
loading helpers. The upstream package is patched in memory by ``install``;
nothing is edited on disk.
"""
from __future__ import annotations

import importlib
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as run_checkpointed

logger = logging.getLogger(__name__)

_use_checkpoint = False
_cuda_scan_fn: Optional[Callable] = None


def set_cuda_scan(enabled: bool) -> bool:
    """Route the scan through the CUDA kernel when enabled; return the final state."""
    global _cuda_scan_fn
    if not enabled:
        _cuda_scan_fn = None
        return False
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    _cuda_scan_fn = selective_scan_fn
    return True


def _scan_with_cuda_kernel(
    u: torch.Tensor,
    delta: torch.Tensor,
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
    c_mat: torch.Tensor,
    d_vec: Optional[torch.Tensor] = None,
    delta_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = True,
) -> torch.Tensor:
    """Run the CUDA kernel once for the whole batch.

    The kernel requires ``A`` and ``D`` without a batch axis but supports grouped
    ``B``/``C``. Folding the batch into the channel axis places channel
    ``b * kc + k * cd + j`` into group ``b * k_dirs + k``, which is exactly the
    k-th scan direction of sample ``b``, so per-sample ``A``/``D`` come for free.
    """
    batch, k_dirs, n_state, length = b_mat.shape
    kc = u.shape[1]
    if a_mat.dim() != 3:
        a_mat = a_mat.unsqueeze(0).expand(batch, kc, n_state)
    a_flat = a_mat.reshape(batch * kc, n_state)
    d_flat = None
    if d_vec is not None:
        if d_vec.dim() != 2:
            d_vec = d_vec.unsqueeze(0).expand(batch, kc)
        d_flat = d_vec.reshape(batch * kc).float().contiguous()
    bias_flat = None if delta_bias is None else delta_bias.reshape(-1).repeat(batch).float().contiguous()
    y = _cuda_scan_fn(
        u.reshape(1, batch * kc, length).float().contiguous(),
        delta.reshape(1, batch * kc, length).float().contiguous(),
        a_flat.float().contiguous(),
        b_mat.reshape(1, batch * k_dirs, n_state, length).float().contiguous(),
        c_mat.reshape(1, batch * k_dirs, n_state, length).float().contiguous(),
        d_flat,
        None,
        bias_flat,
        delta_softplus,
        False,
    )
    return y.view(batch, kc, length)


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
    c_mat: torch.Tensor,
    d_vec: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    delta_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = True,
    return_last_state: bool = False,
    **_: object,
) -> torch.Tensor:
    """Sequential selective scan in fp32 that accepts a batch axis on ``A`` and ``D``.

    Shapes are ``u``/``delta`` (B, KC, L), ``A`` (KC, N) or (B, KC, N), ``B``/``C``
    (B, K, N, L) and ``D`` (KC,) or (B, KC). The recurrence is the upstream
    pure-PyTorch reference; only the parameter broadcasting differs. When the
    CUDA kernel is enabled and the inputs live on the GPU, the folded kernel
    call is used instead.
    """
    if _cuda_scan_fn is not None and u.is_cuda:
        return _scan_with_cuda_kernel(u, delta, a_mat, b_mat, c_mat, d_vec, delta_bias, delta_softplus)
    batch, k_dirs, n_state, length = b_mat.shape
    kc = u.shape[1]
    per_direction = kc // k_dirs
    if delta_bias is not None:
        delta = delta + delta_bias[..., None]
    if delta_softplus:
        delta = F.softplus(delta)
    u, delta, a_mat, b_mat, c_mat = u.float(), delta.float(), a_mat.float(), b_mat.float(), c_mat.float()
    if a_mat.dim() == 2:
        a_mat = a_mat.unsqueeze(0).expand(batch, kc, n_state)
    b_mat = b_mat.view(batch, k_dirs, 1, n_state, length).expand(batch, k_dirs, per_direction, n_state, length)
    c_mat = c_mat.view(batch, k_dirs, 1, n_state, length).expand(batch, k_dirs, per_direction, n_state, length)
    b_mat = b_mat.reshape(batch, kc, n_state, length)
    c_mat = c_mat.reshape(batch, kc, n_state, length)
    delta_a = torch.exp(torch.einsum("bdl,bdn->bdln", delta, a_mat))
    delta_b_u = torch.einsum("bdl,bdnl,bdl->bdln", delta, b_mat, u)
    state = a_mat.new_zeros((batch, kc, n_state))
    outputs = []
    for i in range(length):
        state = torch.addcmul(delta_b_u[:, :, i, :], delta_a[:, :, i, :], state)
        outputs.append((state * c_mat[:, :, :, i]).sum(-1))
    y = torch.stack(outputs, dim=2)
    if d_vec is not None:
        y = y + u * (d_vec.unsqueeze(-1) if d_vec.dim() == 2 else d_vec.view(1, kc, 1))
    return y


def _decoder_scan_batched(self, x: torch.Tensor, representation: torch.Tensor):
    """Batched replacement for the decoder's per-sample scan core."""
    import ARCHI.SAVSSM.SS2D_Decoder as decoder_module

    batch, channels, height, width = x.shape
    length = height * width
    k_dirs = 4
    x = x.view(batch, channels, -1).contiguous()
    (o1, o2, o3, o4), (i1, i2, i3, i4), _ = decoder_module.get_permute_order(height, width)
    xs = torch.stack([x[:, :, o1], x[:, :, o2], x[:, :, o3], x[:, :, o4]], dim=1)
    x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(batch, k_dirs, -1, length), self.x_proj_weight)
    dts, bs, cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
    dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(batch, k_dirs, -1, length), self.dt_projs_weight)
    xs = xs.float().view(batch, -1, length)
    dts = dts.contiguous().float().view(batch, -1, length)
    bs = bs.float().view(batch, k_dirs, -1, length)
    cs = cs.float().view(batch, k_dirs, -1, length)
    ds = self.Ds_generate(representation).view(batch, -1)
    a_mat = -torch.exp(self.A_logs_generate(representation).float()).view(batch, -1, self.d_state)
    bias = self.dt_projs_bias.float().view(-1)
    out_y = selective_scan(xs, dts, a_mat, bs, cs, ds, delta_bias=bias, delta_softplus=True)
    out_y = out_y.view(batch, k_dirs, -1, length)
    return out_y[:, 0, :, i1], out_y[:, 1, :, i2], out_y[:, 2, :, i3], out_y[:, 3, :, i4]


def _with_checkpoint(fn: Callable) -> Callable:
    """Wrap a scan core so that it recomputes activations in the backward pass."""

    def inner(self, *args):
        if _use_checkpoint and torch.is_grad_enabled() and self.training:
            return run_checkpointed(fn, self, *args, use_reentrant=False)
        return fn(self, *args)

    return inner


def install(checkpoint: bool = True) -> None:
    """Patch the upstream modules: batched scan everywhere, optional checkpointing."""
    global _use_checkpoint
    _use_checkpoint = checkpoint
    import ARCHI.selective_scan_torch as scan_module
    import ARCHI.SS2D_Encoder as encoder_module
    import ARCHI.SAVSSM.SS2D_Decoder as decoder_module

    scan_module.selective_scan_fn = selective_scan
    if not getattr(encoder_module.SS2D_encoder, "_lab_patched", False):
        encoder_module.SS2D_encoder.forward_core_S6 = _with_checkpoint(encoder_module.SS2D_encoder.forward_core_S6)
        encoder_module.SS2D_encoder._lab_patched = True
    if not getattr(decoder_module.SS2D, "_lab_patched", False):
        decoder_module.SS2D.forward_core_S7 = _with_checkpoint(_decoder_scan_batched)
        decoder_module.SS2D._lab_patched = True


def bind_scan(model: torch.nn.Module) -> int:
    """Point every module-level ``selective_scan`` attribute at the batched scan."""
    count = 0
    for module in model.modules():
        if hasattr(module, "selective_scan"):
            module.selective_scan = selective_scan
            count += 1
    return count


def self_test(embed_dim: int = 32, patch_size: int = 8, size: int = 64, batch: int = 3, seed: int = 0) -> tuple[float, float]:
    """Compare the batched forward pass with the per-sample upstream forward on the CPU."""
    from MODEL.SaMam_model import SaMam

    torch.manual_seed(seed)
    net = SaMam(embed_dim=embed_dim, patch_size=patch_size, representation_dim=16, d_state=4, expand=2.0,
                compress_ratio=8, squeeze_factor=8, mamba_from_trion=0).eval()
    content = torch.rand(batch, 3, size, size)
    style = torch.rand(batch, 3, size, size)
    with torch.no_grad():
        reference = torch.cat([net(content[i:i + 1], style[i:i + 1]) for i in range(batch)])
        install(checkpoint=False)
        bind_scan(net)
        output = net(content, style)
    return (output - reference).abs().max().item(), reference.abs().mean().item()


def loss_terms(loss_module, stylized, content, style, content_identity=None, style_identity=None):
    """Return the four unweighted loss terms of the upstream objective.

    The identity terms are optional; when the identity images are ``None`` the
    corresponding terms are returned as zeros so the caller can switch them off.
    """
    from LOSS.loss_util import normal

    content_feats = loss_module.encode_with_intermediate(content)
    style_feats = loss_module.encode_with_intermediate(style)
    stylized_feats = loss_module.encode_with_intermediate(stylized)
    content_loss = loss_module.calc_content_loss(normal(stylized_feats[-1]), normal(content_feats[-1]))
    content_loss = content_loss + loss_module.calc_content_loss(normal(stylized_feats[-2]), normal(content_feats[-2]))
    style_loss = sum(loss_module.calc_style_loss(stylized_feats[i], style_feats[i]) for i in range(5))
    zero = stylized.new_zeros(())
    if content_identity is None:
        return content_loss, style_loss, zero, zero
    identity_pixels = loss_module.calc_content_loss(content_identity, content)
    identity_pixels = identity_pixels + loss_module.calc_content_loss(style_identity, style)
    content_identity_feats = loss_module.encode_with_intermediate(content_identity)
    style_identity_feats = loss_module.encode_with_intermediate(style_identity)
    identity_feats = sum(
        loss_module.calc_content_loss(content_identity_feats[i], content_feats[i])
        + loss_module.calc_content_loss(style_identity_feats[i], style_feats[i])
        for i in range(5)
    )
    return content_loss, style_loss, identity_pixels, identity_feats


def find_input(name: str, root: str = "/kaggle/input") -> Optional[Path]:
    """Locate a mounted input file by name, trying fixed depths before a recursive search."""
    candidate = Path(name)
    if candidate.exists():
        return candidate
    root_path = Path(root)
    base = candidate.name
    for depth in (3, 1, 2, 4, 5, 6):
        pattern = "/".join(["*"] * depth + [base])
        hits = sorted(root_path.glob(pattern))
        if hits:
            return hits[0]
    hits = sorted(root_path.rglob(base))
    return hits[0] if hits else None


def display_path(path) -> str:
    """Show a mounted path relative to the input root without the account segment of the datasets layout."""
    parts = Path(path).parts
    root = Path("/kaggle/input").parts
    if parts[:len(root)] != root:
        return str(path)
    rest = list(parts[len(root):])
    if len(rest) > 2 and rest[0] in ("datasets", "notebooks", "models", "competitions"):
        del rest[1]
    return "/".join(rest)


def sanitize_config(config: dict) -> dict:
    """Apply ``display_path`` to every string value of a configuration mapping."""
    return {key: display_path(value) if isinstance(value, str) else value for key, value in config.items()}


def cuda_scan_available() -> bool:
    """Return whether the CUDA scan kernel can be imported."""
    try:
        importlib.import_module("mamba_ssm.ops.selective_scan_interface")
    except Exception:
        return False
    return True


def wheel_urls() -> tuple[str, str]:
    """Build the release wheel URLs that match the running torch and Python."""
    abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
    torch_tag = ".".join(torch.__version__.split("+")[0].split(".")[:2])
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    conv_url = (
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
        f"causal_conv1d-1.7.0+cu12torch{torch_tag}cxx11abi{abi}-{py_tag}-{py_tag}-linux_x86_64.whl"
    )
    scan_url = (
        "https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/"
        f"mamba_ssm-2.3.2.post1+cu12torch{torch_tag}cxx11abi{abi}-{py_tag}-{py_tag}-linux_x86_64.whl"
    )
    return conv_url, scan_url


def install_cuda_scan(timeout: float = 900) -> tuple[bool, dict]:
    """Install the prebuilt CUDA scan wheels if needed and report what happened."""
    started = time.time()
    if cuda_scan_available():
        return True, {"status": "already installed", "seconds": 0}
    conv_url, scan_url = wheel_urls()
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", conv_url, scan_url],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
        tail = (result.stdout + result.stderr).strip().splitlines()[-2:]
    except subprocess.TimeoutExpired:
        return False, {"status": "pip timeout", "seconds": round(time.time() - started)}
    importlib.invalidate_caches()
    if cuda_scan_available():
        return True, {"status": "installed", "wheels": [conv_url, scan_url], "seconds": round(time.time() - started)}
    return False, {"status": "import failed", "pip_tail": tail, "seconds": round(time.time() - started)}
