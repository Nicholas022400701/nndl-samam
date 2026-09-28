"""Optical flow, backward warping, occlusion masks and the temporal warping error.

Definitions: for consecutive frames I_{t-1}, I_t the RAFT-Large network (C_T_SKHT_V2 weights, twelve
iterations) estimates the forward flow F_f (t-1 -> t) and the backward flow F_b (t -> t-1). Warping
samples the previous image at p + F_b(p) with bilinear interpolation, so it aligns the previous frame to
the current pixel grid. A pixel is excluded from the comparison when the forward-backward consistency
check fails (|F_b + F_f(p + F_b)|^2 > 0.01 (|F_b|^2 + |F_f(p + F_b)|^2) + 0.5), when it lies on a motion
boundary (|grad u|^2 + |grad v|^2 > 0.01 |F_b|^2 + 0.002) or when p + F_b(p) leaves the image. The
warping error is the mean squared RGB difference over the remaining pixels, values in [0, 1].
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def build_raft(weights_path: str, device: torch.device):
    """Load RAFT-Large from the attached weights without downloading anything."""
    from torchvision.models.optical_flow import raft_large

    network = raft_large(weights=None, progress=False)
    network.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return network.to(device).eval()


@torch.no_grad()
def estimate_flow(raft, source: torch.Tensor, target: torch.Tensor, iterations: int = 12) -> torch.Tensor:
    """Return the flow from the source frame to the target frame in pixels, channels (dx, dy)."""
    return raft(source * 2 - 1, target * 2 - 1, num_flow_updates=iterations)[-1]


def sampling_grid(flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn a pixel flow field into a normalised grid_sample grid plus an inside-image mask."""
    batch, _, height, width = flow.shape
    ys, xs = torch.meshgrid(torch.arange(height, device=flow.device, dtype=flow.dtype),
                            torch.arange(width, device=flow.device, dtype=flow.dtype), indexing="ij")
    x = xs[None] + flow[:, 0]
    y = ys[None] + flow[:, 1]
    grid_x = 2 * x / max(width - 1, 1) - 1
    grid_y = 2 * y / max(height - 1, 1) - 1
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    return torch.stack([grid_x, grid_y], -1), inside[:, None]


def warp(previous: torch.Tensor, backward_flow: torch.Tensor) -> torch.Tensor:
    """Align an image or feature map of the previous frame to the current frame."""
    grid, _ = sampling_grid(backward_flow)
    return F.grid_sample(previous, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def occlusion_mask(forward_flow: torch.Tensor, backward_flow: torch.Tensor) -> torch.Tensor:
    """Return a (B, 1, H, W) mask that is one where the previous frame can be compared with the current one."""
    grid, inside = sampling_grid(backward_flow)
    forward_at = F.grid_sample(forward_flow, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

    def squared_norm(field: torch.Tensor) -> torch.Tensor:
        return (field ** 2).sum(1, keepdim=True)

    disoccluded = squared_norm(backward_flow + forward_at) > 0.01 * (squared_norm(backward_flow) + squared_norm(forward_at)) + 0.5
    u, v = backward_flow[:, 0:1], backward_flow[:, 1:2]
    du_dx, dv_dy = torch.zeros_like(u), torch.zeros_like(v)
    du_dy, dv_dx = torch.zeros_like(u), torch.zeros_like(v)
    du_dx[..., 1:-1] = (u[..., 2:] - u[..., :-2]) / 2
    dv_dy[..., 1:-1, :] = (v[..., 2:, :] - v[..., :-2, :]) / 2
    du_dy[..., 1:-1, :] = (u[..., 2:, :] - u[..., :-2, :]) / 2
    dv_dx[..., 1:-1] = (v[..., 2:] - v[..., :-2]) / 2
    gradient = du_dx ** 2 + du_dy ** 2 + dv_dy ** 2 + dv_dx ** 2
    boundary = gradient > 0.01 * squared_norm(backward_flow) + 0.002
    return ((~disoccluded) & (~boundary) & inside).float()


def warping_error(current: torch.Tensor, previous_warped: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean squared RGB difference over the unmasked pixels; NaN when the mask is empty."""
    count = mask.sum().item()
    if count == 0:
        return float("nan")
    return (((current - previous_warped) ** 2) * mask).sum().item() / (3 * count)


def downscale_flow(backward_flow: torch.Tensor, factor: int) -> torch.Tensor:
    """Resample a pixel flow to 1/factor resolution and rescale its magnitude accordingly."""
    _, _, height, width = backward_flow.shape
    return F.interpolate(backward_flow, size=(height // factor, width // factor), mode="bilinear", align_corners=False) / factor


def downscale_mask(mask: torch.Tensor, factor: int) -> torch.Tensor:
    """Average-pool a binary mask and threshold it at one half."""
    return (F.avg_pool2d(mask, factor) >= 0.5).float()
