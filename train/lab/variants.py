"""Architecture variants for the ablation runs, applied without editing the upstream code.

``apply_before_build`` swaps module-level functions that the model reads at
construction or call time; ``apply_after_build`` replaces sub-modules inside a
constructed model. The patch-size and identity-loss variants are plain
training options and do not live here.
"""
from __future__ import annotations

import torch.nn as nn


def raster_order(height: int, width: int):
    """Return the four plain raster scan orders in the upstream permutation format.

    The upstream default is a snake order that reverses direction at the end of
    every row; this variant scans rows and columns in fixed order in both
    directions, which is the usual cross-scan of vision state-space models.
    """
    length = height * width
    row_major = list(range(length))
    row_major_reversed = row_major[::-1]
    column_major = [i * width + j for j in range(width) for i in range(height)]
    column_major_reversed = column_major[::-1]

    def inverse(order):
        result = [0] * length
        for position, index in enumerate(order):
            result[index] = position
        return tuple(result)

    orders = (tuple(row_major), tuple(row_major_reversed), tuple(column_major), tuple(column_major_reversed))
    inverses = tuple(inverse(order) for order in orders)
    zeros = tuple([0] * length)
    return orders, inverses, (zeros, zeros, zeros, zeros)


class PlainInstanceNorm(nn.Module):
    """Instance normalisation with learned affine parameters that ignores the style vector."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=True)

    def forward(self, x, representation=None):
        return self.norm(x)


def apply_before_build(variant: str) -> None:
    """Install module-level replacements that must be in place before the model is built."""
    if variant == "raster":
        import ARCHI.SS2D_Encoder as encoder_module
        import ARCHI.SAVSSM.SS2D_Decoder as decoder_module

        encoder_module.get_permute_order = raster_order
        decoder_module.get_permute_order = raster_order


def apply_after_build(variant: str, model: nn.Module) -> int:
    """Replace sub-modules inside a built model and return how many were swapped."""
    replaced = 0
    if variant == "noloe":
        from ARCHI.LoE import LoE

        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, LoE):
                    setattr(parent, name, nn.Identity())
                    replaced += 1
    elif variant == "plainin":
        from ARCHI.SAVSSM.common.SAIN import SRAdaIN

        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, SRAdaIN):
                    setattr(parent, name, PlainInstanceNorm(child.inns.num_features))
                    replaced += 1
    return replaced
