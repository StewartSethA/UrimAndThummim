"""Blend weight map of the tiled inference: villa's compute_importance_map_2d, copied verbatim from
github.com/ScrollPrize/villa (vesuvius/src/vesuvius/ink_detection/inference/infer.py, commit b408d54c2eb3a299458dc43b5c03418607ebb462)."""
from __future__ import annotations

import torch


def compute_importance_map_2d(
    *,
    patch_size: tuple[int, int],
    mode: str,
    sigma_scale: float = 0.125,
) -> torch.Tensor:
    """Build the exact flat constant, Gaussian, or floored Hann blend map."""

    patch_h, patch_w = (int(value) for value in patch_size)
    if patch_h <= 0 or patch_w <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size!r}")
    mode = str(mode).strip().lower()
    if mode == "constant":
        return torch.ones((patch_h, patch_w), dtype=torch.float32)
    if mode == "hann":
        weight = torch.outer(
            torch.hann_window(patch_h, periodic=False, dtype=torch.float32),
            torch.hann_window(patch_w, periodic=False, dtype=torch.float32),
        )
        weight /= torch.clamp(weight.max(), min=torch.finfo(weight.dtype).eps)
        # An exact Hann window is zero at its outermost pixels; flooring keeps a
        # boundary covered by only one patch normalizable.
        return torch.clamp(weight, min=0.001)
    if mode != "gaussian":
        raise ValueError(f"Unsupported flat blend mode {mode!r}")
    sigma_y = max(patch_h * float(sigma_scale), 1e-6)
    sigma_x = max(patch_w * float(sigma_scale), 1e-6)
    coords_y = torch.arange(patch_h, dtype=torch.float32) - (patch_h - 1) / 2
    coords_x = torch.arange(patch_w, dtype=torch.float32) - (patch_w - 1) / 2
    grid_y, grid_x = torch.meshgrid(coords_y, coords_x, indexing="ij")
    weight = torch.exp(
        -0.5 * ((grid_y / sigma_y) ** 2 + (grid_x / sigma_x) ** 2)
    )
    weight /= torch.clamp(weight.max(), min=torch.finfo(weight.dtype).eps)
    return torch.clamp(weight, min=torch.finfo(weight.dtype).eps)
