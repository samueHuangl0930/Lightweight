"""Batched Weibull maximum likelihood, used by the OpenMax and EVM baselines."""

from __future__ import annotations

import torch
from torch import Tensor


def fit_weibull(x: Tensor, iterations: int = 50) -> tuple[Tensor, Tensor]:
    """Fit one two-parameter Weibull per row of ``x``; return ``(shape, scale)``.

    The profile likelihood equation is monotone in the shape, so bisection always converges.
    """
    x = x.double().clamp_min(1e-12)
    peak = x.max(dim=1, keepdim=True).values
    log_x = (x / peak).log()
    mean_log = log_x.mean(dim=1)
    low = torch.full_like(mean_log, 1e-2)
    high = torch.full_like(mean_log, 1e3)
    for _ in range(iterations):
        mid = (low * high).sqrt()
        power = (mid[:, None] * log_x).exp()
        too_high = (power * log_x).sum(1) / power.sum(1) - 1 / mid - mean_log > 0
        high = torch.where(too_high, mid, high)
        low = torch.where(too_high, low, mid)
    shape = (low * high).sqrt()
    scale = (shape[:, None] * log_x).exp().mean(dim=1).pow(1 / shape) * peak[:, 0]
    return shape, scale
