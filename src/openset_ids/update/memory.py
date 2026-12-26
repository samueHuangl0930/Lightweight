"""Data storage strategy of stage 3 (Algorithm 2, lines 13-17)."""

from __future__ import annotations

import torch
from torch import Tensor


def build_update_set(
    X_known: Tensor,
    y_known: Tensor,
    X_new: Tensor,
    *,
    ratio: float | None = None,
    per_class: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Merge historical data with newly detected attacks, which get the next free label.

    ``ratio`` keeps that share of each known class and all new samples (Table V).
    ``per_class`` keeps at most that many samples of every class, new one included
    (Algorithm 2). The paper describes both and does not say how they relate.
    """
    if (ratio is None) == (per_class is None):
        raise ValueError("Give exactly one of ratio and per_class")
    new_label = int(y_known.max()) + 1
    X = torch.cat([X_known, X_new])
    y = torch.cat([y_known, y_known.new_full((len(X_new),), new_label)])
    keep = []
    for c in range(new_label + 1):
        rows = torch.nonzero(y == c).squeeze(1)
        if per_class is not None:
            size = min(per_class, len(rows))
        else:
            size = len(rows) if c == new_label else max(1, round(ratio * len(rows)))
        keep.append(rows[torch.randperm(len(rows), device=rows.device)[:size]])
    index = torch.cat(keep)
    return X[index], y[index]
