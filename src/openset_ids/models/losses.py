"""Loss functions. Each one is minimised.

Eq. (7) of the paper prints ``L = -(L_r + lambda L_KL + L_c)``. Minimising that literally would
maximise the reconstruction error, so the overall sign is treated as a typo.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def reconstruction_loss(x: Tensor, x_hat: Tensor) -> Tensor:
    """Eq. (8): squared L2 error per sample, averaged over samples."""
    return (x - x_hat).pow(2).sum(dim=1).mean()


def kl_loss(mu: Tensor, logvar: Tensor) -> Tensor:
    """Eq. (6), (9): KL divergence from N(mu, sigma^2) to N(0, I)."""
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()


def classification_loss(logits: Tensor, y: Tensor) -> Tensor:
    """Eq. (10): softmax cross-entropy."""
    return F.cross_entropy(logits, y)


def distillation_loss(
    student_logits: Tensor, teacher_logits: Tensor, y: Tensor, temperature: float, alpha: float
) -> Tensor:
    """Eq. (14)-(16): ``alpha * L_D + (1 - alpha) * L_K``.

    The teacher knows only the first ``k`` classes. The soft loss therefore compares those
    ``k`` student logits, and skips samples of newer classes, for which the teacher has no
    valid answer. The hard loss covers every class and sample.
    """
    hard = F.cross_entropy(student_logits, y)
    k = teacher_logits.shape[1]
    known = (y < k).float()
    soft_targets = F.softmax(teacher_logits / temperature, dim=1)
    log_probs = F.log_softmax(student_logits[:, :k] / temperature, dim=1)
    per_sample = -(soft_targets * log_probs).sum(dim=1)
    soft = (per_sample * known).sum() / torch.clamp(known.sum(), min=1.0)
    return alpha * soft + (1 - alpha) * hard
