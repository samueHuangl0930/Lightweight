"""One mini-batch loop shared by every network in the project."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable

import numpy as np
import torch
from torch import Tensor, nn

from ..config import ModelConfig, TrainConfig
from ..models import (
    VAE,
    TeacherHead,
    VAEClassifier,
    classification_loss,
    kl_loss,
    reconstruction_loss,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit(
    parameters: Iterable[nn.Parameter],
    loss_fn: Callable[..., Tensor],
    tensors: tuple[Tensor, ...],
    cfg: TrainConfig,
) -> list[float]:
    """Minimise ``loss_fn(*batch)`` with Adam and return the mean loss of each epoch."""
    if cfg.lr_schedule not in ("cosine", "constant"):
        raise ValueError(f"Unknown learning rate schedule: {cfg.lr_schedule}")
    optimizer = torch.optim.Adam(parameters, lr=cfg.lr)
    n, device = len(tensors[0]), tensors[0].device
    history = []
    for epoch in range(cfg.epochs):
        if cfg.lr_schedule == "cosine":
            for group in optimizer.param_groups:
                group["lr"] = cfg.lr * 0.5 * (1 + math.cos(math.pi * epoch / cfg.epochs))
        total = torch.zeros((), device=device)
        for index in torch.randperm(n, device=device).split(cfg.batch_size):
            loss = loss_fn(*(t[index] for t in tensors))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(index)
        history.append(total / n)
    return torch.stack(history).tolist()


def train_vae_classifier(
    X: Tensor, y: Tensor, n_classes: int, model_cfg: ModelConfig, train_cfg: TrainConfig
) -> VAEClassifier:
    """Stage 1: train encoder, decoder and classifier jointly with Eq. (7)."""
    vae = VAE(X.shape[1], model_cfg.encoder_hidden, model_cfg.latent_dim)
    head = TeacherHead(model_cfg.latent_dim, model_cfg.teacher_hidden, n_classes)
    model = VAEClassifier(vae, head).to(X.device).train()

    def loss_fn(xb: Tensor, yb: Tensor) -> Tensor:
        logits, x_hat, mu, logvar = model(xb)
        return (
            reconstruction_loss(xb, x_hat)
            + train_cfg.kl_weight * kl_loss(mu, logvar)
            + classification_loss(logits, yb)
        )

    fit(model.parameters(), loss_fn, (X, y), train_cfg)
    return model.eval()


def train_classifier(net: nn.Module, X: Tensor, y: Tensor, cfg: TrainConfig) -> nn.Module:
    """Train a plain classifier with cross-entropy."""
    net.to(X.device).train()
    fit(net.parameters(), lambda xb, yb: classification_loss(net(xb), yb), (X, y), cfg)
    return net.eval()


@torch.no_grad()
def predict_in_batches(fn: Callable[[Tensor], Tensor], X: Tensor, size: int = 8192) -> Tensor:
    return torch.cat([fn(chunk) for chunk in X.split(size)])
