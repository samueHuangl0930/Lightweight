"""Stage 3: learn a newly detected attack class at low cost."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..config import Config
from ..models import (
    VAE,
    StudentHead,
    TeacherHead,
    VAEClassifier,
    classification_loss,
    distillation_loss,
    reconstruction_loss,
)
from ..openset import EVTModel, OpenSetDetector
from ..training import fit, predict_in_batches, train_vae_classifier


@dataclass
class UpdateResult:
    model: VAEClassifier
    trained_parameters: int


def update_head(
    old: VAEClassifier, X: Tensor, y: Tensor, cfg: Config, variant: str
) -> UpdateResult:
    """Train a new head with one more output on the frozen encoder.

    Variants (the three rows of Table II):
      ``distilled``  student architecture with the KD loss, the proposed method
      ``student``    student architecture with hard labels only
      ``teacher``    teacher architecture with hard labels only
    """
    n_classes = int(y.max()) + 1
    latent = old.vae.latent_dim
    if variant == "teacher":
        head = TeacherHead(latent, cfg.model.teacher_hidden, n_classes)
    elif variant in ("student", "distilled"):
        head = StudentHead(latent, cfg.model.student_hidden, n_classes)
        if variant == "distilled" and cfg.update.init_from_teacher:
            head.init_from(old.head)
    else:
        raise ValueError(f"Unknown variant: {variant}")
    head.to(X.device).train()

    # The encoder is frozen, so latents and teacher logits are computed once, not per epoch.
    Z = predict_in_batches(lambda x: old.vae.encode(x)[0], X)
    if variant == "distilled":
        teacher_logits = predict_in_batches(old.head, Z)
        t, alpha = cfg.update.temperature, cfg.update.alpha
        fit(
            head.parameters(),
            lambda z, tl, yb: distillation_loss(head(z), tl, yb, t, alpha),
            (Z, teacher_logits, y),
            cfg.train,
        )
    else:
        fit(
            head.parameters(),
            lambda z, yb: classification_loss(head(z), yb),
            (Z, y),
            cfg.train,
        )
    model = VAEClassifier(old.vae, head).eval()
    return UpdateResult(model, sum(p.numel() for p in head.parameters()))


def retrain(X: Tensor, y: Tensor, cfg: Config) -> UpdateResult:
    """Baseline: train the complete original model from scratch, without KD."""
    model = train_vae_classifier(X, y, int(y.max()) + 1, cfg.model, cfg.train)
    return UpdateResult(model, sum(p.numel() for p in model.parameters()))


def refresh_detector(model: VAEClassifier, X: Tensor, cfg: Config) -> OpenSetDetector:
    """Make an updated model usable for the next unknown attack.

    The class just learned still has large reconstruction errors under the old decoder and
    would be rejected again. A copy of the decoder is fine-tuned on the update set with the
    encoder frozen, then the EVT threshold is refitted. The paper requires this round trip
    ("known attack classification and unknown attack recognition using Data2'") but gives no
    procedure, so this step is our reading.
    """
    vae: VAE = model.vae
    in_dim = X.shape[1]
    fresh = VAE(in_dim, cfg.model.encoder_hidden, cfg.model.latent_dim).to(X.device)
    fresh.load_state_dict(vae.state_dict())
    with torch.no_grad():
        Z = predict_in_batches(lambda x: fresh.encode(x)[0], X)
    fit(
        fresh.decoder.parameters(),
        lambda z, x: reconstruction_loss(x, fresh.decode(z)),
        (Z, X),
        cfg.train,
    )
    return OpenSetDetector(VAEClassifier(fresh, model.head), EVTModel(cfg.evt)).fit(X)
