"""CVAE-EVT after Yang et al., IEEE TIFS 2021 [11]: a class-conditional VAE plus EVT.

Simplified: the class condition enters the decoder only, and at test time it is the class
predicted by a separately trained classifier on the encoder's latent space.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ..config import Config
from ..models import VAE, TeacherHead, kl_loss, reconstruction_loss
from ..openset import EVTModel, Prediction
from ..training import fit, predict_in_batches, train_classifier


class CVAEEVT:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def fit(self, X: Tensor, y: Tensor) -> CVAEEVT:
        m, t = self.cfg.model, self.cfg.train
        self.n = int(y.max()) + 1
        self.vae = VAE(X.shape[1], m.encoder_hidden, m.latent_dim, cond_dim=self.n).to(X.device)

        def loss_fn(xb: Tensor, yb: Tensor) -> Tensor:
            mu, logvar = self.vae.encode(xb)
            x_hat = self.vae.decode(self.vae.sample(mu, logvar), self._condition(yb))
            return reconstruction_loss(xb, x_hat) + t.kl_weight * kl_loss(mu, logvar)

        fit(self.vae.parameters(), loss_fn, (X, y), t)
        latent = predict_in_batches(lambda x: self.vae.encode(x)[0], X)
        self.head = TeacherHead(m.latent_dim, m.teacher_hidden, self.n)
        train_classifier(self.head, latent, y, t)
        closed, errors = self._closed_and_errors(X)
        self.evt = EVTModel(self.cfg.evt).fit(errors, closed)
        return self

    def _condition(self, y: Tensor) -> Tensor:
        return F.one_hot(y, self.n).float()

    def _closed_and_errors(self, X: Tensor) -> tuple[np.ndarray, np.ndarray]:
        def run(x: Tensor) -> Tensor:
            z = self.vae.encode(x)[0]
            closed = self.head(z).argmax(1)
            error = (x - self.vae.decode(z, self._condition(closed))).pow(2).sum(1)
            return torch.stack([closed.double(), error.double()], dim=1)

        out = predict_in_batches(run, X).cpu().numpy()
        return out[:, 0].astype(int), out[:, 1]

    def predict(self, X: Tensor) -> Prediction:
        closed, errors = self._closed_and_errors(X)
        unknown = self.evt.is_unknown(errors, closed)
        return Prediction(closed, np.where(unknown, self.n, closed), errors)
