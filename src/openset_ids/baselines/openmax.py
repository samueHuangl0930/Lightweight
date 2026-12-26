"""OpenMax, Bendale and Boult, CVPR 2016 [12], on a shallow network."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from ..config import Config
from ..models import mlp
from ..openset import Prediction, fit_weibull
from ..training import predict_in_batches, train_classifier


class OpenMax:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def fit(self, X: Tensor, y: Tensor) -> OpenMax:
        b = self.cfg.baselines
        self.n = int(y.max()) + 1
        self.net = train_classifier(
            mlp([X.shape[1], *b.openmax_hidden, self.n]), X, y, self.cfg.train
        )
        logits = predict_in_batches(self.net, X)
        correct = logits.argmax(1) == y
        means, tails = [], []
        for c in range(self.n):
            rows = logits[(y == c) & correct]
            if len(rows) < b.openmax_tail:  # hardly ever classified correctly: use all rows
                rows = logits[y == c]
            means.append(rows.mean(0))
            distances = (rows - means[-1]).norm(dim=1)
            tails.append(distances.topk(min(b.openmax_tail, len(distances))).values)
        self.means = torch.stack(means)
        # As in libMR, each tail is shifted so that its smallest value is 1.
        self.shift = torch.stack([t.min() for t in tails]) - 1
        fits = [
            fit_weibull((t - s)[None]) for t, s in zip(tails, self.shift, strict=True)
        ]
        self.shape = torch.cat([f[0] for f in fits])
        self.scale = torch.cat([f[1] for f in fits])
        return self

    def _probabilities(self, x: Tensor) -> Tensor:
        logits = self.net(x)
        distances = (torch.cdist(logits, self.means) - self.shift).clamp_min(0).double()
        cdf = 1 - torch.exp(-((distances / self.scale) ** self.shape))
        alpha = min(self.cfg.baselines.openmax_alpha, self.n)
        rank = logits.argsort(1, descending=True).argsort(1)
        weight = 1 - ((alpha - rank).clamp_min(0) / alpha) * cdf
        kept = logits * weight
        revised = torch.cat([kept, (logits - kept).sum(1, keepdim=True)], dim=1)
        return torch.cat([revised.softmax(1), logits.double()], dim=1)

    def predict(self, X: Tensor) -> Prediction:
        out = predict_in_batches(self._probabilities, X).cpu().numpy()
        probs, logits = out[:, : self.n + 1], out[:, self.n + 1 :]
        return Prediction(logits.argmax(1), probs.argmax(1), probs[:, self.n].astype(np.float64))
