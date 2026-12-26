"""Extreme Value Machine, Rudd et al., IEEE TPAMI 2018 [13].

Every training point gets a Weibull fitted on half the distances to its nearest points of
other classes. A greedy set cover then keeps only the "extreme vectors" of each class. The
rejection level is calibrated on held-out known samples.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..config import Config
from ..openset import Prediction, fit_weibull
from ..training import predict_in_batches


class EVM:
    CHUNK = 2048

    def __init__(self, cfg: Config):
        self.cfg = cfg.baselines

    def fit(self, X: Tensor, y: Tensor) -> EVM:
        self.n = int(y.max()) + 1
        order = torch.randperm(len(X), device=X.device)
        held_out, rest = order.split([len(X) // 10, len(X) - len(X) // 10])
        self._fit_vectors(X[rest], y[rest])
        scores = predict_in_batches(self._log_psi, X[held_out], self.CHUNK).max(1).values
        self.threshold = torch.quantile(scores, self.cfg.evm_known_reject)
        return self

    def _fit_vectors(self, X: Tensor, y: Tensor) -> None:
        vectors, shapes, scales, labels = [], [], [], []
        for c in range(self.n):
            own = X[y == c]
            own = own[torch.randperm(len(own), device=X.device)[: self.cfg.evm_max_per_class]]
            others = X[y != c]
            margins = torch.cat([
                torch.cdist(chunk, others).topk(self.cfg.evm_tail, largest=False).values / 2
                for chunk in own.split(self.CHUNK)
            ])
            shape, scale = fit_weibull(margins)
            keep = self._set_cover(own, shape, scale)
            vectors.append(own[keep])
            shapes.append(shape[keep])
            scales.append(scale[keep])
            labels.append(torch.full((len(keep),), c, device=X.device))
        self.vectors = torch.cat(vectors)
        self.shape = torch.cat(shapes)
        self.scale = torch.cat(scales)
        self.labels = torch.cat(labels)

    def _set_cover(self, own: Tensor, shape: Tensor, scale: Tensor) -> Tensor:
        distance = torch.cdist(own, own)
        radius = scale * (-torch.log(torch.tensor(self.cfg.evm_cover))) ** (1 / shape)
        covers = (distance <= radius[:, None]).float()
        covers.fill_diagonal_(1.0)
        gain = covers.sum(1)
        uncovered = torch.ones(len(own), device=own.device)
        keep = []
        while uncovered.any():
            best = int(gain.argmax())
            keep.append(best)
            newly = covers[best] * uncovered
            uncovered = uncovered - newly
            columns = newly.nonzero().squeeze(1)
            gain = gain - covers[:, columns].sum(1)
        return torch.tensor(keep, device=own.device)

    def _log_psi(self, x: Tensor) -> Tensor:
        """Log inclusion probability per class; the log avoids underflow far from all vectors."""
        log_psi = -((torch.cdist(x, self.vectors).double() / self.scale) ** self.shape)
        # A stiff Weibull overflows to -inf; a finite floor keeps ranking metrics defined.
        log_psi = log_psi.clamp_min(-1e300)
        out = log_psi.new_full((len(x), self.n), -torch.inf)
        return out.scatter_reduce(1, self.labels.expand(len(x), -1), log_psi, "amax")

    def predict(self, X: Tensor) -> Prediction:
        log_psi = predict_in_batches(self._log_psi, X, self.CHUNK)
        best, closed = log_psi.max(1)
        labels = torch.where(best < self.threshold, self.n, closed)
        return Prediction(closed.cpu().numpy(), labels.cpu().numpy(), -best.cpu().numpy())
