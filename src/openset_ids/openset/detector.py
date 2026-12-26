"""Stage 2: turn a trained model and an error-threshold rule into an open-set detector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..models import VAEClassifier
from ..training import predict_in_batches


@dataclass
class Prediction:
    closed: np.ndarray  # best known class
    labels: np.ndarray  # the same, with rejected samples set to n_known
    scores: np.ndarray  # higher means more likely unknown


def reconstruction_errors(model: VAEClassifier, X: Tensor) -> np.ndarray:
    """Squared error per sample, Eq. (8), with the latent mean so that it is deterministic."""

    def error(x: Tensor) -> Tensor:
        return (x - model.vae.decode(model.vae.encode(x)[0])).pow(2).sum(dim=1)

    return predict_in_batches(error, X).double().cpu().numpy()


class OpenSetDetector:
    def __init__(self, model: VAEClassifier, rule):
        self.model = model.eval()
        self.rule = rule
        self.n_known = model.head.n_classes

    def classify(self, X: Tensor) -> np.ndarray:
        vae, head = self.model.vae, self.model.head
        return predict_in_batches(lambda x: head(vae.encode(x)[0]).argmax(1), X).cpu().numpy()

    def fit(self, X_known: Tensor) -> OpenSetDetector:
        self.rule.fit(reconstruction_errors(self.model, X_known), self.classify(X_known))
        return self

    def predict(self, X: Tensor) -> Prediction:
        closed = self.classify(X)
        errors = reconstruction_errors(self.model, X)
        labels = np.where(self.rule.is_unknown(errors, closed), self.n_known, closed)
        return Prediction(closed, labels, errors)

    def detect_unknown(self, X: Tensor) -> Tensor:
        """Boolean mask of the samples rejected as unknown."""
        return torch.as_tensor(self.predict(X).labels == self.n_known, device=X.device)
