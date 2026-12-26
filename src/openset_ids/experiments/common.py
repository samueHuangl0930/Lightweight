"""Steps shared by the experiments."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from ..baselines import CVAEEVT, EVM, OpenMax
from ..config import Config
from ..data import OpenSetData
from ..openset import EVTModel, OpenSetDetector
from ..training import train_vae_classifier

BASELINES = {"CVAE-EVT": CVAEEVT, "OpenMax": OpenMax, "EVM": EVM}


def to_device(cfg: Config, *arrays: np.ndarray) -> tuple[Tensor, ...]:
    return tuple(torch.tensor(a, device=cfg.torch_device) for a in arrays)


def fit_proposed(cfg: Config, X: Tensor, y: Tensor) -> OpenSetDetector:
    """Stages 1 and 2."""
    model = train_vae_classifier(X, y, int(y.max()) + 1, cfg.model, cfg.train)
    return OpenSetDetector(model, EVTModel(cfg.evt)).fit(X)


def fit_method(name: str, cfg: Config, X: Tensor, y: Tensor):
    return fit_proposed(cfg, X, y) if name == "Proposed" else BASELINES[name](cfg).fit(X, y)


def detected_stream(detector: OpenSetDetector, data: OpenSetData, cfg: Config) -> Tensor:
    """Unknown attacks of the stream that stage 2 catches.

    The paper filters out misclassified data before an update. The stream holds only unknown
    attacks, which has the same effect as an analyst discarding false alarms.
    """
    (stream,) = to_device(cfg, data.X_stream)
    return stream[detector.detect_unknown(stream)]


def warm_up(cfg: Config) -> None:
    """Run every kernel once so that the first timed method does not pay for start-up."""
    X = torch.randn(1024, 8, device=cfg.torch_device)
    y = torch.arange(1024, device=cfg.torch_device) % 3
    short = Config(**{**cfg.__dict__, "train": type(cfg.train)(2, 512, 1e-3, 1e-3)})
    fit_proposed(short, X, y)
    EVM(short).fit(X, y).predict(X)
