"""Figure 1(d): unknown attacks arrive one after the other, with one update per attack."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..config import Config
from ..data import prepare_data
from ..training import seed_everything
from ..update import build_update_set, refresh_detector, update_head
from .common import fit_proposed, to_device


def run(cfg: Config, seed: int, out: Path) -> list[dict]:
    data = prepare_data(cfg.data, seed)
    X, y, X_test, stream = to_device(
        cfg, data.X_train, data.y_train, data.X_test, data.X_stream
    )
    seed_everything(seed)
    detector = fit_proposed(cfg, X, y)
    learned = list(data.class_names)
    rows = []

    def evaluate(step: int, arrived: str, n_new: int) -> None:
        pred = detector.predict(X_test)
        old = np.isin(data.test_names, data.class_names)
        new = np.isin(data.test_names, learned[data.n_known:])
        future = ~np.isin(data.test_names, learned)
        truth = np.array([learned.index(n) if n in learned else -1 for n in data.test_names])
        flagged = pred.labels == len(learned)

        def mean(values, mask):
            return float(np.mean(values[mask])) if mask.any() else float("nan")

        rows.append({
            "step": step, "arrived": arrived, "n_new": n_new, "n_classes": len(learned),
            "original_accuracy": mean(pred.closed == truth, old),
            "learned_accuracy": mean(pred.closed == truth, new),
            "false_unknown_rate": mean(flagged, old),
            "remaining_unknown_tpr": mean(flagged, future),
        })

    evaluate(0, "-", 0)
    for step, attack in enumerate(cfg.data.unknown, start=1):
        arriving = stream[torch.as_tensor(data.stream_names == attack, device=stream.device)]
        new = arriving[detector.detect_unknown(arriving)]
        if len(new) > 0:
            label = len(learned)
            X = torch.cat([X, new])
            y = torch.cat([y, y.new_full((len(new),), label)])
            history = y < label
            Xu, yu = build_update_set(
                X[history], y[history], new, per_class=cfg.update.samples_per_class
            )
            updated = update_head(detector.model, Xu, yu, cfg, "distilled").model
            detector = refresh_detector(updated, Xu, cfg)
            learned.append(attack)
        evaluate(step, attack, len(new))
    return rows
