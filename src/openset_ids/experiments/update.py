"""Tables II and V: cost and quality of learning the detected unknown attacks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..baselines import EVM
from ..config import Config
from ..data import prepare_data
from ..evaluation import Meter, classification_metrics
from ..openset import OpenSetDetector
from ..training import seed_everything
from ..update import build_update_set, retrain, update_head
from .common import detected_stream, fit_proposed, to_device, warm_up


def run(cfg: Config, seed: int, out: Path) -> list[dict]:
    warm_up(cfg)
    data = prepare_data(cfg.data, seed)
    X, y, X_test, stream = to_device(
        cfg, data.X_train, data.y_train, data.X_test, data.X_stream
    )
    seed_everything(seed)
    detector = fit_proposed(cfg, X, y)
    detected = detected_stream(detector, data, cfg)
    if len(detected) == 0:
        print(f"  {cfg.data.name}: stage 2 detected nothing, no update possible")
        return []

    def head(variant):
        return lambda Xu, yu: update_head(detector.model, Xu, yu, cfg, variant)

    methods = {
        "Teacher": head("teacher"),
        "Student": head("student"),
        "Proposed": head("distilled"),
        "Retraining": lambda Xu, yu: retrain(Xu, yu, cfg),
        "EVM": lambda Xu, yu: EVM(cfg).fit(Xu, yu),
    }
    rows = []

    def measure(method: str, ratio: float, new, source: str) -> None:
        seed_everything(seed)
        with Meter(cfg.torch_device) as meter:
            Xu, yu = build_update_set(X, y, new, ratio=ratio)
            result = methods[method](Xu, yu)
        if method == "EVM":
            y_pred, parameters = result.predict(X_test).closed, result.vectors.numel()
        else:
            y_pred = OpenSetDetector(result.model, None).classify(X_test)
            parameters = result.trained_parameters
        learned = data.y_test == data.n_known
        rows.append(
            {"method": method, "ratio": ratio, "new_data": source, "n_new": len(new),
             "seconds": meter.seconds, "peak_mb": meter.peak_mb, "parameters": parameters}
            | classification_metrics(data.y_test, y_pred)
            | {"new_class_recall": float(np.mean(y_pred[learned] == data.n_known)),
               "known_accuracy": float(np.mean(y_pred[~learned] == data.y_test[~learned]))}
        )

    for ratio in cfg.update.sampling_ratios:
        for method in methods:
            measure(method, ratio, detected, "detected")
    # Upper bound: what the update could reach if stage 2 missed nothing.
    measure("Proposed", 1.0, stream, "all")
    measure("Retraining", 1.0, stream, "all")
    return rows
