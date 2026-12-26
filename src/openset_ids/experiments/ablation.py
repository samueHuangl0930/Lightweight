"""Tables VI and VII: remove EVT, then remove knowledge distillation."""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..data import prepare_data
from ..evaluation import Meter, open_set_metrics
from ..openset import FixedThreshold, OpenSetDetector
from ..training import seed_everything
from ..update import build_update_set, retrain, update_head
from .common import detected_stream, fit_proposed, to_device, warm_up


def run(cfg: Config, seed: int, out: Path) -> list[dict]:
    warm_up(cfg)
    data = prepare_data(cfg.data, seed)
    X, y, X_test = to_device(cfg, data.X_train, data.y_train, data.X_test)
    seed_everything(seed)
    with Meter(cfg.torch_device) as base:
        detector = fit_proposed(cfg, X, y)
        detected = detected_stream(detector, data, cfg)

    without_evt = OpenSetDetector(detector.model, FixedThreshold()).fit(X)
    rows = []
    for method, d in (("w/o EVT", without_evt), ("Full (EVT)", detector)):
        rows.append({"method": method} | open_set_metrics(
            data.y_test, d.predict(X_test), data.n_known))

    if len(detected) == 0:
        return rows
    updates = {
        "w/o KD": lambda Xu, yu: retrain(Xu, yu, cfg),
        "Full (KD)": lambda Xu, yu: update_head(detector.model, Xu, yu, cfg, "distilled"),
    }
    for method, update in updates.items():
        seed_everything(seed)
        with Meter(cfg.torch_device) as meter:
            update(*build_update_set(X, y, detected, ratio=1.0))
        rows.append({"method": method, "update_seconds": meter.seconds,
                     "total_seconds": base.seconds + meter.seconds,
                     "update_peak_mb": meter.peak_mb})
    return rows
