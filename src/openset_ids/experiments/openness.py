"""Figure 8: move known attacks to the unknown side one at a time."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ..config import Config
from ..data import load_raw
from ..data.splits import make_split
from ..evaluation import open_set_metrics, openness
from ..training import seed_everything
from .common import BASELINES, fit_method, to_device


def run(cfg: Config, seed: int, out: Path) -> list[dict]:
    order = cfg.openness_unknown_orders
    if not order:
        print(f"  {cfg.data.name}: no openness_unknown_orders in its config, skipped")
        return []
    frame, labels = load_raw(cfg.data.name, cfg.data.root)
    classes = list(cfg.data.class_counts)
    rows = []
    for k in range(1, len(order) + 1):
        unknown = order[:k]
        known = [c for c in classes if c not in unknown]
        data = make_split(frame, labels, replace(cfg.data, known=known, unknown=unknown), seed)
        X, y, X_test = to_device(cfg, data.X_train, data.y_train, data.X_test)
        for method in ["Proposed", *BASELINES]:
            seed_everything(seed)
            pred = fit_method(method, cfg, X, y).predict(X_test)
            rows.append(
                {"method": method, "n_unknown": k,
                 "openness": round(openness(len(known), len(classes), len(known)), 4)}
                | open_set_metrics(data.y_test, pred, data.n_known)
            )
    return rows
