"""Choose the EVT rejection rule without touching the test set or the real unknown attacks.

Each known attack in turn plays the unknown one: it is removed from the training rows, a model
is trained on 80% of the rest, and every candidate rule is scored on the other 20% plus the
removed attack.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from ..config import Config
from ..data import prepare_data
from ..evaluation import open_set_metrics
from ..openset import EVTModel, OpenSetDetector
from ..training import seed_everything, train_vae_classifier
from .common import to_device

CANDIDATES = {
    f"{rule}{'/class' if per_class else ''} {value:g}": {
        "rule": rule, "per_class": per_class, key: value
    }
    for rule, key, values in (
        ("mef_threshold", "tail_max", (0.15, 0.10, 0.05, 0.03)),
        ("gpd_quantile", "risk", (0.05, 0.02, 0.01, 0.005)),
    )
    for value in values
    for per_class in (False, True)
}


def run(cfg: Config, seed: int, out: Path) -> list[dict]:
    data = prepare_data(cfg.data, seed)
    rows = []
    for held_out in range(1, data.n_known):  # class 0 is normal traffic
        pseudo = data.y_train == held_out
        labels = np.where(data.y_train > held_out, data.y_train - 1, data.y_train)
        X_fit, X_val, y_fit, y_val = train_test_split(
            data.X_train[~pseudo], labels[~pseudo], test_size=0.2,
            stratify=labels[~pseudo], random_state=seed,
        )
        n = data.n_known - 1
        # The same 20% share as the known validation rows.
        unknown = data.X_train[pseudo]
        unknown = unknown[: max(1, round(len(unknown) * 0.2))]
        X_val = np.concatenate([X_val, unknown])
        y_val = np.concatenate([y_val, np.full(len(unknown), n)])
        X, y, X_eval = to_device(cfg, X_fit, y_fit, X_val)
        seed_everything(seed)
        model = train_vae_classifier(X, y, n, cfg.model, cfg.train)
        for name, change in CANDIDATES.items():
            detector = OpenSetDetector(model, EVTModel(replace(cfg.evt, **change))).fit(X)
            rows.append({"method": name, "held_out": data.class_names[held_out]}
                        | open_set_metrics(y_val, detector.predict(X_eval), n))
    return rows
