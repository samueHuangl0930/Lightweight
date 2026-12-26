"""Build the open-set train / test / unknown-stream split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import DataConfig
from .loaders import load_raw
from .preprocessing import FeatureScaler, smote, undersample


@dataclass
class OpenSetData:
    """Known classes are ``0..n_known-1``; every unknown attack has label ``n_known``.

    ``X_stream`` is the 70% part of the unknown attacks. The model never trains on it in
    stages 1 and 2. In stage 3 it plays the live traffic from which unknown attacks are
    detected, so nothing used for an update comes from the test set.
    """

    class_names: list[str]
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    test_names: np.ndarray
    X_stream: np.ndarray
    stream_names: np.ndarray

    @property
    def n_known(self) -> int:
        return len(self.class_names)

    @property
    def known_test(self) -> tuple[np.ndarray, np.ndarray]:
        mask = self.y_test < self.n_known
        return self.X_test[mask], self.y_test[mask]


def _balance_and_split(X, y, cfg: DataConfig, targets: dict[str, int], seed: int):
    rng = np.random.default_rng(seed)
    X, y = undersample(X, y, targets, rng)
    if cfg.resample_before_split:
        X, y = smote(X, y, targets, seed)
        return train_test_split(X, y, test_size=cfg.test_size, stratify=y, random_state=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=seed
    )
    train_targets = {c: round(t * (1 - cfg.test_size)) for c, t in targets.items()}
    X_tr, y_tr = smote(X_tr, y_tr, train_targets, seed)
    return X_tr, X_te, y_tr, y_te


def make_split(X: pd.DataFrame, y: pd.Series, cfg: DataConfig, seed: int) -> OpenSetData:
    targets = {c: cfg.class_counts[c] for c in [*cfg.known, *cfg.unknown]}
    X_tr, X_te, y_tr, y_te = _balance_and_split(X, y, cfg, targets, seed)
    code = {name: i for i, name in enumerate(cfg.known)}
    code.update(dict.fromkeys(cfg.unknown, len(cfg.known)))
    is_known = y_tr.isin(cfg.known).to_numpy()
    scaler = FeatureScaler(cfg.scale_quantiles, cfg.clip_margin).fit(X_tr[is_known])
    return OpenSetData(
        class_names=list(cfg.known),
        X_train=scaler.transform(X_tr[is_known]),
        y_train=y_tr[is_known].map(code).to_numpy("int64"),
        X_test=scaler.transform(X_te),
        y_test=y_te.map(code).to_numpy("int64"),
        test_names=y_te.to_numpy(),
        X_stream=scaler.transform(X_tr[~is_known]),
        stream_names=y_tr[~is_known].to_numpy(),
    )


def prepare_data(cfg: DataConfig, seed: int) -> OpenSetData:
    X, y = load_raw(cfg.name, cfg.root)
    return make_split(X, y, cfg, seed)
