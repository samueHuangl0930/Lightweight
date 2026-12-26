"""Class balancing and feature scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC


def undersample(
    X: pd.DataFrame, y: pd.Series, targets: dict[str, int], rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.Series]:
    """Randomly cap each class at its target. Classes without a target are dropped."""
    keep = []
    for label, target in targets.items():
        rows = np.flatnonzero(y.to_numpy() == label)
        if len(rows) == 0:
            raise ValueError(f"Class {label!r} is not in the data")
        keep.append(rng.choice(rows, size=min(target, len(rows)), replace=False))
    index = np.concatenate(keep)
    return X.iloc[index].reset_index(drop=True), y.iloc[index].reset_index(drop=True)


def smote(
    X: pd.DataFrame, y: pd.Series, targets: dict[str, int], seed: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Raise minority classes to their target. Categorical columns are never interpolated."""
    counts = y.value_counts()
    strategy = {c: t for c, t in targets.items() if c in counts and counts[c] < t}
    if not strategy:
        return X, y
    neighbours = min(5, min(counts[c] for c in strategy) - 1)
    categorical = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if categorical:
        sampler = SMOTENC(categorical, sampling_strategy=strategy, k_neighbors=neighbours,
                          random_state=seed)
    else:
        X = X.astype("float64")
        sampler = SMOTE(sampling_strategy=strategy, k_neighbors=neighbours, random_state=seed)
    return sampler.fit_resample(X, y)


class FeatureScaler:
    """One-hot encoding plus robust min-max scaling, fitted on known training rows only.

    The ICS ``measurement`` column has corrupted readings up to 1e38, also in normal traffic.
    Plain min-max would squash every genuine reading to one value, so the range comes from
    quantiles, and scaled values are clipped to ``[-margin, 1 + margin]``. A column whose
    quantiles coincide falls back to its full range, or to unit scale if it is constant.
    """

    def __init__(self, quantiles=(0.005, 0.995), margin: float = 1.0):
        self.quantiles = quantiles
        self.margin = margin

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.get_dummies(X, dtype=float).astype("float64")

    def fit(self, X: pd.DataFrame) -> FeatureScaler:
        encoded = self._encode(X)
        self.columns_ = encoded.columns
        values = encoded.to_numpy()
        low, high = np.quantile(values, self.quantiles, axis=0)
        flat = high <= low
        low = np.where(flat, values.min(axis=0), low)
        high = np.where(flat, values.max(axis=0), high)
        self.low_ = low
        self.span_ = np.where(high > low, high - low, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        values = self._encode(X).reindex(columns=self.columns_, fill_value=0.0).to_numpy()
        scaled = (values - self.low_) / self.span_
        return np.clip(scaled, -self.margin, 1 + self.margin).astype("float32")
