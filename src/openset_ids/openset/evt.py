"""Extreme value theory model of the reconstruction errors (Section III-C).

The error tail of the known classes is modelled as a generalised Pareto distribution (GPD)
above a threshold ``u``, and ``u`` is picked with the mean excess function (MEF): the mean
excess of a GPD is linear in the threshold, so ``u`` is the lowest point above which the mean
excess plot is a straight line.

Eq. (12) prints the GPD with exponent ``1/xi`` and ``e^{r/omega}``. Neither is a distribution
function; the standard forms with ``-1/xi`` and ``e^{-r/omega}`` are used (scipy).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import genpareto

from ..config import EVTConfig


def mean_excess(sorted_errors: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Eq. (13): ``M(u) = E[r - u | r > u]`` for each threshold below the maximum."""
    start = np.searchsorted(sorted_errors, thresholds, side="right")
    suffix = np.append(np.cumsum(sorted_errors[::-1])[::-1], 0.0)
    count = len(sorted_errors) - start
    return suffix[start] / np.maximum(count, 1) - thresholds


def select_threshold(
    errors: np.ndarray, tail_min: float, tail_max: float, min_r2: float, n_grid: int = 60
) -> float:
    """Largest tail whose mean excess plot is linear; the most linear one if none qualifies."""
    r = np.sort(np.asarray(errors, dtype="float64"))
    best_r2, best_u = -np.inf, float(np.quantile(r, 1 - tail_min))
    for fraction in np.linspace(tail_max, tail_min, n_grid):
        u = float(np.quantile(r, 1 - fraction))
        # The last few points of the plot average a handful of samples and are mostly noise.
        points = np.unique(np.quantile(r, np.linspace(1 - fraction, 1 - fraction * 0.1, 40)))
        if len(points) < 5:
            continue
        excess = mean_excess(r, points)
        if np.ptp(excess) < 1e-12:  # constant mean excess: exponential tail, exactly linear
            return u
        r2 = np.corrcoef(points, excess)[0, 1] ** 2
        if r2 >= min_r2:
            return u
        if r2 > best_r2:
            best_r2, best_u = r2, u
    return best_u


class EVTModel:
    """GPD tail model with one global threshold or one per predicted class."""

    MIN_CLASS_SAMPLES = 100

    def __init__(self, cfg: EVTConfig):
        if cfg.rule not in ("mef_threshold", "gpd_quantile"):
            raise ValueError(f"Unknown EVT rule: {cfg.rule}")
        self.cfg = cfg
        self.params_: dict[int, dict[str, float]] = {}

    def fit(self, errors: np.ndarray, classes: np.ndarray | None = None) -> EVTModel:
        self.params_ = {-1: self._fit_tail(errors)}  # -1 is the global model
        if self.cfg.per_class and classes is not None:
            for c in np.unique(classes):
                subset = errors[classes == c]
                if len(subset) >= self.MIN_CLASS_SAMPLES:
                    self.params_[int(c)] = self._fit_tail(subset)
        return self

    def _fit_tail(self, errors: np.ndarray) -> dict[str, float]:
        cfg = self.cfg
        errors = np.asarray(errors, dtype="float64")
        u = select_threshold(errors, cfg.tail_min, cfg.tail_max, cfg.min_r2)
        excess = errors[errors > u] - u
        if len(excess) < 2:
            return {"u": u, "xi": 0.0, "omega": 1e-12, "tail": 0.0, "threshold": u}
        unit = excess.mean()  # normalise so that the optimiser starts at the right scale
        xi, _, omega = genpareto.fit(excess / unit, floc=0)
        omega *= unit
        tail = len(excess) / len(errors)
        threshold = u
        if cfg.rule == "gpd_quantile" and tail > cfg.risk:
            threshold = u + float(genpareto.isf(cfg.risk / tail, xi, scale=omega))
        return {"u": u, "xi": float(xi), "omega": float(omega), "tail": tail,
                "threshold": threshold}

    def _lookup(self, key: str, n: int, classes: np.ndarray | None) -> np.ndarray:
        out = np.full(n, self.params_[-1][key])
        if classes is not None:
            for c, params in self.params_.items():
                out[classes == c] = params[key]
        return out

    def is_unknown(self, errors: np.ndarray, classes: np.ndarray | None = None) -> np.ndarray:
        """Algorithm 1, lines 15-19."""
        return errors >= self._lookup("threshold", len(errors), classes)

    def tail_probability(self, errors, classes=None) -> np.ndarray:
        """P(a known sample has an error above ``r``) for errors beyond ``u``, else 1."""
        u, xi, omega, tail = (
            self._lookup(k, len(errors), classes) for k in ("u", "xi", "omega", "tail")
        )
        return np.where(errors > u, tail * genpareto.sf(errors - u, xi, scale=omega), 1.0)


class FixedThreshold:
    """The "w/o EVT" ablation: unknown if the error exceeds 85% of the largest training error."""

    def __init__(self, fraction: float = 0.85):
        self.fraction = fraction

    def fit(self, errors: np.ndarray, classes=None) -> FixedThreshold:
        self.threshold_ = self.fraction * float(np.max(errors))
        return self

    def is_unknown(self, errors: np.ndarray, classes=None) -> np.ndarray:
        return errors >= self.threshold_
