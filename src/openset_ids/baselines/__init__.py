"""Comparison methods. All share ``fit(X, y)`` and ``predict(X) -> Prediction``."""

from .cvae_evt import CVAEEVT
from .evm import EVM
from .openmax import OpenMax

__all__ = ["CVAEEVT", "EVM", "OpenMax"]
