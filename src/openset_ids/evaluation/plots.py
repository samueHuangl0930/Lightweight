"""Figures 4 to 8 of the paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_curve  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# A method keeps its colour and marker in every figure.
METHOD_STYLE = {
    "Proposed": ("#257de0", "o"),
    "CVAE-EVT": ("#f47230", "s"),
    "OpenMax": ("#00b894", "^"),
    "EVM": ("#f2a600", "D"),
}
KNOWN, UNKNOWN = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]
)
plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID,
    "legend.frameon": False, "axes.titlesize": 10,
})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true, y_pred, names: list[str], title: str, path: Path) -> None:
    """Rows are true classes and sum to 1 (Fig. 4 and 6)."""
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(names)), normalize="true")
    fig, ax = plt.subplots(figsize=(0.62 * len(names) + 1.6, 0.55 * len(names) + 1.2))
    ax.imshow(matrix, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if value > 0.5 else INK)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set(xlabel="Predicted class", ylabel="True class")
    ax.set_title(title, loc="left")
    _save(fig, path)


def plot_error_histogram(errors, is_unknown, threshold: float, title: str, path: Path) -> None:
    """Fig. 5, on a log axis because the errors span several orders of magnitude."""
    errors = np.maximum(errors, 1e-6)
    bins = np.geomspace(errors.min(), errors.max() * 1.01, 50)
    fig, ax = plt.subplots(figsize=(5, 3))
    for mask, color, label in ((~is_unknown, KNOWN, "Known"), (is_unknown, UNKNOWN, "Unknown")):
        weights = np.full(mask.sum(), 1 / max(mask.sum(), 1))
        ax.hist(errors[mask], bins, weights=weights, color=color, alpha=0.6, label=label)
    ax.axvline(threshold, color=INK, lw=1, ls="--", label="Threshold u")
    ax.set_xscale("log")
    ax.set(xlabel="Reconstruction error", ylabel="Share of samples")
    ax.set_title(title, loc="left")
    ax.grid(axis="y")
    ax.legend()
    _save(fig, path)


def plot_roc(truth, scores: dict[str, np.ndarray], title: str, path: Path) -> None:
    """Fig. 7."""
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    for method, score in scores.items():
        fpr, tpr, _ = roc_curve(truth, score)
        ax.plot(fpr, tpr, lw=2, color=METHOD_STYLE[method][0], label=method)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax.set(xlabel="FPR of known data", ylabel="TPR of unknown attacks")
    ax.set_title(title, loc="left")
    ax.grid()
    ax.legend(loc="lower right")
    _save(fig, path)


def plot_openness(frame, metrics: dict[str, str], title: str, path: Path) -> None:
    """Fig. 8: one panel per metric, mean over seeds."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.1 * len(metrics), 3), sharex=True)
    for ax, (column, label) in zip(axes, metrics.items(), strict=True):
        means = frame.groupby(["method", "openness"])[column].mean()
        for method, (color, marker) in METHOD_STYLE.items():
            line = means[method]
            ax.plot(line.index * 100, line.values, color=color, marker=marker, lw=2, ms=6,
                    markeredgecolor="white", label=method)
        ax.set(xlabel="Openness (%)", ylim=(0, 1.02))
        ax.set_title(label, loc="left")
        ax.grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="lower center", bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, path)
