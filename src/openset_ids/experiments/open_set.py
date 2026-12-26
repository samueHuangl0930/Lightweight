"""Tables III and IV, Figures 4 to 7: closed-set and open-set performance of all methods."""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..data import prepare_data
from ..evaluation import classification_metrics, open_set_metrics
from ..evaluation.plots import plot_confusion, plot_error_histogram, plot_roc
from ..training import seed_everything
from .common import BASELINES, fit_method, to_device


def run(cfg: Config, seed: int, out: Path) -> list[dict]:
    data = prepare_data(cfg.data, seed)
    X, y, X_test = to_device(cfg, data.X_train, data.y_train, data.X_test)
    known = data.y_test < data.n_known
    rows, scores = [], {}
    for method in ["Proposed", *BASELINES]:
        seed_everything(seed)
        detector = fit_method(method, cfg, X, y)
        pred = detector.predict(X_test)
        scores[method] = pred.scores
        closed = classification_metrics(data.y_test[known], pred.closed[known])
        rows.append(
            {"method": method}
            | {f"known_{k}": v for k, v in closed.items()}
            | open_set_metrics(data.y_test, pred, data.n_known)
        )
        if method == "Proposed" and seed == cfg.seeds[0]:
            names = [*data.class_names, "Unknown"]
            title, figures = cfg.data.name, out / "figures"
            plot_confusion(data.y_test, pred.closed, names, f"{title}: stage 1 only",
                           figures / "fig4_closed_confusion.png")
            plot_confusion(data.y_test, pred.labels, names, f"{title}: with stage 2",
                           figures / "fig6_open_confusion.png")
            plot_error_histogram(pred.scores, ~known, detector.rule.params_[-1]["threshold"],
                                 title, figures / "fig5_errors.png")
    if seed == cfg.seeds[0]:
        plot_roc(~known, scores, cfg.data.name, out / "figures" / "fig7_roc.png")
    return rows
