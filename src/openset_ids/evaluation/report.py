"""Collect the result CSVs into one Markdown report next to the paper's numbers."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import pandas as pd
import yaml


def _reference() -> dict:
    text = (files(__package__) / "paper_reference.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


def _load(root: Path, experiment: str) -> pd.DataFrame | None:
    frames = [pd.read_csv(p) for p in sorted(root.glob(f"*/{experiment}.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else None


def _cell(values: pd.Series, digits: int, paper: float | None = None) -> str:
    text = f"{values.mean():.{digits}f}"
    if len(values) > 1:
        text += f" ± {values.std():.{digits}f}"
    return text if paper is None else f"{text} ({paper:.{digits}f})"


def _table(frame, keys, columns, reference=None, digits=None) -> list[str]:
    """``columns`` maps CSV column -> header; ``reference(*key)`` gives the paper's values."""
    lines = ["| " + " | ".join([*keys, *columns.values()]) + " |",
             "|" + "---|" * (len(keys) + len(columns))]
    for key, group in frame.groupby(list(keys), sort=False):
        paper = reference(*key) if reference else None
        cells = [
            _cell(group[c].dropna(), (digits or {}).get(c, 4), paper[i] if paper else None)
            if group[c].notna().any() else "-"
            for i, c in enumerate(columns)
        ]
        lines.append("| " + " | ".join([*map(str, key), *cells]) + " |")
    return [*lines, ""]


def write_report(root: Path) -> Path:
    ref = _reference()
    out = ["# Results", "", "Mean ± standard deviation over seeds; the paper's value is in "
           "parentheses.", ""]

    frame = _load(root, "open-set")
    if frame is not None:
        out += ["## Known attack classification (Table III)", ""]
        out += _table(frame, ["dataset", "method"],
                      {"known_accuracy": "Accuracy", "known_precision": "Precision",
                       "known_recall": "Recall", "known_f1": "F1"},
                      lambda d, m: ref["table3"][d][m])
        out += ["## Unknown attack recognition (Table IV)", "",
                "One-vs-rest averages over the n+1 classes, the definition Table IV follows "
                "(docs/REPRODUCTION_NOTES.md). TPR is not the detection rate of unknown "
                "attacks; that is listed further below.", ""]
        out += _table(frame, ["dataset", "method"],
                      {"multi_accuracy": "Accuracy", "multi_f1": "F1", "multi_recall": "TPR",
                       "multi_fpr": "FPR", "multi_auc": "AUC"},
                      lambda d, m: ref["table4"][d][m])
        out += ["Binary metrics, unknown vs. known, as defined by Eq. (17)-(21); the paper "
                "does not report them:", ""]
        out += _table(frame, ["dataset", "method"],
                      {"accuracy": "Accuracy", "precision": "Precision", "f1": "F1",
                       "tpr": "TPR", "fpr": "FPR", "auc": "AUC", "tpr_at_5fpr": "TPR at 5% FPR"})
        out += ["Share of unknown attacks identified by the proposed method (Fig. 6):", ""]
        out += _table(frame[frame.method == "Proposed"], ["dataset", "method"],
                      {"tpr": "Identified"}, lambda d, m: [ref["fig6_unknown_recall"][d]])

    frame = _load(root, "update")
    if frame is not None:
        digits = {"seconds": 1, "peak_mb": 1, "parameters": 0}
        main = frame[frame.new_data == "detected"]
        columns = {"seconds": "Time (s)", "peak_mb": "Peak MB", "accuracy": "Accuracy",
                   "f1": "F1", "new_class_recall": "New class recall",
                   "known_accuracy": "Known accuracy", "parameters": "Trained values"}

        def paper_update(d, m):
            return [*ref["update_100"][d][m], None, None, None]

        out += ["## Model update, 100% sampling (Tables II and V)", "",
                "Times and memory come from different hardware and a different memory "
                "definition; compare ratios between methods only.", ""]
        out += _table(main[main.ratio == 1.0], ["dataset", "method"], columns, paper_update,
                      digits)
        out += ["## Model update, 50% sampling (Table V)", ""]
        out += _table(main[main.ratio == 0.5], ["dataset", "method"], columns, None, digits)
        out += ["## Upper bound: every unknown attack of the stream is used", ""]
        out += _table(frame[frame.new_data == "all"], ["dataset", "method"], columns, None,
                      digits)

    frame = _load(root, "ablation")
    if frame is not None:
        out += ["## Ablation (Tables VI and VII)", ""]
        out += _table(frame, ["dataset", "method"],
                      {"tpr": "Unknown recall", "f1": "Unknown F1", "fpr": "FPR",
                       "update_seconds": "Update (s)", "total_seconds": "Total (s)",
                       "update_peak_mb": "Update peak MB"}, None,
                      {"update_seconds": 1, "total_seconds": 1, "update_peak_mb": 1})

    frame = _load(root, "openness")
    if frame is not None:
        out += ["## Openness (Fig. 8)", ""]
        out += _table(frame, ["dataset", "openness", "method"],
                      {"f1": "F1", "tpr": "Recall", "precision": "Precision",
                       "accuracy": "Accuracy", "auc": "AUC"})

    frame = _load(root, "incremental")
    if frame is not None:
        out += ["## Successive updates (Fig. 1d)", ""]
        out += _table(frame, ["dataset", "step", "arrived"],
                      {"n_new": "New samples", "original_accuracy": "Original classes",
                       "learned_accuracy": "Learned attacks",
                       "false_unknown_rate": "False unknown rate",
                       "remaining_unknown_tpr": "TPR of attacks still unknown"}, None,
                      {"n_new": 0})

    path = root / "REPORT.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path
