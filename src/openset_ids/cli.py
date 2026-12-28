"""Command line entry point: ``openset-ids {download,run,report}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import load_config
from .data import DATASETS
from .data.download import download


def _run(args) -> None:
    from .evaluation.plots import plot_openness
    from .experiments import EXPERIMENTS

    experiments = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    for dataset in args.dataset or list(DATASETS):
        cfg = load_config(dataset, args.config_dir, args.set)
        out = Path(args.output) / dataset
        out.mkdir(parents=True, exist_ok=True)
        for experiment in experiments:
            rows = []
            for seed in cfg.seeds:
                print(f"[{dataset}] {experiment} seed={seed} device={cfg.torch_device}")
                rows += [{"dataset": dataset, "seed": seed} | r
                         for r in EXPERIMENTS[experiment](cfg, seed, out)]
            if not rows:
                continue
            frame = pd.DataFrame(rows)
            frame.to_csv(out / f"{experiment}.csv", index=False)
            (out / f"{experiment}.config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
            if experiment == "openness":
                panels = {"f1": "F1-score", "tpr": "Recall", "precision": "Precision",
                          "accuracy": "Accuracy"}
                plot_openness(frame, panels, dataset, out / "figures" / "fig8_openness.png")
            print(frame.drop(columns=["seed", "dataset"])
                  .groupby([c for c in ("ratio", "new_data", "openness", "step", "method")
                            if c in frame], sort=False)
                  .mean(numeric_only=True).round(4).to_string())


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="openset-ids", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("download", help="download and verify the datasets")
    p.add_argument("--dataset", nargs="*", choices=list(DATASETS))
    p.add_argument("--root", default="data/raw")

    p = commands.add_parser("run", help="run an experiment")
    p.add_argument("experiment", choices=["all", "open-set", "openness", "update", "ablation",
                                          "incremental", "calibrate"])
    p.add_argument("--dataset", nargs="*", choices=list(DATASETS), help="default: all four")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. train.epochs=5 seeds=[0]")
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--output", default="results")

    p = commands.add_parser("report", help="compare results with the paper")
    p.add_argument("--output", default="results")

    args = parser.parse_args(argv)
    if args.command == "download":
        download(args.root, args.dataset)
    elif args.command == "run":
        _run(args)
    else:
        from .evaluation.report import write_report

        print(f"Wrote {write_report(Path(args.output))}")


if __name__ == "__main__":
    main()
