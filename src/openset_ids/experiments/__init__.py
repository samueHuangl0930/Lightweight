"""One module per experiment; each exposes ``run(cfg, seed, out) -> list[dict]``."""

from . import ablation, calibrate, incremental, open_set, openness, update

EXPERIMENTS = {
    "open-set": open_set.run,        # Tables III, IV; Fig. 4-7
    "openness": openness.run,        # Fig. 8
    "update": update.run,            # Tables II, V
    "ablation": ablation.run,        # Tables VI, VII
    "calibrate": calibrate.run,      # choice of the EVT rule, training data only
    "incremental": incremental.run,  # Fig. 1(d): several update rounds
}

__all__ = ["EXPERIMENTS"]
