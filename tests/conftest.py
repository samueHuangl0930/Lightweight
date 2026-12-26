import numpy as np
import pandas as pd
import pytest

from openset_ids.config import load_config

FAST = ["device=cpu", "train.epochs=60", "train.batch_size=128", "seeds=[0]",
        "baselines.evm_max_per_class=200", "update.samples_per_class=200"]


@pytest.fixture
def cfg():
    """Gas pipeline config with a toy class layout and very short training."""
    config = load_config("gas_pipeline", overrides=FAST)
    config.data.known = ["Normal", "DoS", "MSCI"]
    config.data.unknown = ["Recon", "NMRI"]
    config.data.class_counts = {"Normal": 400, "DoS": 400, "MSCI": 300, "Recon": 200, "NMRI": 200}
    return config


@pytest.fixture
def raw():
    """Well separated Gaussian classes; the unknown ones lie off the known subspace."""
    rng = np.random.default_rng(0)
    centres = {"Normal": 0, "DoS": 1, "MSCI": 2, "Recon": 4, "NMRI": 5}
    sizes = {"Normal": 900, "DoS": 500, "MSCI": 60, "Recon": 300, "NMRI": 300}
    parts, labels = [], []
    for name, axis in centres.items():
        block = rng.normal(0, 0.1, (sizes[name], 6))
        block[:, axis] += 3
        parts.append(block)
        labels += [name] * sizes[name]
    frame = pd.DataFrame(np.concatenate(parts), columns=[f"f{i}" for i in range(6)])
    return frame, pd.Series(labels)
