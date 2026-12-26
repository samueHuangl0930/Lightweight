import numpy as np
import pandas as pd
import pytest

from openset_ids.data.preprocessing import FeatureScaler, smote
from openset_ids.data.splits import make_split


@pytest.mark.parametrize("before", [True, False])
def test_split_keeps_unknown_attacks_out_of_training(raw, cfg, before):
    cfg.data.resample_before_split = before
    data = make_split(*raw, cfg.data, seed=0)
    assert set(np.unique(data.y_train)) == {0, 1, 2}
    assert set(np.unique(data.y_test)) == {0, 1, 2, 3}
    assert set(data.stream_names) == {"Recon", "NMRI"}
    assert (data.y_train == 2).sum() == 210  # MSCI raised by SMOTE to 70% of 300


def test_strict_protocol_never_synthesises_test_rows(raw, cfg):
    cfg.data.resample_before_split = False
    data = make_split(*raw, cfg.data, seed=0)
    assert (data.test_names == "MSCI").sum() == 18  # 30% of the 60 real rows


def test_scaler_survives_corrupted_readings():
    rng = np.random.default_rng(0)
    values = rng.uniform(0, 20, 2000)
    values[:3] = [1e38, -1e38, 1e30]
    scaled = FeatureScaler().fit(pd.DataFrame({"m": values})).transform(
        pd.DataFrame({"m": values}))
    assert np.isfinite(scaled).all() and scaled.min() >= -1 and scaled.max() <= 2
    assert scaled[3:].std() > 0.2  # genuine readings keep their resolution


def test_scaler_handles_unseen_categories_and_constants():
    train = pd.DataFrame({"p": ["tcp", "udp"], "c": [5.0, 5.0]})
    test = pd.DataFrame({"p": ["icmp"], "c": [9.0]})
    scaled = FeatureScaler().fit(train).transform(test)
    assert scaled.shape == (1, 3) and np.isfinite(scaled).all()


def test_smote_does_not_interpolate_categories():
    X = pd.DataFrame({"n": np.arange(60.0), "p": ["a", "b"] * 30})
    y = pd.Series(["big"] * 50 + ["small"] * 10)
    X2, y2 = smote(X, y, {"big": 50, "small": 40}, seed=0)
    assert (y2 == "small").sum() == 40 and set(X2["p"]) == {"a", "b"}
