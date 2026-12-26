import numpy as np
import pytest
import torch
from scipy.stats import genpareto, weibull_min

from openset_ids.openset import EVTModel, FixedThreshold, fit_weibull
from openset_ids.openset.evt import mean_excess


def test_mean_excess_matches_definition():
    r = np.sort(np.random.default_rng(0).exponential(size=500))
    for u in (0.0, 0.7, 2.0):
        assert mean_excess(r, np.array([u]))[0] == pytest.approx((r[r > u] - u).mean())


def test_evt_recovers_a_known_tail(cfg):
    errors = genpareto.rvs(0.2, scale=2.0, size=50_000, random_state=0)
    params = EVTModel(cfg.evt).fit(errors).params_[-1]
    assert cfg.evt.tail_min <= params["tail"] <= cfg.evt.tail_max + 1e-9
    assert params["xi"] == pytest.approx(0.2, abs=0.08)


def test_gpd_quantile_meets_its_risk(cfg):
    cfg.evt.rule, cfg.evt.risk = "gpd_quantile", 0.005
    rng = np.random.default_rng(1)
    model = EVTModel(cfg.evt).fit(rng.exponential(size=50_000))
    fresh = rng.exponential(size=200_000)
    assert model.is_unknown(fresh).mean() == pytest.approx(0.005, rel=0.3)
    assert model.tail_probability(np.array([100.0]))[0] < 1e-3


def test_per_class_thresholds_differ(cfg):
    cfg.evt.per_class = True
    rng = np.random.default_rng(2)
    classes = np.repeat([0, 1], 5000)
    errors = rng.exponential(size=10_000) * np.where(classes == 0, 1, 100)
    model = EVTModel(cfg.evt).fit(errors, classes)
    assert model.is_unknown(np.array([50.0, 50.0]), np.array([0, 1])).tolist() == [True, False]


def test_fixed_threshold():
    rule = FixedThreshold(0.85).fit(np.array([1.0, 10.0]))
    assert rule.is_unknown(np.array([8.0, 9.0])).tolist() == [False, True]


def test_weibull_agrees_with_scipy():
    x = np.stack([weibull_min.rvs(c, scale=s, size=2000, random_state=0)
                  for c, s in ((0.8, 1.0), (3.0, 5.0))])
    shape, scale = fit_weibull(torch.tensor(x))
    for i in range(2):
        c, _, s = weibull_min.fit(x[i], floc=0)
        assert shape[i].item() == pytest.approx(c, rel=1e-3)
        assert scale[i].item() == pytest.approx(s, rel=1e-3)
