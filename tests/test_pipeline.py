"""End to end on synthetic data: the experiments must run and separate easy classes."""

import pytest

from openset_ids import experiments
from openset_ids.data.splits import make_split


@pytest.fixture(autouse=True)
def toy_data(monkeypatch, raw):
    def prepare(data_cfg, seed):
        return make_split(*raw, data_cfg, seed)

    for name in ("open_set", "update", "ablation", "incremental"):
        monkeypatch.setattr(getattr(experiments, name), "prepare_data", prepare)
    monkeypatch.setattr(experiments.openness, "load_raw", lambda *_: raw)


def test_open_set(cfg, tmp_path):
    rows = {r["method"]: r for r in experiments.open_set.run(cfg, 0, tmp_path)}
    assert set(rows) == {"Proposed", "CVAE-EVT", "OpenMax", "EVM"}
    assert all(r["known_accuracy"] > 0.95 for r in rows.values())
    assert rows["Proposed"]["auc"] > 0.95
    assert len(list((tmp_path / "figures").glob("*.png"))) == 4


def test_openness(cfg, tmp_path):
    cfg.openness_unknown_orders = ["Recon", "NMRI"]
    assert len(experiments.openness.run(cfg, 0, tmp_path)) == 8


def test_update(cfg, tmp_path):
    rows = experiments.update.run(cfg, 0, tmp_path)
    assert len(rows) == 12
    proposed = next(r for r in rows if r["method"] == "Proposed" and r["ratio"] == 1.0)
    assert proposed["new_class_recall"] > 0.8 and proposed["known_accuracy"] > 0.9


def test_ablation(cfg, tmp_path):
    rows = {r["method"]: r for r in experiments.ablation.run(cfg, 0, tmp_path)}
    assert set(rows) == {"w/o EVT", "Full (EVT)", "w/o KD", "Full (KD)"}


def test_incremental(cfg, tmp_path):
    rows = experiments.incremental.run(cfg, 0, tmp_path)
    assert [r["n_classes"] for r in rows] == [3, 4, 5]
    assert rows[-1]["learned_accuracy"] > 0.8 and rows[-1]["original_accuracy"] > 0.9
