import pytest

from openset_ids.config import load_config
from openset_ids.data import DATASETS

PAPER_TOTALS = {"nsl_kdd": 29000, "gas_pipeline": 50205, "cicids2017": 37126,
                "water_storage_tank": 57000}


@pytest.mark.parametrize("name", DATASETS)
def test_dataset_configs_match_the_paper(name):
    cfg = load_config(name)
    assert sum(cfg.data.class_counts.values()) == PAPER_TOTALS[name]
    assert set(cfg.data.known + cfg.data.unknown) == set(cfg.data.class_counts)


def test_overrides_and_typos():
    cfg = load_config("nsl_kdd", overrides=["train.epochs=3", "seeds=[7]"])
    assert cfg.train.epochs == 3 and cfg.seeds == [7]
    with pytest.raises(ValueError, match="train.epoch"):
        load_config("nsl_kdd", overrides=["train.epoch=3"])
