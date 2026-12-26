import pytest
import torch

from openset_ids.update import build_update_set


@pytest.fixture
def history():
    return torch.arange(300.0)[:, None], torch.arange(300) % 3


def test_per_class_memory(history):
    X, y = build_update_set(*history, torch.zeros(500, 1), per_class=80)
    assert torch.bincount(y).tolist() == [80] * 4 and len(X) == 320


def test_ratio_memory_keeps_every_new_sample(history):
    _, y = build_update_set(*history, torch.zeros(40, 1), ratio=0.5)
    assert torch.bincount(y).tolist() == [50, 50, 50, 40]


def test_exactly_one_strategy(history):
    with pytest.raises(ValueError):
        build_update_set(*history, torch.zeros(1, 1))
