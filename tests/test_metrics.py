import numpy as np
import pytest

from openset_ids.evaluation import open_set_metrics, openness
from openset_ids.openset import Prediction


def test_open_set_metrics():
    truth = np.array([0, 1, 2, 2, 0])  # 2 = unknown
    labels = np.array([0, 2, 2, 0, 0])
    m = open_set_metrics(truth, Prediction(labels, labels, np.array([0, 2, 3, 1, 0.5])), 2)
    assert m["tpr"] == 0.5 and m["fpr"] == pytest.approx(1 / 3)
    assert m["precision"] == 0.5 and m["accuracy"] == 0.6
    assert m["auc"] == pytest.approx(5 / 6)
    assert m["tpr_at_5fpr"] == 0.5


def test_openness_reproduces_the_axis_of_fig8():
    values = [100 * openness(8 - k, 8, 8 - k) for k in range(1, 6)]
    assert values == pytest.approx([3.4, 7.4, 12.3, 18.4, 26.1], abs=0.1)


def test_multiclass_auc_follows_table4():
    truth, labels = np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 1, 2, 0])
    m = open_set_metrics(truth, Prediction(labels, labels, labels.astype(float)), 2)
    assert m["multi_recall"] == pytest.approx(2 / 3)
    assert m["multi_fpr"] == pytest.approx((1 / 4 + 1 / 4 + 0) / 3)
    assert m["multi_auc"] == pytest.approx((2 / 3 + 1 - 1 / 6) / 2)
