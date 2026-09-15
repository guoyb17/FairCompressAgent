import numpy as np
import pytest

from faircompressagent.metrics import calculate_metrics


def test_unequal_groups_missing_class_and_unknown():
    # Group 0: [[1,1,0], [0,2,0], [0,0,0]] -> P=(1+2/3+0)/3 = 5/9.
    # Group 1: [[1,0,0], [1,0,0], [0,0,0]] -> P=(1/2+0+0)/3 = 1/6.
    # Unknown group's correctly predicted class 2 contributes only to overall.
    metrics = calculate_metrics([0, 0, 1, 1, 0, 1, 2], [0, 1, 1, 1, 0, 0, 2], [0, 0, 0, 0, 1, 1, -1], 3)
    assert metrics["groups"]["0"]["macro_precision"] == pytest.approx(5 / 9)
    assert metrics["groups"]["1"]["macro_precision"] == pytest.approx(1 / 6)
    assert metrics["p_avg"] == pytest.approx(13 / 36)
    assert metrics["p_avg"] != pytest.approx((4 * 5 / 9 + 2 * 1 / 6) / 6)
    assert metrics["eopp1"] == pytest.approx(0.75)  # mean(|1/2-1|, |1-0|)
    assert metrics["eopp1_class_ids"] == [0, 1]
    assert metrics["unknown_group_samples"] == 1
    assert metrics["overall"]["accuracy"] == pytest.approx(5 / 7)
    assert metrics["overall"]["confusion_matrix"] == [[2, 1, 0], [1, 2, 0], [0, 0, 1]]
    assert metrics["groups"]["0"]["macro_recall"] == pytest.approx(0.5)
    assert metrics["groups"]["0"]["macro_f1"] == pytest.approx((2 / 3 + 4 / 5) / 3)


def test_fairness_uses_only_common_true_support():
    metrics = calculate_metrics([0, 1, 0, 2], [0, 1, 1, 2], [0, 0, 1, 1], 3)
    assert metrics["eopp1_class_ids"] == [0]
    assert metrics["eopp1"] == 1


def test_disjoint_support_is_unavailable():
    metrics = calculate_metrics([0, 1], [0, 1], [0, 1], 3)
    assert metrics["eopp1"] is None
    assert metrics["eopp1_class_ids"] == []
    assert metrics["p_avg"] == pytest.approx(1 / 3)


def test_missing_group_is_unavailable():
    metrics = calculate_metrics([0, 1], [0, 1], [0, -1], 3)
    assert metrics["p_avg"] is None
    assert metrics["eopp1"] is None
    assert metrics["groups"]["1"]["macro_precision"] is None
    assert metrics["overall"]["accuracy"] == 1


def test_compact_labels_do_not_overflow():
    metrics = calculate_metrics(
        np.array([113, 113], dtype=np.uint8), np.array([113, 113], dtype=np.uint8),
        np.array([0, 1], dtype=np.uint8), 114,
    )
    assert metrics["p_avg"] == pytest.approx(1 / 114)
    assert metrics["eopp1"] == 0


@pytest.mark.parametrize("target,pred,group", [
    ([0], [0, 1], [0]), ([0.0], [0], [0]), ([3], [0], [0]),
    ([-1], [0], [0]), ([0], [0], [2]), ([], [], []),
])
def test_invalid_metric_inputs_fail(target, pred, group):
    with pytest.raises(ValueError):
        calculate_metrics(target, pred, group, 3)
