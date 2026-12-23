import pytest

from common.training import compute_class_weights


def test_weights_are_inverse_to_frequency():
    assert compute_class_weights([0, 0, 0, 1, 1, 2]) == pytest.approx([6 / 9, 1.0, 2.0])


def test_missing_class_counts_as_one_sample():
    assert compute_class_weights([0, 0, 1, 1]) == pytest.approx([4 / 6, 4 / 6, 4 / 3])
