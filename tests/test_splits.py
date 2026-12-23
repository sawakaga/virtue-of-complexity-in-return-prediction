"""Tests for the train/test split container and the rolling generator."""

import numpy as np
import pytest

from voc.splits import Splits, rolling_splits


def test_rolling_splits_reproduce_the_original_window_indices():
    # The original solver trained window k on rows k..k+T-1 and predicted row k+T.
    n, window = 40, 12
    splits = rolling_splits(n, window)

    assert len(splits) == n - window
    assert splits.train_size == window
    for k in range(n - window):
        np.testing.assert_array_equal(splits.train[k], range(k, k + window))
        np.testing.assert_array_equal(splits.test[k], [k + window])
    np.testing.assert_array_equal(splits.test_rows, range(window, n))


def test_rolling_splits_reject_a_sample_without_a_test_row():
    with pytest.raises(ValueError, match="shorter"):
        rolling_splits(12, 12)


def test_test_rows_and_split_numbers_line_up_for_unequal_test_sizes():
    splits = Splits(train=np.array([[0, 1], [2, 3]]), test=(np.array([4, 5, 6]), np.array([7])))

    np.testing.assert_array_equal(splits.test_rows, [4, 5, 6, 7])
    np.testing.assert_array_equal(splits.test_split, [0, 0, 0, 1])


@pytest.mark.parametrize(
    ("train", "test"),
    [
        (np.array([[0], [1]]), (np.array([2]), np.array([3]))),  # one training row
        (np.array([[0, 1]]), ()),  # no test array
        (np.array([[0, 1]]), (np.array([], dtype=int),)),  # empty test array
    ],
)
def test_malformed_splits_are_rejected(train, test):
    with pytest.raises(ValueError):
        Splits(train=train, test=test)
