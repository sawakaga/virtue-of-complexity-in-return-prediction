"""Tests for the train/test split container and its generators."""

import numpy as np
import pytest

from voc.splits import Splits, kfold_splits, rolling_splits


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


def test_folds_are_disjoint_and_cover_every_row_once():
    splits = kfold_splits(103, n_folds=5, n_train=40, fold_seed=1, seed=2)

    assert len(splits) == 5
    np.testing.assert_array_equal(np.sort(splits.test_rows), range(103))


def test_training_draw_stays_outside_its_test_fold():
    splits = kfold_splits(103, n_folds=5, n_train=40, fold_seed=1, seed=2)

    for train, test in zip(splits.train, splits.test, strict=True):
        assert len(np.unique(train)) == 40
        assert not np.intersect1d(train, test).size


def test_seed_changes_the_draw_but_not_the_folds():
    one, two = (kfold_splits(103, n_folds=5, n_train=40, fold_seed=1, seed=s) for s in (1, 2))

    np.testing.assert_array_equal(one.test_rows, two.test_rows)
    assert not np.array_equal(one.train, two.train)


def test_smaller_training_sets_are_nested_in_larger_ones():
    small, large = (kfold_splits(103, n_folds=5, n_train=n, fold_seed=1, seed=2) for n in (20, 60))

    for rows, more_rows in zip(small.train, large.train, strict=True):
        assert set(rows) <= set(more_rows)


def test_a_training_size_above_the_fold_is_refused():
    with pytest.raises(ValueError, match="cannot draw"):
        kfold_splits(100, n_folds=5, n_train=81, fold_seed=1, seed=1)
