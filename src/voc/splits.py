"""Train/test splits: the only thing that differs between experiment designs.

The solver takes "train on these rows, predict those rows" and nothing else.
KMZ's monthly rolling window is one generator of such splits; cross-validation
folds are another. All training sets in one `Splits` have the same size, which
is what lets the solver factorize many of them in a single batch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Splits:
    """S train/test pairs over the rows of one sample.

    train: [S, N] row indices; every split trains on exactly N rows.
    test: S index arrays, one per split; their lengths may differ.
    """

    train: np.ndarray
    test: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        if self.train.ndim != 2 or self.train.shape[1] < 2:
            raise ValueError("train must be [S, N] with N >= 2 (needed for a ddof=1 std)")
        if len(self.test) != len(self.train):
            raise ValueError("need one test index array per training set")
        if len(self.test) == 0 or any(rows.ndim != 1 or len(rows) == 0 for rows in self.test):
            raise ValueError("every split needs a non-empty 1-D test index array")

    def __len__(self) -> int:
        return len(self.train)

    @property
    def train_size(self) -> int:
        return self.train.shape[1]

    @property
    def test_rows(self) -> np.ndarray:
        """Test rows of all splits, concatenated in split order."""
        return np.concatenate(self.test)

    @property
    def test_split(self) -> np.ndarray:
        """Split number of each entry of `test_rows`."""
        return np.repeat(np.arange(len(self)), [len(rows) for rows in self.test])


def rolling_splits(n_rows: int, window: int) -> Splits:
    """KMZ's rolling window: split k trains on rows [k, k+window), tests on k+window."""
    n_splits = n_rows - window
    if n_splits < 1:
        raise ValueError("sample shorter than training window")
    starts = np.arange(n_splits)
    return Splits(
        train=starts[:, None] + np.arange(window),
        test=tuple((starts + window)[:, None]),
    )


def kfold_splits(n_rows: int, *, n_folds: int, n_train: int, fold_seed: int, seed: int) -> Splits:
    """Random folds, each predicted from `n_train` rows drawn from the other folds.

    `fold_seed` fixes the folds; `seed` draws the training rows. Keeping the
    folds fixed lets every model and every training size be scored on the
    same test sets. The draws are nested: a smaller n_train takes a subset.
    """
    shuffled = np.random.default_rng(fold_seed).permutation(n_rows)
    folds = [np.sort(fold) for fold in np.array_split(shuffled, n_folds)]
    rng = np.random.default_rng([fold_seed, seed])
    train = [
        _draw(np.setdiff1d(shuffled, fold, assume_unique=True), n_train, rng) for fold in folds
    ]
    return Splits(train=np.array(train), test=tuple(folds))


def out_of_time_split(
    train_known_at: np.ndarray, test_starts_at: np.ndarray, *, cutoff: int, n_train: int, seed: int
) -> Splits:
    """One split at a date: train on what was known before it, test on what starts after.

    `train_known_at` is when a row's target becomes known (resolution month),
    `test_starts_at` when its prediction is made (default month). Rows that
    start before the cutoff and end after it are in neither set.
    """
    candidates = np.flatnonzero(train_known_at < cutoff)
    test = np.flatnonzero(test_starts_at >= cutoff)
    if len(test) == 0:
        raise ValueError(f"no row starts at or after {cutoff}")
    train = _draw(candidates, n_train, np.random.default_rng([cutoff, seed]))
    return Splits(train=train[None, :], test=(test,))


def _draw(rows: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    if size > len(rows):
        raise ValueError(f"cannot draw {size} training rows from {len(rows)}")
    return rng.permutation(rows)[:size]
