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
