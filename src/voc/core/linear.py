"""Ridge on the raw predictors: the linear benchmark next to the RFF model."""

from __future__ import annotations

import numpy as np

from voc.splits import Splits


def fit_linear_splits(
    x: np.ndarray, y: np.ndarray, splits: Splits, *, lambdas: list[float], intercept: bool
) -> np.ndarray:
    """Forecasts [test rows, nL], in the order of `splits.test_rows`.

    Same conventions as the RFF solver: predictors are divided by their
    training std, the penalty is lambda * N, and the intercept is not
    penalized. A predictor that is constant within a training window (the
    bill rate when it was pegged) carries no slope there and is set to zero.
    """
    n_train, n_inputs = splits.train_size, x.shape[1]
    forecasts = []
    for train, test in zip(splits.train, splits.test, strict=True):
        x_train, y_train = x[train], y[train]
        x_mean, y_mean = x_train.mean(axis=0), y_train.mean()
        std = x_train.std(axis=0, ddof=1)
        varies = std > 1e-12 * np.abs(x_mean)
        scale = np.divide(1.0, std, out=np.zeros(n_inputs), where=varies)
        if not intercept:
            x_mean, y_mean = np.zeros(n_inputs), 0.0

        z_train, z_test = (x_train - x_mean) * scale, (x[test] - x_mean) * scale
        penalties = np.multiply.outer(np.asarray(lambdas) * n_train, np.eye(n_inputs))
        slopes = np.linalg.solve(
            z_train.T @ z_train + penalties,  # [nL, d, d]
            (z_train.T @ (y_train - y_mean))[:, None],
        )[..., 0]
        forecasts.append(z_test @ slopes.T + y_mean)
    return np.concatenate(forecasts)
