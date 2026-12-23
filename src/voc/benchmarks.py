"""Standard LGD models behind one interface: fit(x, y), then predict(x).

`x` is standardized on the training loans and has no gaps, `y` is LGD clipped
to [0, 1]. Hyperparameters are chosen by 5-fold cross-validation inside the
training loans, so the test loans never influence a model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, Self

import numpy as np
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
from statsmodels.othermod.betareg import BetaModel

from voc.core.rff import draw_weights
from voc.core.solver import fit_splits
from voc.splits import Splits, kfold_splits

TUNING_FOLDS = 5


class Model(Protocol):
    """What every benchmark can do."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self: ...

    def predict(self, x: np.ndarray) -> np.ndarray: ...


class HistoricalMean:
    """The training mean for every loan; its R2 is 0 by definition."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:  # noqa: ARG002
        self.mean = y.mean()
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.mean)


class OLS:
    """Linear regression with intercept; collinear features share their weight."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        self.coef, *_ = np.linalg.lstsq(sm.add_constant(x, has_constant="add"), y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return sm.add_constant(x, has_constant="add") @ self.coef


class FractionalLogit:
    """E[LGD] = logistic(a + b'x) by quasi-likelihood (Papke and Wooldridge, 1996).

    Zeros and ones need no adjustment.
    """

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        self.basis = _FullRankBasis(x)
        self.result = sm.GLM(y, self.basis.transform(x), family=sm.families.Binomial()).fit()
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.result.predict(self.basis.transform(x))


class BetaRegression:
    """Beta-distributed LGD with a logit mean and constant precision.

    The beta density excludes 0 and 1, so y is squeezed to
    (y (n - 1) + 0.5) / n (Smithson and Verkuilen, 2006).
    """

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        self.basis = _FullRankBasis(x)
        squeezed = (y * (len(y) - 1) + 0.5) / len(y)
        self.result = BetaModel(squeezed, self.basis.transform(x)).fit(disp=0, maxiter=1000)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.result.predict(self.basis.transform(x))


@dataclass
class RFFRidge:
    """The thesis model at fixed P, with lambda chosen like the other models' settings."""

    p: int
    lambdas: tuple[float, ...]
    bandwidth: float
    seed: int
    solver: dict = field(default_factory=dict)  # device, dtype and chunk sizes

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        self.x, self.y = x, y
        n = len(y)
        n_train = n - math.ceil(n / TUNING_FOLDS)
        inner = kfold_splits(
            n, n_folds=TUNING_FOLDS, n_train=n_train, fold_seed=self.seed, seed=self.seed
        )
        forecasts = self._forecast(x, y, inner, list(self.lambdas))
        errors = np.mean((forecasts - y[inner.test_rows, None]) ** 2, axis=0)
        self.best_lambda = self.lambdas[int(np.argmin(errors))]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        n, n_test = len(self.y), len(x)
        split = Splits(train=np.arange(n)[None, :], test=(n + np.arange(n_test),))
        rows = np.concatenate([self.x, x])
        y = np.concatenate([self.y, np.zeros(n_test)])  # test targets are never read
        return self._forecast(rows, y, split, [self.best_lambda])[:, 0]

    def _forecast(
        self, x: np.ndarray, y: np.ndarray, splits: Splits, lambdas: list[float]
    ) -> np.ndarray:
        """[test rows, lambdas]"""
        n_features = x.shape[1]
        fit = fit_splits(
            x,
            y,
            splits,
            p_grid=[self.p],
            lambdas=lambdas,
            weights=draw_weights(seed=self.seed, n_inputs=n_features, max_half=self.p // 2),
            gamma=self.bandwidth / math.sqrt(n_features),
            intercept=True,
            **self.solver,
        )
        return fit.yprd[:, 0, :]


def random_forest(seed: int) -> GridSearchCV:
    return _tuned(
        RandomForestRegressor(n_estimators=200, random_state=seed),
        {"min_samples_leaf": [5, 20], "max_features": ["sqrt", 0.33]},
        seed,
    )


def gradient_boosting(seed: int) -> GridSearchCV:
    return _tuned(
        HistGradientBoostingRegressor(max_iter=200, early_stopping=False, random_state=seed),
        {"learning_rate": [0.02, 0.1], "max_leaf_nodes": [4, 15]},
        seed,
    )


def _tuned(estimator, grid: dict[str, list], seed: int) -> GridSearchCV:
    folds = KFold(TUNING_FOLDS, shuffle=True, random_state=seed)
    return GridSearchCV(estimator, grid, cv=folds, scoring="neg_mean_squared_error")


class _FullRankBasis:
    """Intercept plus uncorrelated, unit-variance combinations of the features.

    Dummies of a small training sample are often constant or collinear, which
    breaks likelihood fits. Dropping the empty directions leaves the model
    unchanged.
    """

    def __init__(self, x: np.ndarray) -> None:
        self.mean = x.mean(axis=0)
        _, size, directions = np.linalg.svd(x - self.mean, full_matrices=False)
        keep = size > 1e-8 * size.max()
        self.rotation = directions[keep].T / size[keep] * math.sqrt(len(x))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(x)), (x - self.mean) @ self.rotation])
