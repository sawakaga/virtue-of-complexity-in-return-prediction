"""Tests for the linear ridge benchmark on raw predictors."""

import numpy as np
import pytest
import statsmodels.api as sm

from voc.core.linear import fit_linear_splits
from voc.preprocess import prepare_dataset
from voc.reports.intercept import linear_metrics
from voc.splits import rolling_splits

RNG = np.random.default_rng(8)


def test_with_intercept_and_tiny_lambda_equals_ols():
    x, y = RNG.normal(size=(40, 3)), 2.0 + RNG.normal(size=40)
    window = 20
    forecasts = fit_linear_splits(x, y, rolling_splits(40, window), lambdas=[1e-12], intercept=True)

    design = sm.add_constant(x)
    for k in range(40 - window):
        ols = sm.OLS(y[k : k + window], design[k : k + window]).fit()
        expected = ols.predict(design[[k + window]])[0]
        np.testing.assert_allclose(forecasts[k, 0], expected, rtol=1e-8)


def test_heavy_shrinkage_leaves_only_the_training_mean_or_zero():
    x, y = RNG.normal(size=(30, 3)), 2.0 + RNG.normal(size=30)
    splits = rolling_splits(30, 10)
    training_means = y[splits.train].mean(axis=1)

    centered = fit_linear_splits(x, y, splits, lambdas=[1e12], intercept=True)
    plain = fit_linear_splits(x, y, splits, lambdas=[1e12], intercept=False)

    np.testing.assert_allclose(centered[:, 0], training_means, rtol=1e-6)
    np.testing.assert_allclose(plain, 0.0, atol=1e-6)


def test_predictor_constant_in_a_window_is_ignored():
    x, y = RNG.normal(size=(30, 3)), RNG.normal(size=30)
    x[:, 2] = 0.7
    splits = rolling_splits(30, 10)

    with_constant = fit_linear_splits(x, y, splits, lambdas=[1.0], intercept=True)
    without = fit_linear_splits(x[:, :2], y, splits, lambdas=[1.0], intercept=True)

    np.testing.assert_allclose(with_constant, without)


@pytest.mark.parametrize(
    ("window", "r2_percent", "sharpe"), [(12, -3.8, 0.46), (60, -0.5, 0.44), (120, 0.1, 0.49)]
)
def test_reproduces_the_linear_rows_of_kmz_table_1(window, r2_percent, sharpe):
    # KMZ (2024), Table I, p. 495, "Linear" with z = 10^3; their sample ends in 2020.
    prep = prepare_dataset()
    in_paper = prep.dates <= 202012
    prep.x, prep.y, prep.dates = prep.x[in_paper], prep.y[in_paper], prep.dates[in_paper]

    ours = linear_metrics(prep, window=window, lambdas=[1000.0], intercept=False).iloc[0]

    assert round(ours["r2_mean"] * 100, 1) == r2_percent
    assert round(ours["sr_mean"] * 12**0.5, 2) == sharpe
