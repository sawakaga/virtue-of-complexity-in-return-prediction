"""Tests for what the shared solver adds to the rolling KMZ fit.

Arbitrary splits and the unpenalized intercept. The rolling, no-intercept
path is covered by the MATLAB parity tests in test_solver.py.
"""

import numpy as np
import statsmodels.api as sm

from voc.constants import LAMBDA_GRID
from voc.core.rff import draw_weights, project
from voc.core.solver import fit_splits
from voc.reference import run_reference, run_reference_splits
from voc.splits import Splits, rolling_splits

GAMMA = 2.0
P_GRID = [2, 8, 12, 14, 24, 60]  # crosses the interpolation threshold at N = 12


def _problem(n=60, d=4, y_mean=5.0):
    rng = np.random.default_rng(17)
    weights = draw_weights(seed=9, n_inputs=d, max_half=30)
    return rng.normal(size=(n, d)), y_mean + rng.normal(size=n), weights


def _shuffled_splits(n=60, n_train=12):
    """Three non-contiguous splits whose test sets differ in size."""
    rows = np.random.default_rng(3).permutation(n)
    folds = [rows[:20], rows[20:39], rows[39:]]
    train = [np.setdiff1d(rows, fold)[::3][:n_train] for fold in folds]
    return Splits(train=np.array(train), test=tuple(folds))


def test_intercept_equals_ols_with_intercept_for_small_p_and_lambda():
    # lambda is small but not tiny: for P < N the dual form divides rounding
    # error in the null directions of the Gram by lambda * N.
    x, y, weights = _problem()
    p, window = 4, 30
    result = fit_splits(
        x,
        y,
        rolling_splits(len(y), window),
        p_grid=[p],
        lambdas=[1e-9],
        weights=weights,
        gamma=GAMMA,
        intercept=True,
    )

    g = project(x, weights[: p // 2], gamma=GAMMA)
    design = sm.add_constant(np.column_stack([np.cos(g), np.sin(g)]), has_constant="add")
    for k in range(len(y) - window):
        ols = sm.OLS(y[k : k + window], design[k : k + window]).fit()
        expected = ols.predict(design[k + window : k + window + 1])[0]
        np.testing.assert_allclose(result.yprd[k, 0, 0], expected, rtol=1e-6)


def test_intercept_matches_float64_oracle_on_arbitrary_splits():
    x, y, weights = _problem()
    splits = _shuffled_splits()
    settings = {"p_grid": P_GRID, "lambdas": LAMBDA_GRID, "weights": weights, "gamma": GAMMA}

    yprd, bnrm = run_reference_splits(x, y, splits, **settings)
    result = fit_splits(x, y, splits, **settings, intercept=True)

    np.testing.assert_allclose(result.yprd, yprd, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(result.bnrm, bnrm, rtol=1e-6, atol=1e-9)


def test_intercept_forecast_moves_one_for_one_with_the_target_level():
    # Only the unpenalized constant may absorb a shift in y; without it the
    # shrunken forecast is pulled towards zero instead.
    x, y, weights = _problem()
    settings = {"p_grid": [24], "lambdas": [1000.0], "weights": weights, "gamma": GAMMA}
    splits = _shuffled_splits()

    def shift_response(intercept):
        low = fit_splits(x, y, splits, **settings, intercept=intercept).yprd
        high = fit_splits(x, y + 10.0, splits, **settings, intercept=intercept).yprd
        return high - low

    np.testing.assert_allclose(shift_response(True), 10.0, rtol=1e-9)
    assert np.abs(shift_response(False)).max() < 1.0


def test_no_intercept_is_the_default_and_matches_the_matlab_oracle():
    x, y, weights = _problem()
    settings = {"p_grid": P_GRID, "lambdas": LAMBDA_GRID, "weights": weights, "gamma": GAMMA}

    yprd, _ = run_reference(x, y, window=12, **settings)
    result = fit_splits(x, y, rolling_splits(len(y), 12), **settings)

    np.testing.assert_allclose(result.yprd, yprd, rtol=1e-7, atol=1e-10)


def test_results_do_not_depend_on_chunk_sizes():
    x, y, weights = _problem()
    settings = {"p_grid": P_GRID, "lambdas": [0.1, 10.0], "weights": weights, "gamma": GAMMA}
    splits = _shuffled_splits()

    base = fit_splits(x, y, splits, **settings, intercept=True)
    chunked = fit_splits(
        x, y, splits, **settings, intercept=True, chunk_splits=2, chunk_half_features=5
    )

    np.testing.assert_allclose(chunked.yprd, base.yprd, rtol=1e-9)
    np.testing.assert_allclose(chunked.bnrm, base.bnrm, rtol=1e-9)
