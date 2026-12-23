"""LGD metrics against numbers worked out by hand."""

import numpy as np
import pytest

from voc.lgd_metrics import calibration_sums, lgd_metrics

# Four loans, one configuration. Errors: 0.2, -0.1, 0.5, -0.2 (raw forecasts).
REALIZED = np.array([0.0, 0.3, 0.7, 1.0])
FORECAST = np.array([0.2, 0.2, 1.2, 0.8])[:, None, None]
BENCHMARK = np.full(4, 0.5)


@pytest.fixture(scope="module")
def metrics():
    return {k: v.item() for k, v in lgd_metrics(FORECAST, REALIZED, BENCHMARK).items()}


def test_raw_metrics(metrics):
    # Squared errors 0.04, 0.01, 0.25, 0.04; benchmark 0.25, 0.04, 0.04, 0.25.
    assert metrics["mse"] == pytest.approx(0.34 / 4)
    assert metrics["mae"] == pytest.approx(1.0 / 4)
    assert metrics["r2"] == pytest.approx(1 - 0.34 / 0.58)
    assert metrics["bias"] == pytest.approx(0.4 / 4)
    assert metrics["out_of_bounds"] == pytest.approx(1 / 4)


def test_clipping_moves_only_the_forecast_above_one(metrics):
    # 1.2 becomes 1.0, so its error is 0.3 instead of 0.5.
    assert metrics["mse_clipped"] == pytest.approx(0.18 / 4)
    assert metrics["mae_clipped"] == pytest.approx(0.8 / 4)
    assert metrics["r2_clipped"] == pytest.approx(1 - 0.18 / 0.58)


def test_bias_by_realized_lgd(metrics):
    assert metrics["bias_0"] == pytest.approx(0.2)  # the loan without loss
    assert metrics["bias_0.25-0.5"] == pytest.approx(-0.1)
    assert metrics["bias_0.5-0.75"] == pytest.approx(0.3)
    assert metrics["bias_1"] == pytest.approx(-0.2)  # the total loss
    assert np.isnan(metrics["bias_0.75-1"])  # nobody there


def test_r2_is_zero_for_the_training_mean():
    forecast = BENCHMARK[:, None, None]

    assert lgd_metrics(forecast, REALIZED, BENCHMARK)["r2"].item() == pytest.approx(0.0)


def test_calibration_sums_group_loans_by_forecast():
    count, forecast, realized = calibration_sums(FORECAST, REALIZED)[..., 0, 0]

    np.testing.assert_array_equal(count, [0, 0, 2, 0, 0, 0, 0, 0, 1, 1])
    assert forecast[2] == pytest.approx(0.4)
    assert realized[2] == pytest.approx(0.3)
    assert forecast[9] == pytest.approx(1.0)  # 1.2 clipped, in the last bin
    assert realized[9] == pytest.approx(0.7)


def test_calibration_keeps_configurations_apart():
    cube = np.random.default_rng(0).uniform(-0.2, 1.2, (50, 3, 2))
    realized = np.random.default_rng(1).uniform(size=50)

    together = calibration_sums(cube, realized)

    for p in range(3):
        for lam in range(2):
            alone = calibration_sums(cube[:, p : p + 1, lam : lam + 1], realized)
            np.testing.assert_allclose(together[..., p, lam], alone[..., 0, 0])
