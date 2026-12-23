"""Every figure function must run on small and incomplete frames."""

import numpy as np
import pandas as pd
import pytest

from voc.plots.complexity import plot_complexity_curve
from voc.plots.kmz import cumulative_timing_returns, nearest_p, plot_cumulative_returns
from voc.plots.style import ordinal_colors, save_figure

LAMBDAS = [0.001, 1.0, 1000.0]


def _metrics(columns=("r2_mean", "r2_p5", "r2_p95"), lambdas=LAMBDAS):
    rows = [(p, lam) for p in (2, 12, 24, 120) for lam in lambdas]
    frame = pd.DataFrame(rows, columns=["p", "lam"])
    for i, column in enumerate(columns):
        frame[column] = 0.1 * i + 0.01 * np.arange(len(frame))
    return frame


def _forecasts():
    """Two years of months; the forecast at P = 24 is always exactly right."""
    dates = [year * 100 + month for year in (2000, 2001) for month in range(1, 13)]
    realized = np.where(np.arange(24) % 3 == 0, -1.0, 1.0)
    rows = [
        {"date": d, "p": p, "lam": 1.0, "y_true": y, "yprd_mean": y if p == 24 else 0.0}
        for d, y in zip(dates, realized, strict=True)
        for p in (12, 24)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "columns",
    [("r2_mean", "r2_p5", "r2_p95"), ("r2_mean",)],
    ids=["with-bands", "means-only"],
)
def test_complexity_curve_draws_one_line_per_lambda(columns, tmp_path):
    fig = plot_complexity_curve(_metrics(columns), "r2", n_train=12, label="R2", scale=100.0)

    ax = fig.axes[0]
    curves = [line for line in ax.lines if len(line.get_xdata()) == 4]
    assert len(curves) == len(LAMBDAS)
    np.testing.assert_allclose(curves[0].get_xdata(), [2 / 12, 1, 2, 10])
    assert len(ax.collections) == (len(LAMBDAS) if len(columns) == 3 else 0)
    path = save_figure(fig, tmp_path / "new-folder" / "r2.pdf")
    assert path.read_bytes().startswith(b"%PDF")


def test_complexity_curve_accepts_a_single_lambda_and_missing_values():
    frame = _metrics(lambdas=[1.0])
    frame.loc[0, "r2_mean"] = np.nan
    plot_complexity_curve(frame, "r2", n_train=12, label="R2")


def test_ordinal_colors_are_distinct_and_independent_of_input_order():
    levels = [10.0**k for k in range(-3, 4)]
    colors = ordinal_colors(levels)

    assert len(set(colors.values())) == 7
    assert ordinal_colors(reversed(levels)) == colors


def test_nearest_p_falls_back_to_the_largest_grid_value():
    assert nearest_p(pd.Series([2, 12, 24, 12]), 13) == 12
    assert nearest_p(pd.Series([2, 12, 24]), 12_000) == 24


def test_cumulative_returns_hand_computed(tmp_path):
    cumulative = cumulative_timing_returns(_forecasts(), window=12, lam=1.0, complexities=(1, 1000))

    # Columns: market, c = 1 (zero forecast), and c = 2 as the largest available.
    assert list(cumulative.columns) == ["Market", "Timing, $c = 1$", "Timing, $c = 2$"]
    assert cumulative["Market"].iloc[-1] == pytest.approx(16 - 8)
    assert (cumulative["Timing, $c = 1$"] == 0).all()

    save_figure(plot_cumulative_returns(cumulative), tmp_path / "cumulative.pdf")


def test_timing_strategy_is_rescaled_to_market_volatility():
    forecasts = _forecasts()
    rng = np.random.default_rng(0)
    forecasts["yprd_mean"] = rng.normal(size=len(forecasts))

    monthly = (
        cumulative_timing_returns(forecasts, window=12, lam=1.0, complexities=(1,)).diff().dropna()
    )
    first = cumulative_timing_returns(forecasts, window=12, lam=1.0, complexities=(1,)).iloc[[0]]
    monthly = pd.concat([first, monthly])

    np.testing.assert_allclose(monthly["Timing, $c = 1$"].std(), monthly["Market"].std())
