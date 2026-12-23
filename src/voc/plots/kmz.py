"""Figures specific to the market-timing experiment."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from voc.plots.style import CATEGORICAL, MUTED, THESIS_STYLE


def nearest_p(p_values: pd.Series, target: float) -> int:
    """Grid value closest to the target feature count (the largest if out of reach)."""
    grid = np.unique(p_values)
    return int(grid[np.abs(grid - target).argmin()])


def cumulative_timing_returns(
    forecasts: pd.DataFrame, *, window: int, lam: float, complexities: tuple[float, ...]
) -> pd.DataFrame:
    """Running sum of the market return and of the timing strategy at each c.

    The strategy holds the forecast as its market position, so its return is
    forecast x realized. Each series is rescaled to the market's volatility;
    otherwise the plot would mostly compare how large the forecasts are.
    A complexity beyond the grid falls back to the largest one available.
    """
    at_lam = forecasts[forecasts["lam"] == lam]
    wide = at_lam.pivot_table(index="date", columns="p", values="yprd_mean")
    market = at_lam.groupby("date")["y_true"].first()

    out = pd.DataFrame({"Market": market})
    for target in complexities:
        p = nearest_p(at_lam["p"], target * window)
        timing = wide[p] * market
        if timing.std() > 0:
            timing = timing * (market.std() / timing.std())
        out[f"Timing, $c = {p / window:,.0f}$"] = timing
    return out.cumsum()


def plot_cumulative_returns(cumulative: pd.DataFrame) -> Figure:
    """Cumulative return lines; the index is yyyymm."""
    months = pd.to_datetime(cumulative.index.astype(str), format="%Y%m")
    colors = [MUTED, *CATEGORICAL]
    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots()
        for color, (name, series) in zip(colors, cumulative.items(), strict=False):
            ax.plot(months, series, color=color, label=name)
        ax.set_ylabel("Cumulative return\n(sum of volatility-scaled monthly returns)")
        ax.legend(loc="upper left")
    return fig
