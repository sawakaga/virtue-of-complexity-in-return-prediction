"""Complexity curves: an out-of-sample metric against c = P / N.

The x axis is logarithmic, as in KMZ: the interesting region spans four
orders of magnitude and the spike at c = 1 would be invisible on a linear
axis. Used for every experiment, so it knows nothing about returns or LGD.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from voc.plots.style import MUTED, THESIS_STYLE, ordinal_colors


def plot_complexity_curve(
    frame: pd.DataFrame,
    metric: str,
    *,
    n_train: int,
    label: str,
    scale: float = 1.0,
    ylim: tuple[float | None, float | None] = (None, None),
    log_y: bool = False,
) -> Figure:
    """Mean of `metric` across seeds, one line per lambda, with a 5-95% seed band.

    `frame` has columns p, lam, <metric>_mean and, optionally, <metric>_p5
    and <metric>_p95; without the percentiles only the lines are drawn.
    """
    has_band = {f"{metric}_p5", f"{metric}_p95"} <= set(frame.columns)
    colors = ordinal_colors(frame["lam"])
    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots()
        for lam, group in frame.groupby("lam"):
            group = group.sort_values("p")
            c = group["p"] / n_train
            ax.plot(c, group[f"{metric}_mean"] * scale, color=colors[lam], label=power_label(lam))
            if has_band:
                low, high = group[f"{metric}_p5"] * scale, group[f"{metric}_p95"] * scale
                ax.fill_between(c, low, high, color=colors[lam], alpha=0.06, linewidth=0)
        ax.axvline(1.0, color=MUTED, linestyle=":", linewidth=1)
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"Complexity $c = P/N$" + f"  ($N = {n_train}$)")
        ax.set_ylabel(label)
        fig.legend(title=r"Ridge penalty $\lambda$", loc="outside right center")
    return fig


def power_label(lam: float) -> str:
    """10^k for powers of ten, the plain number otherwise."""
    exponent = np.log10(lam)
    if np.isclose(exponent, round(exponent)):
        return rf"$10^{{{round(exponent)}}}$"
    return f"{lam:g}"
