"""Two or more versions of a model on the same complexity axis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from voc.plots.complexity import power_label
from voc.plots.style import CATEGORICAL, INK, MUTED, TEXT_WIDTH, THESIS_STYLE


def plot_curve_comparison(
    versions: dict[str, pd.DataFrame],
    metric: str,
    *,
    n_train: int,
    lambdas: list[float],
    label: str,
    scale: float = 1.0,
    ylim: tuple[float | None, float | None] = (None, None),
    reference: tuple[str, pd.DataFrame] | None = None,
) -> Figure:
    """One panel per lambda; in each, `metric` against c for every version.

    Version frames have columns p, lam and <metric>_mean; a 5-95% seed band is
    drawn where the percentile columns exist. `reference` is a named model
    without a complexity dial (columns lam, <metric>_mean), drawn as a
    horizontal dashed line.
    """
    with plt.rc_context(THESIS_STYLE):
        fig, axes = plt.subplots(
            1, len(lambdas), sharey=True, squeeze=False, figsize=(TEXT_WIDTH, 2.9)
        )
        for ax, lam in zip(axes[0], lambdas, strict=True):
            for color, (name, frame) in zip(CATEGORICAL, versions.items(), strict=False):
                curve = frame[frame["lam"] == lam].sort_values("p")
                c = curve["p"] / n_train
                ax.plot(c, curve[f"{metric}_mean"] * scale, color=color, label=name)
                if {f"{metric}_p5", f"{metric}_p95"} <= set(curve.columns):
                    low, high = curve[f"{metric}_p5"] * scale, curve[f"{metric}_p95"] * scale
                    ax.fill_between(c, low, high, color=color, alpha=0.15, linewidth=0)
            if reference is not None:
                name, frame = reference
                value = frame.loc[frame["lam"] == lam, f"{metric}_mean"].item() * scale
                ax.axhline(value, color=INK, linestyle="--", linewidth=1.1, label=name)
            ax.axvline(1.0, color=MUTED, linestyle=":", linewidth=1)
            ax.set_xscale("log")
            ax.set_title(rf"$\lambda =$ {power_label(lam)}")
        axes[0, 0].set_ylim(*ylim)
        axes[0, 0].set_ylabel(label)
        fig.supxlabel(rf"Complexity $c = P/N$  ($N = {n_train}$)", fontsize=10)
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncols=len(names))
    return fig
