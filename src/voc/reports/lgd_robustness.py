"""LGD robustness report: out-of-time test and logit target next to the main design."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from voc.experiments.lgd_robustness import LOGIT_EPS
from voc.plots.compare import plot_curve_comparison
from voc.plots.style import save_figure
from voc.reports.intercept import PANEL_LAMBDAS
from voc.reports.kmz import Metric
from voc.reports.lgd import CURVES, read_metrics, summary_table, write_table

DESIGNS = {
    "main": "5-fold cross-validation",
    "out_of_time": "Out of time",
}
TARGETS = {
    "main": "LGD",
    **{f"logit_{eps:g}": rf"Logit, $\varepsilon = {eps:g}$" for eps in LOGIT_EPS},
}

# Forecasts of the logit model lie inside [0, 1] anyway, so the two targets
# are compared on clipped forecasts; ||beta||^2 is on another scale there.
R2 = next(metric for metric in CURVES if metric.name == "r2_clipped")
MAE = next(metric for metric in CURVES if metric.name == "mae_clipped")


def write_lgd_robustness_report(run_dir: Path) -> list[Path]:
    """Figures and tables comparing each variant with the main design."""
    metrics = {name: read_metrics(run_dir / name) for name in {**DESIGNS, **TARGETS}}
    figures, tables = run_dir / "figures", run_dir / "tables"

    written = []
    for name, labels in (("out_of_time", DESIGNS), ("logit_eps", TARGETS)):
        versions = {label: metrics[variant] for variant, label in labels.items()}
        for metric in (R2, MAE):
            written += _compare(versions, metric, figures, name)
        table = pd.concat(
            {label: summary_table(frame) for label, frame in versions.items()}, names=["Version"]
        )
        table = table.reset_index(level="Version").sort_values(["N", "lam"], kind="stable")
        written += write_table(table, tables, name)
    return written


def _compare(
    versions: dict[str, pd.DataFrame], metric: Metric, folder: Path, name: str
) -> list[Path]:
    """One figure per training size, one panel per lambda, one line per version."""
    written = []
    for n_train in next(iter(versions.values()))["n_train"].unique():
        fig = plot_curve_comparison(
            {label: frame[frame["n_train"] == n_train] for label, frame in versions.items()},
            metric.name,
            n_train=n_train,
            lambdas=PANEL_LAMBDAS,
            label=metric.label,
            scale=metric.scale,
            ylim=metric.ylim,
        )
        written.append(save_figure(fig, folder / f"{name}_{metric.name}_N{n_train}.pdf"))
    return written
