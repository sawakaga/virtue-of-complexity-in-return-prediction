"""KMZ report: complexity curves, cumulative returns and the paper comparison."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from voc.plots.complexity import plot_complexity_curve
from voc.plots.kmz import cumulative_timing_returns, plot_cumulative_returns
from voc.plots.style import save_figure

ANNUALIZE = math.sqrt(12.0)

# KMZ (2024, Journal of Finance 79(1)), Table I, p. 495, "Nonlinear" rows:
# P = 12,000, z = 10^3, 1,000 weight draws. R2 is monthly and in percent;
# Sharpe and information ratio are annualized.
PAPER_P = 12_000
PAPER_LAMBDA = 1000.0
PAPER_SUBSAMPLE = "1926-2020"
PAPER_TABLE_1 = {
    12: {"r2": 0.6, "sr": 0.47, "ir": 0.31, "alpha_t": 2.9},
    60: {"r2": 0.5, "sr": 0.42, "ir": 0.25, "alpha_t": 2.3},
    120: {"r2": 0.3, "sr": 0.41, "ir": 0.24, "alpha_t": 2.2},
}


@dataclass(frozen=True, slots=True)
class Metric:
    """How one stored (monthly) metric is shown."""

    name: str
    label: str
    scale: float
    ylim: tuple[float | None, float | None] = (None, None)
    log_y: bool = False


CURVES = [
    # The R2 collapses to large negative values around c = 1 for small lambda;
    # the axis is cut so that the rest of the curve stays readable.
    Metric("r2", r"Out-of-sample $R^2$ (%, monthly)", 100.0, ylim=(-20.0, 5.0)),
    Metric("sr", "Sharpe ratio (annualized)", ANNUALIZE),
    Metric("bnrm", r"$\|\hat\beta\|^2$ (time average)", 1.0, log_y=True),
    Metric("alpha_t", r"$t$-statistic of alpha vs. market", 1.0),
]

TABLE_ROWS = [
    Metric("r2", "R² (%, monthly)", 100.0),
    Metric("sr", "Sharpe ratio (annualized)", ANNUALIZE),
    Metric("ir", "Information ratio vs. market (annualized)", ANNUALIZE),
    Metric("alpha_t", "Alpha t-statistic", 1.0),
]


def paper_comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    """Our numbers next to KMZ's Table I: one row per window and metric.

    `metrics` is the concatenation of the per-window metrics files. Windows
    without the paper's configuration (small smoke runs) are left out.
    """
    ours = metrics[
        (metrics["subsample"] == PAPER_SUBSAMPLE)
        & (metrics["p"] == PAPER_P)
        & (metrics["lam"] == PAPER_LAMBDA)
    ].set_index("window")
    rows = [
        {
            "T": window,
            "Metric": metric.label,
            "Ours": ours.loc[window, f"{metric.name}_mean"] * metric.scale,
            "KMZ": paper[metric.name],
        }
        for window, paper in PAPER_TABLE_1.items()
        if window in ours.index
        for metric in TABLE_ROWS
    ]
    table = pd.DataFrame(rows, columns=["T", "Metric", "Ours", "KMZ"])
    table["Difference"] = table["Ours"] - table["KMZ"]
    return table


def write_kmz_report(run_dir: Path) -> list[Path]:
    """All KMZ figures (PDF) and the comparison table (CSV and LaTeX) of one run."""
    figures, tables = run_dir / "figures", run_dir / "tables"
    metrics = pd.concat(
        [pd.read_parquet(path) for path in sorted(run_dir.glob("metrics_T*.parquet"))]
    )
    written = []
    for window, frame in metrics[metrics["subsample"] == "full"].groupby("window"):
        for metric in CURVES:
            fig = plot_complexity_curve(
                frame,
                metric.name,
                n_train=window,
                label=metric.label,
                scale=metric.scale,
                ylim=metric.ylim,
                log_y=metric.log_y,
            )
            written.append(save_figure(fig, figures / f"{metric.name}_T{window}.pdf"))

        cumulative = cumulative_timing_returns(
            pd.read_parquet(run_dir / f"forecasts_T{window}.parquet"),
            window=window,
            lam=PAPER_LAMBDA,
            complexities=(1, 1000),
        )
        path = figures / f"cumulative_returns_T{window}.pdf"
        written.append(save_figure(plot_cumulative_returns(cumulative), path))

    table = paper_comparison(metrics)
    if not table.empty:
        tables.mkdir(exist_ok=True)
        table.to_csv(tables / "paper_comparison.csv", index=False)
        latex = table.replace({"Metric": {"R² (%, monthly)": r"$R^2$ (\%, monthly)"}})
        latex.to_latex(tables / "paper_comparison.tex", index=False, float_format="%.2f")
        written += [tables / "paper_comparison.csv", tables / "paper_comparison.tex"]
    return written
