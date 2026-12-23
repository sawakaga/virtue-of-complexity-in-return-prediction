"""LGD report: complexity curves, calibration, error by LGD level, summary table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from voc.lgd_metrics import BUCKETS
from voc.plots.compare import plot_curve_comparison
from voc.plots.complexity import plot_complexity_curve
from voc.plots.lgd import plot_bucket_bias, plot_calibration
from voc.plots.style import save_figure
from voc.reports.intercept import PANEL_LAMBDAS, check_comparable
from voc.reports.kmz import Metric

CURVES = [
    # As for KMZ, small penalties explode around c = 1; the axis is cut there.
    Metric("r2", r"Out-of-sample $R^2$ vs. training mean", 1.0, ylim=(-0.5, None)),
    Metric("r2_clipped", r"Out-of-sample $R^2$, clipped forecasts", 1.0, ylim=(-0.5, None)),
    Metric("mse_clipped", "Mean squared error, clipped forecasts", 1.0),
    Metric("mae_clipped", "Mean absolute error, clipped forecasts", 1.0),
    Metric("bnrm", r"$\|\hat\beta\|^2$ (average over folds)", 1.0, log_y=True),
    Metric("out_of_bounds", "Raw forecasts outside [0, 1] (%)", 100.0, ylim=(0.0, None)),
]

TABLE_COLUMNS = {
    "r2": "R2",
    "r2_clipped": "R2 (clipped)",
    "mse_clipped": "MSE",
    "mae_clipped": "MAE",
    "bias_clipped": "Bias",
    "out_of_bounds": "Out of [0,1]",
}


def read_metrics(run_dir: Path) -> pd.DataFrame:
    """The metrics of every training size of one run."""
    paths = sorted(run_dir.glob("metrics_N*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no finished training size in {run_dir}")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def summary_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per N and lambda at the largest P.

    All penalties are shown: picking the best one here would use the test loans.
    """
    largest = metrics[metrics["p"] == metrics.groupby("n_train")["p"].transform("max")]
    table = largest[["n_train", "p", "lam"]].rename(columns={"n_train": "N", "p": "P"})
    table.insert(2, "c", largest["p"] / largest["n_train"])
    for name, label in TABLE_COLUMNS.items():
        table[label] = largest[f"{name}_mean"]
    return table.sort_values(["N", "lam"]).reset_index(drop=True)


def write_table(table: pd.DataFrame, folder: Path, name: str) -> list[Path]:
    """The table as CSV and as LaTeX for \\input{}."""
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{name}.csv", index=False)
    latex = table.rename(columns=lambda label: label.replace("R2", "$R^2$"))
    latex = latex.rename(columns={"lam": r"$\lambda$"})
    latex.to_latex(folder / f"{name}.tex", index=False, float_format="%.3f")
    return [folder / f"{name}.csv", folder / f"{name}.tex"]


def write_lgd_report(run_dir: Path) -> list[Path]:
    """All figures (PDF) and the summary table (CSV and LaTeX) of one run."""
    figures = run_dir / "figures"
    metrics = read_metrics(run_dir)
    written = []
    for n_train, frame in metrics.groupby("n_train"):
        for metric in CURVES:
            fig = plot_complexity_curve(
                frame,
                metric.name,
                n_train=n_train,
                label=metric.label,
                scale=metric.scale,
                ylim=metric.ylim,
                log_y=metric.log_y,
            )
            written.append(save_figure(fig, figures / f"{metric.name}_N{n_train}.pdf"))

        largest = {"n_train": n_train, "p": int(frame["p"].max())}
        calibration = pd.read_parquet(run_dir / f"calibration_N{n_train}.parquet")
        fig = plot_calibration(calibration, **largest)
        written.append(save_figure(fig, figures / f"calibration_N{n_train}.pdf"))
        fig = plot_bucket_bias(frame, list(BUCKETS), **largest)
        written.append(save_figure(fig, figures / f"bias_by_lgd_N{n_train}.pdf"))
    return written + write_table(summary_table(metrics), run_dir / "tables", "summary")


def write_lgd_intercept_report(plain_run: Path, intercept_run: Path, out_dir: Path) -> list[Path]:
    """KMZ's model without intercept next to the main LGD model."""
    check_comparable(plain_run, intercept_run)
    plain, centered = read_metrics(plain_run), read_metrics(intercept_run)
    written = []
    for n_train in centered["n_train"].unique():
        versions = {
            "With intercept": centered[centered["n_train"] == n_train],
            "No intercept (KMZ)": plain[plain["n_train"] == n_train],
        }
        for metric in CURVES[:2]:
            fig = plot_curve_comparison(
                versions,
                metric.name,
                n_train=n_train,
                lambdas=PANEL_LAMBDAS,
                label=metric.label,
                scale=metric.scale,
                ylim=metric.ylim,
            )
            path = out_dir / "figures" / f"intercept_{metric.name}_N{n_train}.pdf"
            written.append(save_figure(fig, path))
    return written
