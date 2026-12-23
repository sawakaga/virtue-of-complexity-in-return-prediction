"""Buncic's critique of KMZ: do the results survive an intercept and ensembling?

Compares two stored KMZ runs that differ only in the intercept, adds the
linear model on the 15 raw predictors, and evaluates the seed-averaged
forecast next to KMZ's average of per-seed metrics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from voc.core.linear import fit_linear_splits
from voc.metrics import seed_config_metrics
from voc.plots.compare import plot_curve_comparison
from voc.plots.style import save_figure
from voc.preprocess import PreparedData, prepare_dataset
from voc.reports.kmz import CURVES, PAPER_LAMBDA, TABLE_ROWS
from voc.runs import read_config
from voc.splits import rolling_splits

# Weak, moderate and KMZ's headline shrinkage.
PANEL_LAMBDAS = [0.1, 10.0, 1000.0]


def _with_mean_names(metrics: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Name columns like the stored metrics files, so the figures can mix both."""
    return {f"{name}_mean": values.ravel() for name, values in metrics.items()}


def ensemble_metrics(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Metrics of the seed-averaged forecast, one row per P x lambda.

    KMZ average the metrics of single draws instead. The two differ because
    R2 and the Sharpe ratio are not linear in the forecast.
    """
    wide = forecasts.pivot_table(index="date", columns=["p", "lam"], values="yprd_mean")
    realized = forecasts.groupby("date")["y_true"].first()
    metrics = seed_config_metrics(
        wide.to_numpy()[:, :, None], realized.to_numpy(), realized.index.to_numpy()
    )
    return pd.DataFrame({**wide.columns.to_frame(index=False), **_with_mean_names(metrics)})


def linear_metrics(
    prep: PreparedData, *, window: int, lambdas: list[float], intercept: bool
) -> pd.DataFrame:
    """Metrics of ridge on the 15 raw predictors, one row per lambda."""
    splits = rolling_splits(len(prep.y), window)
    forecasts = fit_linear_splits(prep.x, prep.y, splits, lambdas=lambdas, intercept=intercept)
    metrics = seed_config_metrics(forecasts[:, None, :], prep.y[window:], prep.dates[window:])
    return pd.DataFrame({"lam": lambdas, **_with_mean_names(metrics)})


def check_comparable(plain_run: Path, intercept_run: Path) -> dict:
    """Return the shared config; refuse runs that differ in more than the intercept."""
    plain, centered = read_config(plain_run), read_config(intercept_run)
    if plain["intercept"] or not centered["intercept"]:
        raise ValueError("need one run without and one run with --intercept")
    ignored = {"intercept", "compute", "save_predictions"}
    different = [key for key in plain if key not in ignored and plain[key] != centered[key]]
    if different:
        raise ValueError(f"the two runs also differ in: {', '.join(different)}")
    return plain


def write_intercept_report(plain_run: Path, intercept_run: Path, out_dir: Path) -> list[Path]:
    """Overlay figures, ensemble figures and a summary table (full sample)."""
    config = check_comparable(plain_run, intercept_run)
    lambdas = config["lambdas"]
    prep = prepare_dataset()
    written, tables = [], []

    for window in config["windows"]:
        plain, centered = (_full_sample(run, window) for run in (plain_run, intercept_run))
        plain_ens, centered_ens = (
            ensemble_metrics(pd.read_parquet(run / f"forecasts_T{window}.parquet"))
            for run in (plain_run, intercept_run)
        )
        linear = linear_metrics(prep, window=window, lambdas=lambdas, intercept=True)

        for metric in CURVES:
            shared = {
                "n_train": window,
                "lambdas": PANEL_LAMBDAS,
                "label": metric.label,
                "scale": metric.scale,
                "ylim": metric.ylim,
            }
            if metric.name == "bnrm":  # not defined for a forecast average
                continue
            fig = plot_curve_comparison(
                {"No intercept (KMZ)": plain, "With intercept": centered},
                metric.name,
                reference=("Linear, 15 predictors, with intercept", linear),
                **shared,
            )
            path = out_dir / "figures" / f"intercept_{metric.name}_T{window}.pdf"
            written.append(save_figure(fig, path))
            fig = plot_curve_comparison(
                {"Mean of single-seed metrics (KMZ)": plain, "Seed-averaged forecast": plain_ens},
                metric.name,
                **shared,
            )
            path = out_dir / "figures" / f"ensemble_{metric.name}_T{window}.pdf"
            written.append(save_figure(fig, path))

        max_p = config["max_p"]
        models = {
            "RFF, no intercept": plain[plain["p"] == max_p],
            "RFF, no intercept, ensemble": plain_ens[plain_ens["p"] == max_p],
            "RFF, intercept": centered[centered["p"] == max_p],
            "RFF, intercept, ensemble": centered_ens[centered_ens["p"] == max_p],
            "Linear, no intercept": linear_metrics(
                prep, window=window, lambdas=lambdas, intercept=False
            ),
            "Linear, intercept": linear,
        }
        tables.append(_summary_rows(models, window))

    folder = out_dir / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(folder / "intercept_summary.csv", index=False)
    escaped = table.rename(columns=lambda name: name.replace("%", r"\%").replace("R²", "$R^2$"))
    escaped.to_latex(folder / "intercept_summary.tex", index=False, float_format="%.2f")
    return [*written, folder / "intercept_summary.csv", folder / "intercept_summary.tex"]


def _full_sample(run_dir: Path, window: int) -> pd.DataFrame:
    frame = pd.read_parquet(run_dir / f"metrics_T{window}.parquet")
    return frame[frame["subsample"] == "full"]


def _summary_rows(models: dict[str, pd.DataFrame], window: int) -> pd.DataFrame:
    """One row per model at KMZ's headline shrinkage."""
    rows = []
    for name, frame in models.items():
        at_lam = frame[frame["lam"] == PAPER_LAMBDA].iloc[0]
        values = {m.label: at_lam[f"{m.name}_mean"] * m.scale for m in TABLE_ROWS}
        rows.append({"T": window, "Model": name, **values})
    return pd.DataFrame(rows)
