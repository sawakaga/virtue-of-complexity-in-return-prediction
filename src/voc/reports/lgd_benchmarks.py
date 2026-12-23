"""LGD leaderboard: standard models against RFF-ridge on the same loans."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from voc.experiments.lgd_benchmarks import RFF_NAME
from voc.plots.lgd import plot_against_benchmarks
from voc.plots.style import save_figure
from voc.reports.intercept import PANEL_LAMBDAS
from voc.reports.lgd import CURVES, TABLE_COLUMNS, read_metrics, write_table
from voc.runs import read_config

FIGURE_METRICS = [metric for metric in CURVES if metric.name in ("r2_clipped", "mae_clipped")]


def leaderboard(scores: pd.DataFrame) -> pd.DataFrame:
    """Seed-averaged metrics, best clipped R2 first within each training size.

    "R2 sd" is the spread across seeds, that is, across training draws.
    """
    groups = scores.groupby(["n_train", "model"])
    table = groups[list(TABLE_COLUMNS)].mean().rename(columns=TABLE_COLUMNS)
    table.insert(2, "R2 sd", groups["r2_clipped"].std())
    table = table.reset_index().rename(columns={"n_train": "N", "model": "Model"})
    return table.sort_values(["N", "R2 (clipped)"], ascending=[True, False], ignore_index=True)


def check_same_loans(curve_run: Path, benchmark_run: Path) -> None:
    """Refuse an RFF-ridge run whose loans or seeds differ from the benchmarks'."""
    curve, benchmark = read_config(curve_run), read_config(benchmark_run)
    keys = ("n_seeds", "first_seed", "last_default", "out_of_time", "bandwidth", "data_dir")
    different = [key for key in keys if curve[key] != benchmark[key]]
    missing = set(benchmark["train_sizes"]) - set(curve["train_sizes"])
    if different or missing:
        raise ValueError(
            f"{curve_run} does not match {benchmark_run}: {', '.join(different) or 'train_sizes'}"
        )


def write_lgd_benchmark_report(benchmark_run: Path, curve_run: Path | None) -> list[Path]:
    """Leaderboard table; with a matching `voc run lgd` run, also the figures."""
    scores = pd.concat(
        [pd.read_parquet(path) for path in sorted(benchmark_run.glob("benchmarks_N*.parquet"))]
    )
    written = write_table(leaderboard(scores), benchmark_run / "tables", "leaderboard")
    if curve_run is None:
        return written

    check_same_loans(curve_run, benchmark_run)
    curves = read_metrics(curve_run)
    for n_train, group in scores[scores["model"] != RFF_NAME].groupby("n_train"):
        for metric in FIGURE_METRICS:
            fig = plot_against_benchmarks(
                curves[curves["n_train"] == n_train],
                group.groupby("model", sort=False)[metric.name].mean(),
                metric.name,
                n_train=n_train,
                lambdas=PANEL_LAMBDAS,
                label=metric.label,
                ylim=metric.ylim,
            )
            path = benchmark_run / "figures" / f"benchmarks_{metric.name}_N{n_train}.pdf"
            written.append(save_figure(fig, path))
    return written
