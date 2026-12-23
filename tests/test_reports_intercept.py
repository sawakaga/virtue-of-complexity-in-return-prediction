"""Tests for the intercept and seed-ensemble comparison."""

import numpy as np
import pandas as pd
import pytest

from voc.cli import main
from voc.metrics import seed_config_metrics
from voc.reports.intercept import ensemble_metrics


def _run(out_dir, name, *flags, max_p="24"):
    main(
        ["run", "kmz", "--windows", "12", "--seeds", "2", "--max-p", max_p]
        + ["--out-dir", str(out_dir), "--run-name", name, *flags]
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("artifacts")
    _run(out_dir, "plain")
    _run(out_dir, "intercept", "--intercept")
    main(["figures", "kmz-intercept", "--out-dir", str(out_dir)])
    return out_dir


def test_ensemble_metric_is_the_metric_of_the_averaged_forecast():
    dates = np.array([200000 + month for month in range(1, 13)])
    rng = np.random.default_rng(4)
    realized = rng.normal(size=12)
    seeds = rng.normal(size=(5, 12, 1, 1))  # five seeds, one configuration
    forecasts = pd.DataFrame({"date": dates, "p": 24, "lam": 1.0, "y_true": realized}).assign(
        yprd_mean=seeds.mean(axis=0).ravel()
    )

    ensemble = ensemble_metrics(forecasts).iloc[0]

    average = seeds.mean(axis=0).ravel()
    timing = average * realized
    r2 = 1 - np.var(average - realized, ddof=1) / np.var(realized, ddof=1)
    assert ensemble["r2_mean"] == pytest.approx(r2)
    assert ensemble["sr_mean"] == pytest.approx(timing.mean() / timing.std(ddof=1))

    single = [seed_config_metrics(seed, realized, dates)["sr"].item() for seed in seeds]
    assert ensemble["sr_mean"] != pytest.approx(np.mean(single))


def test_one_command_writes_overlay_and_ensemble_figures(runs):
    folder = runs / "kmz" / "intercept" / "vs_no_intercept"

    figures = {path.name for path in (folder / "figures").glob("*.pdf")}
    assert figures == {
        f"{kind}_{metric}_T12.pdf"
        for kind in ("intercept", "ensemble")
        for metric in ("r2", "sr", "alpha_t")
    }
    summary = pd.read_csv(folder / "tables" / "intercept_summary.csv")
    assert summary["Model"].is_unique and len(summary) == 6
    assert summary.notna().all().all()


def test_no_intercept_side_is_the_main_figure_run(runs):
    # The summary must repeat the stored numbers of the plain run, not refit them.
    summary = pd.read_csv(
        runs / "kmz" / "intercept" / "vs_no_intercept" / "tables" / "intercept_summary.csv"
    ).set_index("Model")
    metrics = pd.read_parquet(runs / "kmz" / "plain" / "metrics_T12.parquet")
    row = metrics[
        (metrics["subsample"] == "full") & (metrics["p"] == 24) & (metrics["lam"] == 1000.0)
    ].iloc[0]

    ours = summary.loc["RFF, no intercept"]
    assert ours["R² (%, monthly)"] == pytest.approx(row["r2_mean"] * 100)
    assert ours["Alpha t-statistic"] == pytest.approx(row["alpha_t_mean"])


def test_runs_that_differ_in_more_than_the_intercept_are_refused(runs):
    _run(runs, "smaller", "--intercept", max_p="12")

    with pytest.raises(ValueError, match="max_p"):
        main(
            ["figures", "kmz-intercept", "--out-dir", str(runs)]
            + ["--plain-run", "plain", "--intercept-run", "smaller"]
        )
