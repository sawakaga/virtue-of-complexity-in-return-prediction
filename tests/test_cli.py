"""End-to-end tests for `voc run kmz` and `voc figures kmz` on a tiny grid."""

import json

import numpy as np
import pandas as pd
import pytest

from voc.cli import main
from voc.constants import LAMBDA_GRID, TRAINING_WINDOWS
from voc.core.grids import plist
from voc.experiments.kmz import KMZConfig


def _run(tmp_path, *flags, name="test", max_p=24, seeds=1):
    main(
        ["run", "kmz", "--windows", "12", "--seeds", str(seeds), "--max-p", str(max_p)]
        + ["--out-dir", str(tmp_path), "--run-name", name, *flags]
    )
    return tmp_path / "kmz" / name


def test_config_defaults_follow_the_paper():
    config = KMZConfig()

    assert list(config.windows) == TRAINING_WINDOWS
    assert list(config.lambdas) == LAMBDA_GRID
    assert not config.intercept
    assert list(KMZConfig(n_seeds=3, first_seed=5).seeds) == [5, 6, 7]


def test_plist_clips_to_small_max_p_for_smoke_runs():
    # The MATLAB formula assumes maxP >= 31*T; for smaller smoke-test
    # budgets the grid must stay sorted and bounded by max_p.
    grid = plist(12, max_p=120)

    assert grid == sorted(grid)
    assert grid[-1] == 120
    assert all(p <= 120 for p in grid)
    assert 2 in grid and 12 in grid and 16 in grid


def test_run_kmz_writes_metrics_and_config(tmp_path):
    run_dir = _run(tmp_path, max_p=120, seeds=2)

    frame = pd.read_parquet(run_dir / "metrics_T12.parquet")
    subsamples = frame["subsample"].unique()
    assert len(frame) == len(plist(12, max_p=120)) * len(LAMBDA_GRID) * len(subsamples)
    assert "full" in subsamples and "1975-2020" in subsamples
    assert (frame["n_seeds"] == 2).all()
    assert {"sr_mean", "r2_mean", "alpha_t_mean", "sr_p2_5", "window"} <= set(frame.columns)
    assert (frame["window"] == 12).all()
    assert np.isfinite(frame["sr_mean"]).all()

    record = json.loads((run_dir / "config.json").read_text())
    assert record["experiment"] == "kmz"
    assert record["config"]["n_seeds"] == 2
    assert record["config"]["max_p"] == 120
    assert not record["config"]["intercept"]


def test_save_predictions_writes_per_seed_parquet(tmp_path):
    run_dir = _run(tmp_path, "--save-predictions")

    frame = pd.read_parquet(run_dir / "predictions" / "T12_seed1.parquet")
    assert {"date", "p", "lam", "yprd", "bnrm", "y_true"} <= set(frame.columns)
    # Months x grid x lambdas rows, long format.
    assert len(frame) % (len(plist(12, max_p=24)) * len(LAMBDA_GRID)) == 0


def test_intercept_flag_reaches_the_solver(tmp_path):
    plain = pd.read_parquet(_run(tmp_path, name="plain") / "metrics_T12.parquet")
    centered = pd.read_parquet(
        _run(tmp_path, "--intercept", name="intercept") / "metrics_T12.parquet"
    )

    assert not np.allclose(plain["r2_mean"], centered["r2_mean"])


def test_existing_run_is_not_overwritten(tmp_path):
    _run(tmp_path)
    with pytest.raises(FileExistsError):
        _run(tmp_path)


def test_seed_averaged_forecast_is_stored(tmp_path):
    run_dir = _run(tmp_path, "--save-predictions", seeds=2)

    mean = pd.read_parquet(run_dir / "forecasts_T12.parquet")
    seeds = [
        pd.read_parquet(run_dir / "predictions" / f"T12_seed{seed}.parquet") for seed in (1, 2)
    ]
    np.testing.assert_allclose(mean["yprd_mean"], (seeds[0]["yprd"] + seeds[1]["yprd"]) / 2)
    pd.testing.assert_series_equal(mean["y_true"], seeds[0]["y_true"])


def test_parallel_workers_give_the_same_metrics(tmp_path):
    serial = pd.read_parquet(_run(tmp_path, name="serial", seeds=2) / "metrics_T12.parquet")
    parallel = pd.read_parquet(
        _run(tmp_path, "--workers", "2", name="parallel", seeds=2) / "metrics_T12.parquet"
    )

    pd.testing.assert_frame_equal(serial, parallel, rtol=1e-6)


def test_figures_kmz_draws_the_latest_run(tmp_path):
    _run(tmp_path, name="older")
    latest = _run(tmp_path, name="newer")
    main(["figures", "kmz", "--out-dir", str(tmp_path)])

    names = {path.name for path in (latest / "figures").glob("*.pdf")}
    assert names == {
        "r2_T12.pdf",
        "sr_T12.pdf",
        "bnrm_T12.pdf",
        "alpha_t_T12.pdf",
        "cumulative_returns_T12.pdf",
    }
    assert not (tmp_path / "kmz" / "older" / "figures").exists()


def test_figures_without_a_run_fail_with_a_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="voc run kmz"):
        main(["figures", "kmz", "--out-dir", str(tmp_path)])
