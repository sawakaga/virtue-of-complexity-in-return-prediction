"""The LGD experiment: leakage checks on its parts, then a small run end to end."""

import json

import numpy as np
import pandas as pd
import pytest

from tests.lgd_sample import write_synthetic_cache
from voc.cli import main
from voc.constants import LAMBDA_GRID
from voc.core.compute import ComputeConfig
from voc.core.grids import plist
from voc.experiments.lgd import LGDConfig, load_sample, make_splits, run_lgd, standardize
from voc.reports.lgd import read_metrics

SMALL = ["--train-sizes", "40", "--seeds", "2", "--max-p", "160"]


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return str(write_synthetic_cache(tmp_path_factory.mktemp("freddie")))


@pytest.fixture(scope="module")
def runs(tmp_path_factory, data_dir):
    out_dir = tmp_path_factory.mktemp("artifacts")
    common = ["--data-dir", data_dir, "--out-dir", str(out_dir), *SMALL]
    main(["run", "lgd", "--run-name", "main", *common])
    main(["run", "lgd", "--run-name", "plain", "--no-intercept", *common])
    main(["figures", "lgd-intercept", "--out-dir", str(out_dir)])
    return out_dir / "lgd"


def test_standardization_uses_the_training_loans_only():
    x_train = np.array([[1.0, 5.0, np.nan], [3.0, 5.0, np.nan], [np.nan, 5.0, np.nan]])
    x_test = np.array([[100.0, 7.0, 3.0], [np.nan, 5.0, np.nan]])

    train, test = standardize(x_train, x_test)

    # Column 0: the gap becomes the training median 2, so mean 2 and std 1.
    np.testing.assert_allclose(train[:, 0], [-1.0, 1.0, 0.0])
    np.testing.assert_allclose(test[:, 0], [98.0, 0.0])
    # Constant or never observed in training: no information, set to zero.
    assert not train[:, 1:].any()
    assert not test[:, 1:].any()


def test_run_writes_metrics_for_every_configuration(runs):
    metrics = pd.read_parquet(runs / "main" / "metrics_N40.parquet")

    assert len(metrics) == len(plist(40, max_p=160)) * len(LAMBDA_GRID)
    assert (metrics["n_seeds"] == 2).all()
    needed = ["r2", "r2_clipped", "mse", "mae", "bnrm", "out_of_bounds", "bias_0.25-0.5"]
    assert {f"{name}_mean" for name in needed} <= set(metrics.columns)
    assert np.isfinite(metrics["r2_mean"]).all()


def test_calibration_counts_every_loan_once_per_seed(runs):
    calibration = pd.read_parquet(runs / "main" / "calibration_N40.parquet")

    assert (calibration.groupby(["p", "lam"])["count"].sum() == 600 * 2).all()


def test_model_finds_the_signal_and_strong_shrinkage_gives_the_mean(runs):
    metrics = read_metrics(runs / "main")

    assert metrics["r2_mean"].max() > 0.1
    # With an intercept, a very large penalty leaves the training mean: R2 near 0.
    largest = metrics[metrics["lam"] == max(LAMBDA_GRID)]
    assert largest["r2_mean"].abs().max() < 0.05


def test_run_and_report_write_the_figures(runs):
    figures = {path.name for path in (runs / "main" / "figures").glob("*.pdf")}

    assert {"r2_N40.pdf", "bnrm_N40.pdf", "calibration_N40.pdf", "bias_by_lgd_N40.pdf"} <= figures
    assert (runs / "main" / "tables" / "summary.tex").exists()
    assert (runs / "plain" / "vs_intercept" / "figures" / "intercept_r2_N40.pdf").exists()
    assert json.loads((runs / "plain" / "config.json").read_text())["config"]["intercept"] is False


def test_parallel_run_gives_the_same_numbers(runs, data_dir, tmp_path):
    config = LGDConfig(
        train_sizes=(40,),
        n_seeds=2,
        max_p=160,
        data_dir=data_dir,
        compute=ComputeConfig(workers=2),
    )

    run_lgd(config, tmp_path)

    pd.testing.assert_frame_equal(read_metrics(tmp_path), read_metrics(runs / "main"))


def test_late_defaults_can_be_left_out(data_dir):
    full = load_sample(LGDConfig(data_dir=data_dir))
    cut = load_sample(LGDConfig(data_dir=data_dir, last_default=200612))

    assert 0 < len(cut.y) < len(full.y)
    assert cut.default_date.max() <= 200612


def test_main_design_is_five_folds_over_all_loans(data_dir):
    config = LGDConfig(data_dir=data_dir)
    sample = load_sample(config)
    splits = make_splits(config, sample, n_train=40, seed=1)

    assert splits.train.shape == (5, 40)
    assert len(splits.test_rows) == len(sample.y)
