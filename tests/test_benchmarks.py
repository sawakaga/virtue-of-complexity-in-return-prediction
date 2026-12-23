"""Benchmarks: one interface, sound fits, and the same loans as RFF-ridge."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from tests.lgd_sample import write_synthetic_cache
from voc.benchmarks import OLS, BetaRegression, FractionalLogit, HistoricalMean, RFFRidge
from voc.cli import main
from voc.experiments import lgd, lgd_benchmarks
from voc.experiments.lgd import LGDConfig, inverse_logit
from voc.reports.lgd import read_metrics
from voc.reports.lgd_benchmarks import leaderboard, write_lgd_benchmark_report

MODELS = list(lgd_benchmarks.leaderboard_models(LGDConfig(), seed=1))


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return str(write_synthetic_cache(tmp_path_factory.mktemp("freddie"), n=300))


@pytest.fixture(scope="module")
def runs(tmp_path_factory, data_dir):
    out_dir = tmp_path_factory.mktemp("artifacts")
    common = ["--train-sizes", "60", "--seeds", "1", "--max-p", "120"]
    common += ["--data-dir", data_dir, "--out-dir", str(out_dir), "--run-name", "test"]
    main(["run", "lgd", *common])
    main(["run", "lgd-benchmarks", *common])
    main(["figures", "lgd-benchmarks", "--out-dir", str(out_dir)])
    return out_dir


@pytest.fixture(scope="module")
def linear_sample():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 4))
    y = np.clip(0.5 + 0.15 * x[:, 0] + rng.normal(0, 0.1, 400), 0, 1)
    return x[:300], y[:300], x[300:], y[300:]


@pytest.mark.parametrize("name", MODELS)
def test_every_model_fits_and_beats_or_matches_the_mean(name, linear_sample):
    x, y, x_test, y_test = linear_sample
    config = LGDConfig(max_p=200)

    forecast = lgd_benchmarks.leaderboard_models(config, seed=1)[name].fit(x, y).predict(x_test)

    assert forecast.shape == y_test.shape
    mse = np.mean((forecast - y_test) ** 2)
    benchmark = np.mean((y.mean() - y_test) ** 2)
    assert mse == benchmark if name == "Historical mean" else mse < 0.7 * benchmark


def test_ols_matches_statsmodels(linear_sample):
    x, y, x_test, _ = linear_sample
    expected = sm.OLS(y, sm.add_constant(x)).fit().predict(sm.add_constant(x_test))

    np.testing.assert_allclose(OLS().fit(x, y).predict(x_test), expected)


@pytest.mark.parametrize("model", [FractionalLogit, BetaRegression])
def test_likelihood_models_ignore_redundant_features(model, linear_sample):
    x, y, x_test, _ = linear_sample

    def add_redundant(features):  # a constant, a copy and a sum
        extra = [np.zeros(len(features)), features[:, 0], features[:, 1] + features[:, 2]]
        return np.column_stack([features, *extra])

    plain = model().fit(x, y).predict(x_test)
    redundant = model().fit(add_redundant(x), y).predict(add_redundant(x_test))

    np.testing.assert_allclose(redundant, plain, atol=1e-4)
    assert ((plain > 0) & (plain < 1)).all()


@pytest.mark.parametrize("model", [FractionalLogit, BetaRegression])
def test_likelihood_models_recover_a_logistic_mean(model):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5000, 2))
    mean = inverse_logit(-0.3 + 0.8 * x[:, 0])
    y = rng.beta(10 * mean, 10 * (1 - mean))

    np.testing.assert_allclose(model().fit(x, y).predict(x), mean, atol=0.03)


def test_rff_ridge_picks_strong_shrinkage_for_pure_noise():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(100, 5)), rng.uniform(size=100)

    model = RFFRidge(p=400, lambdas=(1e-3, 1e3), bandwidth=1.0, seed=1).fit(x, y)

    assert model.best_lambda == 1e3


def test_benchmarks_get_the_same_loans_as_rff_ridge(data_dir, monkeypatch):
    """Record what each experiment passes to its models for the same seed."""
    config = LGDConfig(train_sizes=(60,), max_p=16, data_dir=data_dir)
    seen: dict[str, list] = {"rff": [], "benchmarks": []}

    split_data = lgd.split_data

    def recorder(key):
        def wrapper(sample, splits):
            for part in split_data(sample, splits):
                seen[key].append(part)
                yield part

        return wrapper

    monkeypatch.setattr(lgd, "split_data", recorder("rff"))
    monkeypatch.setattr(lgd_benchmarks, "split_data", recorder("benchmarks"))
    monkeypatch.setattr(
        lgd_benchmarks, "leaderboard_models", lambda *_: {"Historical mean": HistoricalMean()}
    )
    lgd._score_seed(config, 60, 3)
    lgd_benchmarks._score_seed(config, 60, 3)

    assert len(seen["rff"]) == 5
    for ours, theirs in zip(seen["rff"], seen["benchmarks"], strict=True):
        for a, b in zip(ours, theirs, strict=True):
            np.testing.assert_array_equal(a, b)


def test_tuned_rff_ridge_lies_within_the_range_of_the_curve(runs):
    scores = pd.read_parquet(runs / "lgd-benchmarks" / "test" / "benchmarks_N60.parquet")
    curve = read_metrics(runs / "lgd" / "test")
    at_max_p = curve.loc[curve["p"] == 120, "r2_mean"]

    tuned = scores.set_index("model").loc["RFF-ridge", "r2"]

    assert at_max_p.min() <= tuned <= at_max_p.max() + 0.05


def test_leaderboard_is_sorted_and_complete(runs):
    folder = runs / "lgd-benchmarks" / "test"
    table = leaderboard(pd.read_parquet(folder / "benchmarks_N60.parquet"))

    assert set(table["Model"]) == set(MODELS)
    assert table["R2 (clipped)"].is_monotonic_decreasing
    assert table.set_index("Model").loc["Historical mean", "R2"] == pytest.approx(0.0)
    assert (folder / "tables" / "leaderboard.tex").exists()
    assert (folder / "figures" / "benchmarks_r2_clipped_N60.pdf").exists()


def test_a_curve_run_with_other_seeds_is_refused(runs, data_dir):
    main(
        ["run", "lgd", "--train-sizes", "60", "--seeds", "2", "--max-p", "16"]
        + ["--data-dir", data_dir, "--out-dir", str(runs), "--run-name", "other"]
    )

    with pytest.raises(ValueError, match="n_seeds"):
        write_lgd_benchmark_report(runs / "lgd-benchmarks" / "test", runs / "lgd" / "other")
