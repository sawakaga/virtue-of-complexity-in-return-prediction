"""Out-of-time split and logit target: leakage, edge cases, one small run."""

import numpy as np
import pandas as pd
import pytest

from tests.lgd_sample import write_synthetic_cache
from voc.cli import main
from voc.experiments.lgd import LGDConfig, inverse_logit, load_sample, logit, make_splits
from voc.experiments.lgd_robustness import LOGIT_EPS, median_default_date, robustness_variants
from voc.reports.lgd import read_metrics
from voc.splits import out_of_time_split


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return str(write_synthetic_cache(tmp_path_factory.mktemp("freddie")))


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory, data_dir):
    out_dir = tmp_path_factory.mktemp("artifacts")
    main(
        ["run", "lgd-robustness", "--train-sizes", "40", "--seeds", "2", "--max-p", "80"]
        + ["--data-dir", data_dir, "--out-dir", str(out_dir), "--run-name", "test"]
    )
    return out_dir / "lgd-robustness" / "test"


def test_no_training_loan_resolves_after_a_test_loan_defaults(data_dir):
    config = LGDConfig(data_dir=data_dir)
    sample = load_sample(config)
    config = LGDConfig(data_dir=data_dir, out_of_time=median_default_date(config))

    for seed in range(5):
        splits = make_splits(config, sample, n_train=40, seed=seed)
        last_known = sample.resolution_date[splits.train[0]].max()
        first_forecast = sample.default_date[splits.test[0]].min()
        assert last_known < first_forecast


def test_loans_that_straddle_the_cutoff_are_in_neither_set():
    default = np.array([200701, 200702, 200711, 200801, 200802])
    resolved = np.array([200706, 200712, 200803, 200805, 200901])

    splits = out_of_time_split(resolved, default, cutoff=200801, n_train=2, seed=0)

    assert sorted(splits.train[0]) == [0, 1]
    np.testing.assert_array_equal(splits.test[0], [3, 4])  # loan 2 is open at the cutoff


def test_logit_round_trip():
    y = np.linspace(0.05, 0.95, 19)

    np.testing.assert_allclose(inverse_logit(logit(y, 0.01)), y)


@pytest.mark.parametrize("eps", LOGIT_EPS)
def test_total_and_zero_losses_move_to_eps(eps):
    z = logit(np.array([0.0, eps / 2, 1.0]), eps)

    assert np.isfinite(z).all()
    np.testing.assert_allclose(inverse_logit(z), [eps, eps, 1 - eps])


def test_inverse_logit_does_not_overflow():
    np.testing.assert_array_equal(inverse_logit(np.array([-1e6, 0.0, 1e6])), [0.0, 0.5, 1.0])


def test_every_variant_changes_exactly_one_setting():
    main_config = LGDConfig()

    for name, config in robustness_variants(main_config, cutoff=201001).items():
        changed = [
            field
            for field in LGDConfig.__dataclass_fields__
            if getattr(config, field) != getattr(main_config, field)
        ]
        assert len(changed) == (name != "main")


def test_one_command_writes_tables_and_figures(run_dir):
    for path in (
        "figures/out_of_time_r2_clipped_N40.pdf",
        "figures/logit_eps_r2_clipped_N40.pdf",
        "tables/out_of_time.tex",
        "tables/logit_eps.tex",
    ):
        assert (run_dir / path).exists()
    table = pd.read_csv(run_dir / "tables" / "logit_eps.csv")
    assert table["Version"].nunique() == 1 + len(LOGIT_EPS)


def test_logit_forecasts_stay_inside_the_unit_interval(run_dir):
    assert (read_metrics(run_dir / "logit_0.01")["out_of_bounds_mean"] == 0).all()
