"""Tests for the defaults cache, the sample cutoff and the exploratory report."""

import numpy as np
import pandas as pd
import pytest

from tests.freddie_files import write_vintage
from tests.lgd_sample import synthetic_defaults
from voc.cli import main
from voc.freddie import load_defaults
from voc.lgd_data import build_defaults_cache, propose_default_cutoff, read_defaults
from voc.plots import lgd as plots
from voc.reports.lgd_eda import descriptive_statistics, write_lgd_eda


def test_cache_round_trips_to_the_loader_output_exactly(tmp_path):
    write_vintage(tmp_path, 2006, "current")
    write_vintage(tmp_path, 2007, "legacy")

    main(["data", "lgd", "--data-dir", str(tmp_path), "--without-macro"])

    pd.testing.assert_frame_equal(read_defaults(tmp_path), load_defaults(tmp_path))


def test_reading_before_building_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="voc data lgd"):
        read_defaults(tmp_path)


def test_cutoff_uses_only_defaults_with_a_long_follow_up():
    # Old defaults take 10..100 months; the recent ones look fast only because
    # their slow workouts are not finished yet.
    old = pd.DataFrame({"default_date": 200001, "months_to_resolution": range(10, 101)})
    recent = pd.DataFrame({"default_date": 201901, "months_to_resolution": [3] * 500})
    defaults = pd.concat([old, recent], ignore_index=True)
    defaults["resolution_date"] = 200501
    defaults.loc[len(defaults) - 1, "resolution_date"] = 202001

    cutoff, months = propose_default_cutoff(defaults, coverage=0.9)

    assert months == pytest.approx(91)
    assert cutoff == 201206  # 91 months before 2020-01


def test_binned_mean_and_interval_hand_computed():
    stats = plots.binned_mean(pd.Series([0.0, 1.0, 0.4]), pd.Series(["a", "a", "b"]))

    assert stats.loc["a", "mean"] == 0.5
    assert stats.loc["a", "ci"] == pytest.approx(1.96 * np.sqrt(0.5) / np.sqrt(2))
    assert stats.loc["b", ["ci", "count"]].tolist() == [0.0, 1]


def test_every_figure_and_table_is_written(tmp_path):
    written = write_lgd_eda(synthetic_defaults(), tmp_path)

    assert len(written) == 12
    assert all(path.stat().st_size > 0 for path in written)
    assert r"\%" in (tmp_path / "tables" / "descriptives.tex").read_text()


def test_figures_run_on_very_few_loans():
    few = synthetic_defaults(8)
    plots.plot_lgd_distribution(few)
    plots.plot_lgd_by_year(few, few["vintage"], label="Vintage")
    plots.plot_lgd_by_resolution_type(few)
    plots.plot_lgd_drivers(few)
    plots.plot_lgd_by_state(few)
    plots.plot_loss_waterfall(few)
    plots.plot_time_to_resolution(few)


def test_descriptives_clip_only_the_target_row():
    defaults = synthetic_defaults()
    stats = descriptive_statistics(defaults)

    assert stats.loc["LGD, raw", "Mean"] == pytest.approx(defaults["lgd"].mean())
    assert stats.loc["LGD, clipped to [0, 1]", "Mean"] == pytest.approx(
        defaults["lgd"].clip(0, 1).mean()
    )
    assert stats.loc["Debt-to-income (%)", "N"] == defaults["orig_dti"].notna().sum()


def test_cache_command_and_eda_command_run_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for year in range(1999, 2016):
        write_vintage(raw, year, "current")
    build_defaults_cache(raw, with_macro=False)
    main(["figures", "lgd-eda", "--data-dir", str(raw), "--out-dir", str(tmp_path / "out")])

    assert (tmp_path / "out" / "lgd-eda" / "figures" / "loss_waterfall.pdf").exists()
