"""Tests for the Freddie Mac SFLLD loader on a small synthetic fixture.

The real sample files need a Clarity login and may not be redistributed, so
the fixture is written to tmp_path in the exact on-disk format: pipe
delimited, no header, one field per layout column. Loss amounts are chosen
so every LGD can be checked by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.freddie_files import REO, REO_LOSS, SHORT, SHORT_LOSS, write_vintage
from voc.freddie import (
    LOSS_COMPONENTS,
    add_months,
    compute_realized_lgd,
    design_matrix,
    find_sample_files,
    load_defaults,
    months_between,
    read_origination,
    read_performance,
)


@pytest.fixture(params=["current", "legacy"])
def layout_dir(request, tmp_path):
    write_vintage(tmp_path, 2006, request.param)
    return tmp_path, request.param


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


def test_layout_detected_from_column_count(layout_dir):
    root, layout = layout_dir
    orig_path, perf_path = find_sample_files(root)[0]

    _, detected = read_performance(perf_path)
    orig = read_origination(orig_path)

    assert detected == layout
    assert orig["loan_id"].str.startswith("F06Q1").all()
    assert orig["orig_interest_rate"].dtype == np.float64


def test_unknown_layout_raises(tmp_path):
    bad = tmp_path / "sample_perf_2006.txt"
    bad.write_text("a|b|c\n")
    with pytest.raises(ValueError, match="3 pipe-delimited fields"):
        read_performance(bad)


def test_sentinels_become_nan(layout_dir):
    root, _ = layout_dir
    orig = read_origination(find_sample_files(root)[0][0]).set_index("loan_id")
    assert np.isnan(orig.loc["F06Q1REO", "credit_score"])
    assert orig.loc["F06Q1SHORT", "credit_score"] == 720


def test_realized_lgd_matches_hand_computation(layout_dir):
    root, layout = layout_dir
    perf, detected = read_performance(find_sample_files(root)[0][1])
    lgd = compute_realized_lgd(perf, detected)

    # Only the two complete credit events survive.
    assert sorted(lgd.index) == ["F06Q1REO", "F06Q1SHORT"]

    reo = lgd.loc["F06Q1REO"]
    assert reo["loss_source"] == "disclosed"
    assert reo["lgd"] == pytest.approx(REO_LOSS / REO["upb"])
    # The recomputation agrees with the disclosed figure under this layout's
    # sign convention: this pins the convention for both layouts.
    assert reo["loss_recomputed"] == pytest.approx(REO_LOSS)

    short = lgd.loc["F06Q1SHORT"]
    assert short["loss_source"] == "recomputed"
    assert short["lgd"] == pytest.approx(SHORT_LOSS / SHORT["upb"])


def test_default_month_is_three_unpaid_instalments_after_the_last_payment(layout_dir):
    root, _ = layout_dir
    defaults = load_defaults(root)

    # REO: last instalment paid 200709, resolved 200803.
    reo = defaults.loc["F06Q1REO"]
    assert reo["default_date"] == 200712
    assert reo["months_to_resolution"] == 3
    # Short sale: resolved one month after the last payment, before 90 days.
    short = defaults.loc["F06Q1SHORT"]
    assert short["default_date"] == short["resolution_date"] == 200703
    assert short["months_to_resolution"] == 0


def test_state_at_default_ignores_the_workout(layout_dir):
    root, _ = layout_dir
    perf, layout = read_performance(find_sample_files(root)[0][1])
    # Everything after the default month changes: age and balance move on and
    # the loan is modified. None of it may reach the features.
    workout = (perf["loan_id"] == "F06Q1REO") & (perf["period"] > 200712)
    perf.loc[workout, ["current_upb", "modification_flag"]] = [1.0, "Y"]

    reo = compute_realized_lgd(perf, layout).loc["F06Q1REO"]

    assert reo["loan_age_at_default"] == 21  # 200603 is age 0, 200712 is age 21
    assert reo["upb_at_default"] == 190_000
    assert reo["modified_before_default"] == 0.0
    assert reo["eltv_at_default"] == 85


def test_loss_components_share_one_sign_convention(layout_dir):
    root, _ = layout_dir
    reo = load_defaults(root).loc["F06Q1REO"]

    assert reo["net_sale_proceeds"] == -REO["nsp"]
    assert reo["total_expenses"] == REO["exp"]
    assert reo["default_upb"] + reo[LOSS_COMPONENTS].sum() == pytest.approx(REO_LOSS)


def test_last_payment_after_resolution_leaves_the_timing_unknown(layout_dir):
    root, _ = layout_dir
    perf, layout = read_performance(find_sample_files(root)[0][1])
    perf.loc[perf["loan_id"] == "F06Q1REO", "ddlpi"] = 201001

    reo = compute_realized_lgd(perf, layout).loc["F06Q1REO"]

    assert reo["lgd"] == pytest.approx(0.27)
    assert pd.isna(reo["default_date"]) and pd.isna(reo["loan_age_at_default"])


def test_month_arithmetic_crosses_year_ends():
    dates = pd.Series([200711, 200712, 200801])
    assert add_months(dates, 3).tolist() == [200802, 200803, 200804]
    assert months_between(dates, add_months(dates, 14)).tolist() == [14, 14, 14]


def test_design_matrix(layout_dir):
    root, _ = layout_dir
    defaults = load_defaults(root)
    features = design_matrix(defaults)

    assert (features.dtypes == np.float64).all()
    assert features.index.equals(defaults.index)
    assert defaults["resolution_date"].is_monotonic_increasing

    reo = features.loc["F06Q1REO"]
    # A missing credit score is flagged and left for the experiment to fill.
    assert np.isnan(reo["credit_score"])
    assert reo["credit_score_missing"] == 1.0
    assert features.loc["F06Q1SHORT", "credit_score_missing"] == 0.0
    assert reo["occupancy_status_I"] == 1.0
    assert reo["vintage"] == 2006
    assert reo["log_upb_at_default"] == pytest.approx(np.log(190_000))
    assert features.loc["F06Q1SHORT", "channel_B"] == 1.0


def test_design_matrix_holds_nothing_from_the_resolution(layout_dir):
    root, _ = layout_dir
    defaults = load_defaults(root)
    after_default = ["lgd", "loss", "default_upb", "resolution_date", "months_to_resolution"]
    after_default += [*LOSS_COMPONENTS, "zero_balance_code"]

    changed = defaults.assign(**dict.fromkeys(after_default, 0))

    pd.testing.assert_frame_equal(design_matrix(changed), design_matrix(defaults))


def test_legacy_svcg_file_name_and_year_filter(tmp_path):
    write_vintage(tmp_path, 2006, "legacy", perf_name="svcg")
    write_vintage(tmp_path, 2007, "current")

    assert len(find_sample_files(tmp_path)) == 2
    only_2007 = load_defaults(tmp_path, years=[2007])
    # Ordered by resolution month: the short sale resolves first.
    assert list(only_2007.index) == ["F07Q1SHORT", "F07Q1REO"]
    both = load_defaults(tmp_path)
    assert len(both) == 4
    assert sorted(both["vintage"]) == [2006, 2006, 2007, 2007]


def test_missing_directory_points_to_readme(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        find_sample_files(tmp_path / "nope")


def test_full_standard_file_names(tmp_path):
    """historical_data_YYYYQn / historical_data_time_YYYYQn pairs load like samples."""
    write_vintage(tmp_path, 2007, "current")
    folder = tmp_path / "sample_2007"
    (folder / "sample_orig_2007.txt").rename(folder / "historical_data_2007Q1.txt")
    (folder / "sample_perf_2007.txt").rename(folder / "historical_data_time_2007Q1.txt")

    pairs = find_sample_files(tmp_path)
    assert [p.name for p in pairs[0]] == [
        "historical_data_2007Q1.txt",
        "historical_data_time_2007Q1.txt",
    ]
    defaults = load_defaults(tmp_path, years=[2007])
    assert sorted(defaults.index) == ["F07Q1REO", "F07Q1SHORT"]


def test_tiny_default_upb_is_dropped(layout_dir):
    """A near-zero removal UPB would make LGD explode (seen on real samples)."""
    root, _ = layout_dir
    perf, layout = read_performance(find_sample_files(root)[0][1])
    last = perf.index[perf["loan_id"] == "F06Q1REO"][-1]
    perf.loc[last, "zero_balance_removal_upb"] = 0.19

    lgd = compute_realized_lgd(perf, layout)
    assert "F06Q1REO" not in lgd.index
    assert "F06Q1REO" in compute_realized_lgd(perf, layout, min_default_upb=0.0).index
