"""Tests for the Freddie Mac SFLLD loader on a small synthetic fixture.

The real sample files need a Clarity login and may not be redistributed, so
the fixture is written to tmp_path in the exact on-disk format: pipe
delimited, no header, one field per layout column. Loss amounts are chosen
so every LGD can be checked by hand.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from voc.freddie import (
    ORIGINATION_COLUMNS_CURRENT,
    ORIGINATION_COLUMNS_LEGACY,
    PERFORMANCE_COLUMNS_CURRENT,
    PERFORMANCE_COLUMNS_LEGACY,
    compute_realized_lgd,
    find_sample_files,
    load_lgd_sample,
    prepare_lgd_dataset,
    read_origination,
    read_performance,
)
from voc.rff import draw_weights
from voc.solver import fit_one_seed

# --------------------------------------------------------------------------
# Fixture writers
# --------------------------------------------------------------------------


def _write(path: Path, columns: list[str], rows: list[dict]) -> None:
    lines = ["|".join(str(row.get(col, "")) for col in columns) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


def _orig(loan_id: str, **overrides) -> dict:
    row = {
        "credit_score": 720,
        "first_payment_date": 200603,
        "first_time_homebuyer": "N",
        "maturity_date": 203602,
        "msa": 12060,
        "mi_pct": 0,
        "num_units": 1,
        "occupancy_status": "P",
        "orig_cltv": 80,
        "orig_dti": 35,
        "orig_upb": 200000,
        "orig_ltv": 80,
        "orig_interest_rate": 6.25,
        "channel": "R",
        "prepayment_penalty": "N",
        "amortization_type": "FRM",
        "property_state": "GA",
        "property_type": "SF",
        "postal_code": 30000,
        "loan_id": loan_id,
        "loan_purpose": "P",
        "orig_loan_term": 360,
        "num_borrowers": 2,
        "seller_name": "OTHER",
        "servicer_name": "OTHER",
        "super_conforming": "",
        "harp_indicator": "N",
        "property_valuation_method": 2,
        "interest_only": "N",
        "mi_cancellation": 7,
        "vantage_score": 9999,
    }
    row.update(overrides)
    return row


def _perf_history(loan_id: str, *, months: int, start: int = 200603, **last) -> list[dict]:
    """`months` ordinary records, then one terminal record built from `last`."""
    rows = []
    period = start
    for age in range(months):
        rows.append(
            {
                "loan_id": loan_id,
                "period": period,
                "current_upb": 190000,
                "delinquency_status": "0" if age < months - 3 else str(age - months + 4),
                "loan_age": age,
                "current_interest_rate": 6.25,
                "eltv": 85,
                "modification_flag": "",
            }
        )
        period = period + 1 if period % 100 < 12 else period + 89
    if last:
        rows.append(
            {
                "loan_id": loan_id,
                "period": period,
                "current_upb": 0,
                "delinquency_status": "RA",
                "loan_age": months,
                "zero_balance_date": period,
                **last,
            }
        )
    return rows


# Economic quantities (positive dollars) of the two loss-bearing loans.
# REO loan: UPB 100k, sale 70k, expenses 5k, MI 10k, other recoveries 1k,
# accrued interest 3k -> loss = 100 - 70 + 3 + 5 - 10 - 1 = 27k.
# Short sale: UPB 150k, sale 120k, expenses 2k, accrued interest 4k,
# no recoveries -> loss = 150 - 120 + 4 + 2 = 36k.
REO = {"upb": 100_000, "nsp": 70_000, "exp": 5_000, "mi": 10_000, "nonmi": 1_000, "dai": 3_000}
SHORT = {"upb": 150_000, "nsp": 120_000, "exp": 2_000, "mi": 0, "nonmi": 0, "dai": 4_000}
REO_LOSS = 27_000
SHORT_LOSS = 36_000


def _loss_fields(q: dict, layout: str, *, disclosed: float | None) -> dict:
    """Loss components in the layout's sign convention."""
    sign = 1 if layout == "current" else -1
    return {
        "zero_balance_removal_upb": q["upb"],
        "net_sale_proceeds": -sign * q["nsp"],
        "total_expenses": sign * q["exp"],
        "mi_recoveries": -sign * q["mi"],
        "non_mi_recoveries": -sign * q["nonmi"],
        "delinquent_accrued_interest": q["dai"],
        "actual_loss": "" if disclosed is None else disclosed,
    }


def _write_vintage(root: Path, year: int, layout: str, *, perf_name: str = "perf") -> None:
    orig_cols = ORIGINATION_COLUMNS_CURRENT if layout == "current" else ORIGINATION_COLUMNS_LEGACY
    perf_cols = PERFORMANCE_COLUMNS_CURRENT if layout == "current" else PERFORMANCE_COLUMNS_LEGACY
    yy = str(year)[2:]
    ids = {k: f"F{yy}Q1{k}" for k in ("REO", "SHORT", "PREPAY", "DEFECT", "RECENT")}

    orig_rows = [
        _orig(ids["REO"], credit_score=9999, occupancy_status="I"),
        _orig(ids["SHORT"], orig_ltv=95, channel="B"),
        _orig(ids["PREPAY"]),
        _orig(ids["DEFECT"]),
        _orig(ids["RECENT"]),
    ]
    perf_rows = [
        # Disclosed loss, REO disposition.
        *_perf_history(
            ids["REO"],
            months=24,
            zero_balance_code="09",
            **_loss_fields(REO, layout, disclosed=REO_LOSS),
        ),
        # Short sale with Actual Loss missing: recomputed from components.
        *_perf_history(
            ids["SHORT"],
            months=12,
            zero_balance_code="03",
            **_loss_fields(SHORT, layout, disclosed=None),
        ),
        # Prepaid: not a credit event.
        *_perf_history(ids["PREPAY"], months=6, zero_balance_code="01", zero_balance_removal_upb=1),
        # Credit event, but a defect settlement: loss fields null by design.
        *_perf_history(
            ids["DEFECT"],
            months=10,
            zero_balance_code="09",
            defect_settlement_date=200801,
            zero_balance_removal_upb=90_000,
        ),
        # Disposed near the cutoff: no Actual Loss and no sale proceeds yet.
        *_perf_history(
            ids["RECENT"], months=8, zero_balance_code="03", zero_balance_removal_upb=80_000
        ),
    ]
    folder = root / f"sample_{year}"
    folder.mkdir(parents=True)
    _write(folder / f"sample_orig_{year}.txt", orig_cols, orig_rows)
    _write(folder / f"sample_{perf_name}_{year}.txt", perf_cols, perf_rows)


@pytest.fixture(params=["current", "legacy"])
def layout_dir(request, tmp_path):
    _write_vintage(tmp_path, 2006, request.param)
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


def test_at_default_state_uses_pre_disposition_record(layout_dir):
    root, layout = layout_dir
    perf, detected = read_performance(find_sample_files(root)[0][1])
    lgd = compute_realized_lgd(perf, detected)

    reo = lgd.loc["F06Q1REO"]
    assert reo["loan_age_at_default"] == 23  # last ordinary record, not the RA row
    assert reo["months_delinquent_at_default"] == 3  # "RA" is not a month count
    assert reo["eltv_at_default"] == 85
    assert reo["ever_modified"] == 0.0


def test_load_lgd_sample_features(layout_dir):
    root, _ = layout_dir
    sample = load_lgd_sample(root)

    assert len(sample.features) == 2
    assert sample.features.notna().all().all()
    assert (sample.features.dtypes == np.float64).all()
    assert sample.resolution_date.is_monotonic_increasing

    feats = sample.features.loc["F06Q1REO"]
    # Missing credit score: median-filled and flagged.
    assert feats["credit_score_missing"] == 1.0
    assert feats["credit_score"] == 720
    assert feats["occupancy_status_I"] == 1.0
    assert feats["orig_year"] == 2006
    assert sample.features.loc["F06Q1SHORT", "channel_B"] == 1.0


def test_legacy_svcg_file_name_and_year_filter(tmp_path):
    _write_vintage(tmp_path, 2006, "legacy", perf_name="svcg")
    _write_vintage(tmp_path, 2007, "current")

    assert len(find_sample_files(tmp_path)) == 2
    only_2007 = load_lgd_sample(tmp_path, years=[2007])
    # Ordered by resolution month: the short sale resolves first.
    assert list(only_2007.features.index) == ["F07Q1SHORT", "F07Q1REO"]
    both = load_lgd_sample(tmp_path)
    assert len(both.features) == 4


def test_missing_directory_points_to_readme(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        find_sample_files(tmp_path / "nope")


def test_prepared_lgd_runs_through_rff_ridge(tmp_path):
    for year in range(2000, 2012):
        _write_vintage(tmp_path, year, "current" if year % 2 else "legacy")
    sample = load_lgd_sample(tmp_path)
    prep = prepare_lgd_dataset(sample, min_obs=4)

    assert prep.x.shape[0] == prep.y.shape[0] == prep.dates.shape[0] == 24
    assert np.isfinite(prep.x).all()
    assert np.all(np.diff(prep.dates) >= 0)

    window = 6
    weights = draw_weights(seed=1, n_inputs=prep.x.shape[1], max_half=10)
    result = fit_one_seed(
        prep.x,
        prep.y,
        window=window,
        p_grid=[4, 20],
        lambdas=[0.1, 1.0],
        weights=weights,
        gamma=2.0,
    )
    assert result.yprd.shape == (24 - window, 2, 2)
    assert np.isfinite(result.yprd).all()


def test_full_standard_file_names(tmp_path):
    """historical_data_YYYYQn / historical_data_time_YYYYQn pairs load like samples."""
    _write_vintage(tmp_path, 2007, "current")
    folder = tmp_path / "sample_2007"
    (folder / "sample_orig_2007.txt").rename(folder / "historical_data_2007Q1.txt")
    (folder / "sample_perf_2007.txt").rename(folder / "historical_data_time_2007Q1.txt")

    pairs = find_sample_files(tmp_path)
    assert [p.name for p in pairs[0]] == [
        "historical_data_2007Q1.txt",
        "historical_data_time_2007Q1.txt",
    ]
    sample = load_lgd_sample(tmp_path, years=[2007])
    assert sorted(sample.features.index) == ["F07Q1REO", "F07Q1SHORT"]


def test_tiny_default_upb_is_dropped(layout_dir):
    """A near-zero removal UPB would make LGD explode (seen on real samples)."""
    root, _ = layout_dir
    perf, layout = read_performance(find_sample_files(root)[0][1])
    last = perf.index[perf["loan_id"] == "F06Q1REO"][-1]
    perf.loc[last, "zero_balance_removal_upb"] = 0.19

    lgd = compute_realized_lgd(perf, layout)
    assert "F06Q1REO" not in lgd.index
    assert "F06Q1REO" in compute_realized_lgd(perf, layout, min_default_upb=0.0).index
