"""Tests for the macro variables: file formats, dates and current LTV."""

import numpy as np
import pandas as pd
import pytest

from tests.freddie_files import write_vintage
from tests.lgd_sample import synthetic_defaults
from voc.cli import main
from voc.freddie import MACRO_FEATURES, design_matrix
from voc.lgd_data import build_defaults_cache, read_defaults
from voc.macro import (
    HPI_FILE,
    UNEMPLOYMENT_FILE,
    add_macro,
    parse_hpi,
    parse_unemployment,
    read_macro,
)
from voc.reports.lgd_eda import write_lgd_eda


def _macro(states=("GA", "TX", "CA", "FL"), years=range(1995, 2020)):
    """Series whose value says where and when it comes from."""
    rows = [
        (state, year * 100 + month, 100.0 + 4 * (year - 1995) + month // 3)
        for state in states
        for year in years
        for month in (1, 4, 7, 10)
    ]
    hpi = pd.DataFrame(rows, columns=["state", "quarter", "hpi"])
    rows = [
        (state, year * 100 + month, i * 20 + (year - 1995) / 2 + month / 100)
        for i, state in enumerate(states)
        for year in years
        for month in range(1, 13)
    ]
    return hpi, pd.DataFrame(rows, columns=["state", "month", "unemployment"])


def _loan(**overrides):
    loan = {
        "property_state": "GA",
        "first_payment_date": 200603,
        "default_date": 200712,
        "resolution_date": 200803,
        "orig_ltv": 80.0,
        "orig_upb": 200_000.0,
        "upb_at_default": 190_000.0,
    }
    return pd.DataFrame([loan | overrides])


def test_macro_values_come_from_the_default_month_and_the_loans_state():
    hpi, unemployment = _macro()
    by_month = unemployment.set_index(["state", "month"])["unemployment"]

    georgia = add_macro(_loan(), hpi, unemployment).iloc[0]
    texas = add_macro(_loan(property_state="TX"), hpi, unemployment).iloc[0]

    assert georgia["unemployment_at_default"] == by_month["GA", 200712]
    assert texas["unemployment_at_default"] == by_month["TX", 200712]


def test_a_later_resolution_changes_nothing():
    hpi, unemployment = _macro()
    early = add_macro(_loan(resolution_date=200803), hpi, unemployment)
    late = add_macro(_loan(resolution_date=201511), hpi, unemployment)

    pd.testing.assert_frame_equal(early[MACRO_FEATURES], late[MACRO_FEATURES])


def test_current_ltv_hand_computed():
    # Granted 2006Q1 (first payment March, two months later), default 2007Q4.
    hpi = pd.DataFrame({"state": "GA", "quarter": [200601, 200710], "hpi": [100.0, 80.0]})
    _, unemployment = _macro()

    loan = add_macro(_loan(), hpi, unemployment).iloc[0]

    # House worth 250,000 falls 20% to 200,000; the borrower still owes 190,000.
    assert loan["current_ltv"] == pytest.approx(95.0)
    assert loan["hpi_change"] == pytest.approx(-20.0)


def test_unknown_state_or_default_date_gives_missing_values_and_a_flag():
    loans = pd.concat(
        [_loan(), _loan(property_state="GU"), _loan(default_date=pd.NA)], ignore_index=True
    )
    loans["default_date"] = loans["default_date"].astype("Int64")

    macro = add_macro(loans, *_macro())[MACRO_FEATURES]

    assert macro.iloc[0].notna().all()
    assert macro.iloc[1:].isna().all().all()

    features = design_matrix(
        add_macro(
            synthetic_defaults(20).assign(
                first_payment_date=200001, property_state=["GU"] + ["CA"] * 19
            ),
            *_macro(),
        )
    )
    assert features["current_ltv_missing"].tolist() == [1.0] + [0.0] * 19


def test_fhfa_file_format():
    parsed = parse_hpi("AK,1975,1,62.03\nAK,1975,4,-\nWY,2020,3,250.5\n")

    assert parsed["quarter"].tolist() == [197501, 197510, 202007]
    assert parsed["state"].tolist() == ["AK", "AK", "WY"]
    np.testing.assert_array_equal(parsed["hpi"], [62.03, np.nan, 250.5])


def test_changed_fhfa_layout_fails_loudly():
    with pytest.raises(ValueError, match="layout"):
        parse_hpi("state,yr,qtr,index_nsa\nAK,1975,1,62.03\n")


def test_bls_file_format_keeps_only_monthly_state_unemployment_rates():
    header = "series_id                     \tyear\tperiod\t       value\tfootnote_codes\n"
    lines = [
        "LASST060000000000003          \t2009\tM07\t        11.9\t",
        "LASST060000000000003          \t2009\tM13\t        11.2\t",  # annual mean
        "LASST060000000000004          \t2009\tM07\t     2100000\t",  # number unemployed
        "LASST110000000000003          \t2009\tM01\t           -\tN",  # not available
        "LASST480000000000003          \t2010\tM12\t         8.1\t",
    ]
    parsed = parse_unemployment(header + "\n".join(lines) + "\n")

    assert parsed.to_numpy().tolist() == [["CA", 200907, 11.9], ["TX", 201012, 8.1]]


def test_macro_features_reach_the_cache_and_the_design_matrix(tmp_path):
    write_vintage(tmp_path, 2006, "current")
    macro_dir = tmp_path / "macro"
    macro_dir.mkdir()
    for frame, name in zip(_macro(), (HPI_FILE, UNEMPLOYMENT_FILE), strict=True):
        frame.to_csv(macro_dir / name, index=False)

    build_defaults_cache(tmp_path, macro_dir=macro_dir)

    defaults = read_defaults(tmp_path)
    assert defaults[MACRO_FEATURES].notna().all().all()
    assert set(MACRO_FEATURES) <= set(design_matrix(defaults).columns)


def test_missing_macro_files_say_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="voc data macro"):
        read_macro(tmp_path)


def test_eda_adds_the_macro_figure(tmp_path):
    defaults = add_macro(synthetic_defaults().assign(first_payment_date=200001), *_macro())
    names = {path.name for path in write_lgd_eda(defaults, tmp_path)}
    assert "lgd_macro_drivers.pdf" in names


def test_saved_source_files_become_the_stored_tables(tmp_path):
    (tmp_path / "hpi.csv").write_text("TX,2005,1,150.5\nTX,2005,2,152\n")
    (tmp_path / "bls.txt").write_text(
        "series_id\tyear\tperiod\tvalue\tfootnote_codes\n"
        "LASST480000000000003           \t2005\tM02\t         5.9\t\n"
    )

    main(
        ["data", "macro", "--unemployment-file", str(tmp_path / "bls.txt")]
        + ["--hpi-file", str(tmp_path / "hpi.csv"), "--macro-dir", str(tmp_path / "macro")]
    )

    hpi, unemployment = read_macro(tmp_path / "macro")
    assert hpi["hpi"].tolist() == [150.5, 152.0]
    assert unemployment.iloc[0].tolist() == ["TX", 200502, 5.9]
