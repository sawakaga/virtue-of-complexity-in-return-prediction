"""Tests for the KMZ report built from a stored run."""

import math

import numpy as np
import pandas as pd
import pytest

from voc.reports.kmz import PAPER_TABLE_1, TABLE_ROWS, paper_comparison


def _metrics(windows):
    rows = [
        {
            "window": window,
            "subsample": subsample,
            "p": p,
            "lam": lam,
            "r2_mean": 0.006,
            "sr_mean": 0.12,
            "ir_mean": 0.08,
            "alpha_t_mean": 2.5,
        }
        for window in windows
        for subsample in ("full", "1926-2020")
        for p in (12, 12_000)
        for lam in (1.0, 1000.0)
    ]
    frame = pd.DataFrame(rows)
    # Only the paper's own configuration may enter the table.
    other = (frame["subsample"] == "full") | (frame["p"] == 12) | (frame["lam"] == 1.0)
    frame.loc[other, ["r2_mean", "sr_mean", "ir_mean", "alpha_t_mean"]] = np.nan
    return frame


def test_comparison_has_one_row_per_window_and_metric():
    table = paper_comparison(_metrics([12, 60, 120]))

    assert len(table) == len(PAPER_TABLE_1) * len(TABLE_ROWS)
    assert not table.duplicated(["T", "Metric"]).any()
    assert table.notna().all().all()


def test_comparison_units_and_differences():
    table = paper_comparison(_metrics([12])).set_index("Metric")

    assert table.loc["R² (%, monthly)", "Ours"] == pytest.approx(0.6)
    sharpe = table.loc["Sharpe ratio (annualized)"]
    assert sharpe["Ours"] == pytest.approx(0.12 * math.sqrt(12))
    assert sharpe["KMZ"] == 0.47
    assert sharpe["Difference"] == pytest.approx(0.12 * math.sqrt(12) - 0.47)
    np.testing.assert_allclose(table["Difference"], table["Ours"] - table["KMZ"])


def test_comparison_is_empty_when_the_run_lacks_the_paper_configuration():
    metrics = _metrics([12])
    assert paper_comparison(metrics[metrics["p"] == 12]).empty
