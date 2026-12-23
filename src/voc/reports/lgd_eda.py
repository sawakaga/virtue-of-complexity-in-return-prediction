"""Exploratory report on the defaulted loans: thesis Sections 4.1 and 4.2."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from voc.freddie import MACRO_FEATURES, design_matrix, numeric_features
from voc.lgd_data import propose_default_cutoff
from voc.plots import lgd as plots
from voc.plots.style import save_figure

DESCRIPTIVES = {
    "LGD, raw": ("lgd", 1.0),
    "LGD, clipped to [0, 1]": ("lgd_clipped", 1.0),
    "Months from default to resolution": ("months_to_resolution", 1.0),
    "Balance at resolution (thousand USD)": ("default_upb", 1e3),
    "Original balance (thousand USD)": ("orig_upb", 1e3),
    "Original LTV (%)": ("orig_ltv", 1.0),
    "Debt-to-income (%)": ("orig_dti", 1.0),
    "Credit score": ("credit_score", 1.0),
    "Original interest rate (%)": ("orig_interest_rate", 1.0),
    "Mortgage insurance coverage (%)": ("mi_pct", 1.0),
    "Loan age at default (months)": ("loan_age_at_default", 1.0),
}


def descriptive_statistics(defaults: pd.DataFrame) -> pd.DataFrame:
    """Count, mean, standard deviation and quantiles, one row per variable."""
    source = defaults.assign(lgd_clipped=plots.target(defaults))
    rows = {
        label: source[column].astype(float) / unit for label, (column, unit) in DESCRIPTIVES.items()
    }
    stats = pd.DataFrame(rows).describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    stats["count"] = stats["count"].astype(int)
    stats = stats.drop(columns=["min", "max"])
    return stats.rename(columns={"count": "N", "mean": "Mean", "std": "SD", "50%": "Median"})


def write_lgd_eda(defaults: pd.DataFrame, out_dir: Path) -> list[Path]:
    """All exploratory figures (PDF) and the descriptive table (CSV and LaTeX)."""
    features = design_matrix(defaults)[numeric_features(defaults)]
    cutoff, _ = propose_default_cutoff(defaults)
    resolution_year = (defaults["resolution_date"] // 100).astype(int)
    figures = {
        "lgd_distribution": plots.plot_lgd_distribution(defaults),
        "lgd_by_resolution_year": plots.plot_lgd_by_year(
            defaults, resolution_year, label="Resolution year"
        ),
        "lgd_by_vintage": plots.plot_lgd_by_year(
            defaults, defaults["vintage"], label="Origination year"
        ),
        "lgd_by_resolution_type": plots.plot_lgd_by_resolution_type(defaults),
        "lgd_drivers": plots.plot_lgd_drivers(defaults),
        "lgd_by_state": plots.plot_lgd_by_state(defaults),
        "loss_waterfall": plots.plot_loss_waterfall(defaults),
        "time_to_resolution": plots.plot_time_to_resolution(defaults, cutoff=cutoff),
        "correlations": plots.plot_correlations(features, plots.target(defaults)),
        "missingness": plots.plot_missingness(features),
    }
    if set(MACRO_FEATURES) <= set(defaults.columns):
        figures["lgd_macro_drivers"] = plots.plot_lgd_drivers(defaults, plots.MACRO_DRIVERS)
    written = [save_figure(fig, out_dir / "figures" / f"{n}.pdf") for n, fig in figures.items()]

    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    stats = descriptive_statistics(defaults)
    stats.to_csv(tables / "descriptives.csv")
    stats.rename(index=_escape_percent, columns=_escape_percent).to_latex(
        tables / "descriptives.tex", float_format="%.2f"
    )
    return [*written, tables / "descriptives.csv", tables / "descriptives.tex"]


def _escape_percent(text: str) -> str:
    return text.replace("%", r"\%")
