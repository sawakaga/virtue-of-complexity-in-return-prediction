"""A made-up table of defaulted loans with the columns of `load_defaults`."""

from pathlib import Path

import numpy as np
import pandas as pd

from voc.freddie import add_months
from voc.lgd_data import CACHE_FILE


def synthetic_defaults(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Random loans whose LGD rises with LTV and falls with the balance."""
    rng = np.random.default_rng(seed)
    orig_upb = np.exp(rng.normal(11.8, 0.5, n)).round(-3)
    orig_ltv = rng.integers(40, 98, n).astype(float)
    default_upb = orig_upb * rng.uniform(0.6, 1.0, n)
    lgd = 0.45 + 0.008 * (orig_ltv - 70) - 0.15 * np.log(orig_upb / 130_000)
    lgd = lgd + rng.normal(0, 0.2, n)
    vintage = rng.integers(2000, 2010, n)
    default_date = pd.Series(vintage * 100 + rng.integers(1, 13, n))
    default_date = add_months(default_date, 30)
    months = pd.Series(rng.integers(1, 60, n))
    index = (default_date // 100) * 12 + default_date % 100 - 1 + months
    table = pd.DataFrame(
        {
            "zero_balance_code": rng.choice(["02", "03", "09", "15"], n),
            "default_date": default_date,
            "months_to_resolution": months,
            "resolution_date": (index // 12) * 100 + index % 12 + 1,
            "vintage": vintage,
            "lgd": lgd,
            "loss": lgd * default_upb,
            "default_upb": default_upb,
            "delinquent_accrued_interest": 0.05 * default_upb,
            "total_expenses": 0.15 * default_upb,
            "net_sale_proceeds": (lgd - 1.15) * default_upb,
            "mi_recoveries": -0.05 * default_upb,
            "non_mi_recoveries": 0.0,
            "loan_age_at_default": 30.0,
            "upb_at_default": default_upb,
            "rate_at_default": 6.0,
            "modified_before_default": rng.integers(0, 2, n).astype(float),
            "credit_score": rng.integers(580, 800, n).astype(float),
            "orig_upb": orig_upb,
            "orig_ltv": orig_ltv,
            "orig_cltv": orig_ltv,
            "orig_dti": np.where(rng.random(n) < 0.1, np.nan, rng.integers(20, 60, n)),
            "orig_interest_rate": rng.normal(6, 0.8, n),
            "orig_loan_term": 360.0,
            "mi_pct": np.where(orig_ltv > 80, 25.0, 0.0),
            "num_units": 1.0,
            "num_borrowers": rng.integers(1, 3, n).astype(float),
            "property_state": rng.choice(["CA", "FL", "TX"], n),
            "occupancy_status": rng.choice(["P", "I", "S"], n),
            "channel": rng.choice(["R", "B", "C", "T"], n),
            "loan_purpose": rng.choice(["P", "C", "N"], n),
            "property_type": rng.choice(["SF", "PU", "CO"], n),
            "first_time_homebuyer": rng.choice(["Y", "N"], n),
            "amortization_type": "FRM",
        }
    )
    table["loan_id"] = [f"L{i:05d}" for i in range(n)]
    order = ["resolution_date", "loan_id"]
    return table.sort_values(order).set_index("loan_id")


def write_synthetic_cache(data_dir: Path, n: int = 600, seed: int = 0) -> Path:
    """Store the made-up loans where `read_defaults` looks for the real ones."""
    path = data_dir / CACHE_FILE
    path.parent.mkdir(parents=True)
    synthetic_defaults(n, seed).to_parquet(path)
    return data_dir
