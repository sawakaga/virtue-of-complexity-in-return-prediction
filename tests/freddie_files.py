"""Writes small Freddie Mac files in the exact on-disk format.

Pipe delimited, no header, one field per layout column. Loss amounts are
chosen so that every LGD can be checked by hand.
"""

from __future__ import annotations

from pathlib import Path

from voc.freddie import (
    ORIGINATION_COLUMNS_CURRENT,
    ORIGINATION_COLUMNS_LEGACY,
    PERFORMANCE_COLUMNS_CURRENT,
    PERFORMANCE_COLUMNS_LEGACY,
)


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


def _perf_history(
    loan_id: str, *, months: int, start: int = 200603, unpaid: int = 3, **last
) -> list[dict]:
    """`months` ordinary records, then one terminal record built from `last`.

    The borrower misses the last `unpaid` instalments.
    """
    rows = []
    period = start
    for age in range(months):
        rows.append(
            {
                "loan_id": loan_id,
                "period": period,
                "current_upb": 190000,
                "delinquency_status": str(max(0, age - months + unpaid + 1)),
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
                "ddlpi": rows[-unpaid - 1]["period"],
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


def write_vintage(root: Path, year: int, layout: str, *, perf_name: str = "perf") -> None:
    orig_cols = ORIGINATION_COLUMNS_CURRENT if layout == "current" else ORIGINATION_COLUMNS_LEGACY
    perf_cols = PERFORMANCE_COLUMNS_CURRENT if layout == "current" else PERFORMANCE_COLUMNS_LEGACY
    yy = str(year)[2:]
    start = year * 100 + 3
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
            start=start,
            months=24,
            unpaid=5,
            zero_balance_code="09",
            **_loss_fields(REO, layout, disclosed=REO_LOSS),
        ),
        # Short sale with Actual Loss missing: recomputed from components.
        *_perf_history(
            ids["SHORT"],
            start=start,
            months=12,
            unpaid=1,
            zero_balance_code="03",
            **_loss_fields(SHORT, layout, disclosed=None),
        ),
        # Prepaid: not a credit event.
        *_perf_history(
            ids["PREPAY"], start=start, months=6, zero_balance_code="01", zero_balance_removal_upb=1
        ),
        # Credit event, but a defect settlement: loss fields null by design.
        *_perf_history(
            ids["DEFECT"],
            start=start,
            months=10,
            zero_balance_code="09",
            defect_settlement_date=200801,
            zero_balance_removal_upb=90_000,
        ),
        # Disposed near the cutoff: no Actual Loss and no sale proceeds yet.
        *_perf_history(
            ids["RECENT"],
            start=start,
            months=8,
            zero_balance_code="03",
            zero_balance_removal_upb=80_000,
        ),
    ]
    folder = root / f"sample_{year}"
    folder.mkdir(parents=True)
    _write(folder / f"sample_orig_{year}.txt", orig_cols, orig_rows)
    _write(folder / f"sample_{perf_name}_{year}.txt", perf_cols, perf_rows)
