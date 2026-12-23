"""Freddie Mac Single-Family Loan-Level Dataset: loader, realized LGD, features.

Reads the SFLLD *sample* files (one origination and one monthly performance
file per vintage year), finds loans that ended in a credit event, computes
realized loss given default, and returns one table with one row per
defaulted loan. `design_matrix` turns that table into model features.

File format (General User Guide, Release 48, October 2026): pipe-delimited,
no header row. The guide lists the fields in file order; this module names
columns by that order. Two layouts are in circulation and are told apart by
their column count, so older downloads keep working:

- current (2026): origination 31 fields, performance 35 fields. Servicer
  Name and the MI Cancellation Indicator moved from the origination file to
  the performance file; VantageScore 4.0 was added to origination.
- legacy (pre-2026): origination 32 fields, performance 32 fields.

The sign convention of the loss components also changed between layouts,
which matters for recomputing the loss (see `_recompute_loss`). The disclosed
`actual_loss` field is used when it is present; the recomputation is the
fallback and a cross-check.

Nothing here downloads data: the files need a Clarity login and their terms
forbid redistribution. Put them under `data/freddie-mac/` (gitignored).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from voc.data import project_root

FREDDIE_DIR_NAME = "freddie-mac"

ORIGINATION_COLUMNS_CURRENT = [
    "credit_score",
    "first_payment_date",
    "first_time_homebuyer",
    "maturity_date",
    "msa",
    "mi_pct",
    "num_units",
    "occupancy_status",
    "orig_cltv",
    "orig_dti",
    "orig_upb",
    "orig_ltv",
    "orig_interest_rate",
    "channel",
    "prepayment_penalty",
    "amortization_type",
    "property_state",
    "property_type",
    "postal_code",
    "loan_id",
    "loan_purpose",
    "orig_loan_term",
    "num_borrowers",
    "seller_name",
    "super_conforming",
    "pre_harp_loan_id",
    "program_indicator",
    "harp_indicator",
    "property_valuation_method",
    "interest_only",
    "vantage_score",
]

ORIGINATION_COLUMNS_LEGACY = [
    *ORIGINATION_COLUMNS_CURRENT[:24],
    "servicer_name",
    *ORIGINATION_COLUMNS_CURRENT[24:30],
    "mi_cancellation",
]

PERFORMANCE_COLUMNS_LEGACY = [
    "loan_id",
    "period",
    "current_upb",
    "delinquency_status",
    "loan_age",
    "remaining_months",
    "defect_settlement_date",
    "modification_flag",
    "zero_balance_code",
    "zero_balance_date",
    "current_interest_rate",
    "non_interest_bearing_upb",
    "ddlpi",
    "mi_recoveries",
    "net_sale_proceeds",
    "non_mi_recoveries",
    "total_expenses",
    "legal_costs",
    "maintenance_costs",
    "taxes_and_insurance",
    "misc_expenses",
    "actual_loss",
    "cumulative_mod_cost",
    "step_modification",
    "payment_deferral",
    "eltv",
    "zero_balance_removal_upb",
    "delinquent_accrued_interest",
    "disaster_delinquency",
    "borrower_assistance",
    "current_month_mod_cost",
    "interest_bearing_upb",
]

PERFORMANCE_COLUMNS_CURRENT = [
    *PERFORMANCE_COLUMNS_LEGACY,
    "mi_cancellation",
    "servicer_name",
    "bankruptcy_cramdown_costs",
]

_ORIGINATION_LAYOUTS = {
    len(ORIGINATION_COLUMNS_CURRENT): ORIGINATION_COLUMNS_CURRENT,
    len(ORIGINATION_COLUMNS_LEGACY): ORIGINATION_COLUMNS_LEGACY,
}
_PERFORMANCE_LAYOUTS = {
    len(PERFORMANCE_COLUMNS_CURRENT): ("current", PERFORMANCE_COLUMNS_CURRENT),
    len(PERFORMANCE_COLUMNS_LEGACY): ("legacy", PERFORMANCE_COLUMNS_LEGACY),
}

# Zero Balance Codes for which Freddie Mac computes Actual Loss: third-party
# sale (02), short sale or charge-off (03), REO disposition (09) and whole
# loan sale (15). 01 is prepaid/matured, 16 reperforming securitization,
# 96 a defect settlement (loss fields are null by design).
CREDIT_EVENT_CODES = ("02", "03", "09", "15")

# Defaults with a smaller removal UPB are dropped (see compute_realized_lgd).
MIN_DEFAULT_UPB = 1_000.0

# Performance fields that the LGD and the at-default features need; reading
# only these keeps a multi-million-row year file manageable.
_PERF_USECOLS = [
    "loan_id",
    "period",
    "current_upb",
    "delinquency_status",
    "loan_age",
    "zero_balance_code",
    "zero_balance_date",
    "defect_settlement_date",
    "current_interest_rate",
    "modification_flag",
    "eltv",
    "mi_recoveries",
    "net_sale_proceeds",
    "non_mi_recoveries",
    "total_expenses",
    "actual_loss",
    "zero_balance_removal_upb",
    "delinquent_accrued_interest",
    "ddlpi",
]

LOSS_COMPONENTS = [
    "mi_recoveries",
    "net_sale_proceeds",
    "non_mi_recoveries",
    "total_expenses",
    "delinquent_accrued_interest",
]

# Sentinel codes meaning "not available", per field (User Guide value lists).
_NUMERIC_SENTINELS = {
    "credit_score": [9999],
    "vantage_score": [9999],
    "mi_pct": [999],
    "num_units": [99],
    "orig_cltv": [999],
    "orig_dti": [999],
    "orig_ltv": [999],
    "num_borrowers": [99],
    "eltv": [999],
}

ORIGINATION_NUMERIC_FEATURES = [
    "credit_score",
    "orig_ltv",
    "orig_cltv",
    "orig_dti",
    "orig_interest_rate",
    "log_orig_upb",
    "orig_loan_term",
    "mi_pct",
    "num_units",
    "num_borrowers",
]

ORIGINATION_CATEGORICAL_FEATURES = {
    "occupancy_status": ["P", "I", "S"],
    "channel": ["R", "B", "C", "T"],
    "loan_purpose": ["P", "C", "N", "R"],
    "property_type": ["SF", "PU", "CO", "CP", "MH"],
    "first_time_homebuyer": ["Y"],
    "amortization_type": ["ARM"],
}

DEFAULT_NUMERIC_FEATURES = [
    "loan_age_at_default",
    "rate_at_default",
    "modified_before_default",
    "log_upb_at_default",
]

# Added to the table by voc.macro.add_macro; optional.
MACRO_FEATURES = ["current_ltv", "hpi_change", "unemployment_at_default"]

# A loan is in default once three instalments are unpaid (90 days past due).
MONTHS_UNPAID_AT_DEFAULT = 3


# --------------------------------------------------------------------------
# File discovery and raw reads
# --------------------------------------------------------------------------


def resolve_freddie_dir(data_dir: Path | str | None = None) -> Path:
    path = Path(data_dir) if data_dir is not None else project_root() / "data" / FREDDIE_DIR_NAME
    if not path.is_dir():
        raise FileNotFoundError(
            f"Freddie Mac data directory not found: {path}. See the README section "
            "'Freddie Mac loan-level data' for where to put the downloaded files."
        )
    return path


_FILE_KINDS = (
    # (origination glob, performance-name candidates for a given stem suffix)
    ("sample_orig_*.txt", "sample_orig_", ("sample_perf_", "sample_svcg_")),
    ("historical_data_[0-9]*.txt", "historical_data_", ("historical_data_time_",)),
)


def find_sample_files(data_dir: Path | str | None = None) -> list[tuple[Path, Path]]:
    """(origination, performance) file pairs, sorted, searched recursively.

    Sample files: sample_orig_YYYY.txt with sample_perf_YYYY.txt (or the
    legacy sample_svcg_YYYY.txt). Full Standard Dataset files, one pair per
    quarter: historical_data_YYYYQn.txt with historical_data_time_YYYYQn.txt.
    Each unzipped folder can stay as it is.
    """
    root = resolve_freddie_dir(data_dir)
    pairs = []
    for pattern, orig_prefix, perf_prefixes in _FILE_KINDS:
        for orig in sorted(root.rglob(pattern)):
            suffix = orig.stem.removeprefix(orig_prefix)
            candidates = [orig.with_name(f"{prefix}{suffix}.txt") for prefix in perf_prefixes]
            perf = next((c for c in candidates if c.exists()), None)
            if perf is None:
                raise FileNotFoundError(f"no performance file next to {orig}")
            pairs.append((orig, perf))
    if not pairs:
        raise FileNotFoundError(
            f"no sample_orig_YYYY.txt or historical_data_YYYYQn.txt files under {root}"
        )
    return sorted(pairs)


def vintage_year(path: Path) -> int:
    """Vintage year from a SFLLD file name (first four-digit run)."""
    match = re.search(r"(19|20)\d{2}", path.name)
    if match is None:
        raise ValueError(f"no vintage year in {path.name}")
    return int(match.group(0))


def _count_fields(path: Path) -> int:
    with path.open("r", encoding="latin-1") as handle:
        first = handle.readline().rstrip("\r\n")
    if not first:
        raise ValueError(f"{path} is empty")
    return first.count("|") + 1


def _layout_for(path: Path, layouts: dict) -> object:
    n_fields = _count_fields(path)
    if n_fields not in layouts:
        raise ValueError(
            f"{path.name}: {n_fields} pipe-delimited fields, expected one of "
            f"{sorted(layouts)}. The SFLLD layout may have changed; check the "
            "file layout on Freddie Mac's SFLLD page."
        )
    return layouts[n_fields]


def _to_numeric(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    for col in columns:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")


def read_origination(path: Path | str) -> pd.DataFrame:
    """Origination file with named columns, sentinels replaced by NaN."""
    path = Path(path)
    columns = _layout_for(path, _ORIGINATION_LAYOUTS)
    frame = pd.read_csv(path, sep="|", header=None, names=columns, dtype=str, encoding="latin-1")
    numeric = [
        "credit_score",
        "vantage_score",
        "mi_pct",
        "num_units",
        "orig_cltv",
        "orig_dti",
        "orig_upb",
        "orig_ltv",
        "orig_interest_rate",
        "orig_loan_term",
        "num_borrowers",
        "first_payment_date",
    ]
    _to_numeric(frame, numeric)
    _replace_sentinels(frame)
    return frame


def credit_event_loan_ids(
    path: Path | str,
    *,
    credit_event_codes: Iterable[str] = CREDIT_EVENT_CODES,
    chunksize: int = 2_000_000,
) -> set[str]:
    """Loans whose performance history ends in a credit event (first pass).

    Reads two columns in chunks, so even a multi-GB full-dataset file costs
    little memory; `read_performance` then loads only these loans.
    """
    path = Path(path)
    _, columns = _layout_for(path, _PERFORMANCE_LAYOUTS)
    codes = set(credit_event_codes)
    ids: set[str] = set()
    reader = pd.read_csv(
        path,
        sep="|",
        header=None,
        names=columns,
        usecols=["loan_id", "zero_balance_code"],
        dtype=str,
        encoding="latin-1",
        chunksize=chunksize,
    )
    for chunk in reader:
        zb = chunk["zero_balance_code"].str.strip().str.zfill(2)
        ids.update(chunk.loc[zb.isin(codes), "loan_id"])
    return ids


def read_performance(
    path: Path | str,
    *,
    loan_ids: set[str] | None = None,
    chunksize: int = 2_000_000,
) -> tuple[pd.DataFrame, str]:
    """Performance file restricted to the fields this module uses.

    Returns the frame and the layout name ("current" or "legacy"), which
    decides the sign convention of the loss components. Non-numeric amounts
    (older files used letter codes in Net Sale Proceeds, e.g. "C" for
    covered or "U" for unknown) become NaN. With `loan_ids`, the file is
    read in chunks and only those loans' rows are kept.
    """
    path = Path(path)
    layout, columns = _layout_for(path, _PERFORMANCE_LAYOUTS)
    reader = pd.read_csv(
        path,
        sep="|",
        header=None,
        names=columns,
        usecols=_PERF_USECOLS,
        dtype=str,
        encoding="latin-1",
        chunksize=chunksize,
    )
    parts = [
        chunk if loan_ids is None else chunk[chunk["loan_id"].isin(loan_ids)] for chunk in reader
    ]
    frame = pd.concat(parts, ignore_index=True)
    frame["zero_balance_code"] = frame["zero_balance_code"].str.strip().str.zfill(2)
    numeric = [
        "period",
        "current_upb",
        "loan_age",
        "zero_balance_date",
        "ddlpi",
        "current_interest_rate",
        "eltv",
        "actual_loss",
        "zero_balance_removal_upb",
        *LOSS_COMPONENTS,
    ]
    _to_numeric(frame, numeric)
    # "RA" (REO acquisition) and "XX" (not available) are not month counts.
    frame["months_delinquent"] = pd.to_numeric(frame["delinquency_status"], errors="coerce")
    _replace_sentinels(frame)
    return frame, layout


def _replace_sentinels(frame: pd.DataFrame) -> None:
    for col, codes in _NUMERIC_SENTINELS.items():
        if col in frame:
            frame[col] = frame[col].mask(frame[col].isin(codes))


# --------------------------------------------------------------------------
# Realized loss
# --------------------------------------------------------------------------


def _recompute_loss(disposal: pd.DataFrame, layout: str) -> pd.Series:
    """Actual loss rebuilt from its components.

    Current layout (User Guide Release 48): recoveries are negative and
    expenses positive, so every component is ADDED:
        loss = (ZB removal UPB + NSP) + DAI + expenses + MI rec + non-MI rec.
    Legacy layout: proceeds and recoveries were positive and expenses
    negative, so the same economic identity reads
        loss = (ZB removal UPB - NSP) + DAI - expenses - MI rec - non-MI rec.
    Missing components count as zero; a missing removal UPB gives NaN.
    """
    parts = disposal[LOSS_COMPONENTS].fillna(0.0)
    sign = 1.0 if layout == "current" else -1.0
    return (
        disposal["zero_balance_removal_upb"]
        + sign * parts["net_sale_proceeds"]
        + parts["delinquent_accrued_interest"]
        + sign * parts["total_expenses"]
        + sign * parts["mi_recoveries"]
        + sign * parts["non_mi_recoveries"]
    )


def compute_realized_lgd(
    perf: pd.DataFrame,
    layout: str,
    *,
    credit_event_codes: Iterable[str] = CREDIT_EVENT_CODES,
    min_default_upb: float = MIN_DEFAULT_UPB,
) -> pd.DataFrame:
    """One row per loan that ended in a credit event, with its LGD.

    LGD = loss / default UPB, where default UPB is the Zero Balance Removal
    UPB of the disposition record. Loss is the disclosed Actual Loss where
    present, else the recomputed loss (`loss_source` says which). Loans with
    a defect settlement date are excluded: Freddie Mac nulls their loss
    fields by design. Loans disposed within three months of the performance
    cutoff have a null Actual Loss and incomplete components, so they are
    excluded unless every component needed for the recomputation is there.

    Loans whose default UPB is below `min_default_upb` are dropped: on the
    R48 samples a few charge-offs carry a removal UPB of cents to a few
    hundred dollars against thousands in loss, giving LGDs up to 6.6e5.

    LGD is otherwise left uncapped (it can be negative after MI and other recoveries,
    or above 1 with large expenses); clip downstream if the model needs it.
    Also returns the loss components, the default month and the loan's state
    in that month (see `_state_at_default`).
    """
    codes = set(credit_event_codes)
    perf = perf.sort_values(["loan_id", "period"], kind="stable")

    terminal = perf[perf["zero_balance_code"].isin(codes)]
    terminal = terminal[terminal["defect_settlement_date"].isna()]
    terminal = terminal.drop_duplicates("loan_id", keep="last").set_index("loan_id")

    recomputed = _recompute_loss(terminal, layout)
    disclosed = terminal["actual_loss"]
    loss = disclosed.where(disclosed.notna(), recomputed)
    # A recomputed loss counts only when the guide's key components exist.
    complete = terminal["net_sale_proceeds"].notna() & terminal["zero_balance_removal_upb"].notna()
    usable = disclosed.notna() | complete
    default_upb = terminal["zero_balance_removal_upb"]
    usable &= default_upb >= max(min_default_upb, np.finfo(float).tiny)

    # Stored in the current layout's convention: costs positive, recoveries negative.
    sign = 1.0 if layout == "current" else -1.0
    signed_components = {
        name: terminal[name] * (1.0 if name == "delinquent_accrued_interest" else sign)
        for name in LOSS_COMPONENTS
    }

    out = pd.DataFrame(
        {
            "zero_balance_code": terminal["zero_balance_code"],
            "resolution_date": terminal["zero_balance_date"],
            "default_upb": default_upb,
            "loss": loss,
            "loss_recomputed": recomputed,
            "loss_source": np.where(disclosed.notna(), "disclosed", "recomputed"),
            **signed_components,
            "last_paid_date": terminal["ddlpi"],
        }
    )
    out["lgd"] = out["loss"] / out["default_upb"]
    out = out[usable].copy()

    default_date = add_months(out["last_paid_date"], MONTHS_UNPAID_AT_DEFAULT)
    default_date = default_date.where(
        ~(default_date > out["resolution_date"]), out["resolution_date"]
    )
    # A few records have the last payment after the disposition: unknown timing.
    out["default_date"] = default_date.where(out["last_paid_date"] <= out["resolution_date"])
    out["months_to_resolution"] = months_between(out["default_date"], out["resolution_date"])
    out = out.join(_state_at_default(perf, out["default_date"]))
    dates = ["resolution_date", "last_paid_date", "default_date", "months_to_resolution"]
    return out.astype(dict.fromkeys(dates, "Int64"))


def _state_at_default(perf: pd.DataFrame, default_date: pd.Series) -> pd.DataFrame:
    """The loan's last monthly record up to and including its default month.

    Later records must not be used as features: how long a loan stays
    delinquent and what is modified during the workout are part of the
    outcome, unknown when the loan defaults.
    """
    known = perf[perf["zero_balance_code"].isna()]
    known = known[known["period"] <= known["loan_id"].map(default_date)]
    grouped = known.groupby("loan_id", sort=False)
    last = grouped.tail(1).set_index("loan_id")
    modified = known["modification_flag"].isin(["Y", "P"]).astype(np.float64)
    return pd.DataFrame(
        {
            "loan_age_at_default": last["loan_age"],
            "upb_at_default": last["current_upb"],
            "rate_at_default": last["current_interest_rate"],
            "eltv_at_default": grouped["eltv"].last(),  # last non-missing
            "modified_before_default": modified.groupby(known["loan_id"]).max(),
        }
    )


def add_months(dates: pd.Series, months: int) -> pd.Series:
    """Shift a yyyymm column by a number of months."""
    index = (dates // 100) * 12 + (dates % 100 - 1) + months
    return (index // 12) * 100 + index % 12 + 1


def months_between(start: pd.Series, end: pd.Series) -> pd.Series:
    """Whole months from one yyyymm column to another."""
    return (end // 100 - start // 100) * 12 + (end % 100 - start % 100)


# --------------------------------------------------------------------------
# One table of defaulted loans, and the model features built from it
# --------------------------------------------------------------------------


def load_defaults(
    data_dir: Path | str | None = None, *, years: Iterable[int] | None = None
) -> pd.DataFrame:
    """Every defaulted loan with an LGD, indexed by loan id, oldest resolution first.

    Columns: the output of `compute_realized_lgd`, the origination fields and
    `vintage`. Works on sample files and on Full Standard Dataset files. Each
    performance file is scanned twice: once for the loans that end in a
    credit event, then for those loans' histories only, so memory scales
    with the number of defaults rather than the file size.
    """
    wanted = None if years is None else {int(y) for y in years}
    parts = []
    for orig_path, perf_path in find_sample_files(data_dir):
        if wanted is not None and vintage_year(orig_path) not in wanted:
            continue
        ids = credit_event_loan_ids(perf_path)
        defaults = compute_realized_lgd(*read_performance(perf_path, loan_ids=ids))
        orig = read_origination(orig_path).drop_duplicates("loan_id").set_index("loan_id")
        parts.append(defaults.join(orig, how="inner").assign(vintage=vintage_year(orig_path)))
    if not parts:
        raise FileNotFoundError(f"no sample files for years {sorted(wanted or [])}")
    table = pd.concat(parts)
    return table.iloc[np.lexsort((table.index.to_numpy(), table["resolution_date"].to_numpy()))]


def numeric_features(defaults: pd.DataFrame) -> list[str]:
    """Names of the numeric features this table can provide."""
    macro = [column for column in MACRO_FEATURES if column in defaults]
    return ORIGINATION_NUMERIC_FEATURES + DEFAULT_NUMERIC_FEATURES + macro


def design_matrix(defaults: pd.DataFrame) -> pd.DataFrame:
    """Model features of defaulted loans, float64, all known at the default date.

    Origination numerics, one-hot origination categoricals (a fixed level
    list, so every sample gets the same columns), the at-default state, the
    macro variables if the table has them, and the vintage. Numeric gaps stay NaN and get a `<column>_missing` flag;
    filling them needs training-sample statistics, so it belongs to the
    experiment, not here.
    """
    source = defaults.assign(
        log_orig_upb=_log_positive(defaults["orig_upb"]),
        log_upb_at_default=_log_positive(defaults["upb_at_default"]),
    )
    features = source[numeric_features(defaults)].astype(np.float64)
    for column in list(features.columns):
        if features[column].isna().any():
            features[f"{column}_missing"] = features[column].isna().astype(np.float64)
    for column, levels in ORIGINATION_CATEGORICAL_FEATURES.items():
        values = source[column].astype(str).str.strip()
        for level in levels:
            features[f"{column}_{level}"] = (values == level).astype(np.float64)
    features["vintage"] = source["vintage"].astype(np.float64)
    return features


def _log_positive(values: pd.Series) -> pd.Series:
    return np.log(values.where(values > 0))
