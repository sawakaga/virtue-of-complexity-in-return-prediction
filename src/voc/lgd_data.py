"""The cached table of Freddie Mac defaults that every LGD step starts from.

Reading the raw files takes minutes; the parquet cache takes a moment. It
holds loan-level data under Freddie Mac's terms, so it lives next to the raw
files in the gitignored data folder and must not be shared.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from voc.freddie import add_months, load_defaults, resolve_freddie_dir
from voc.macro import add_macro, read_macro

CACHE_FILE = Path("processed") / "defaults.parquet"


def build_defaults_cache(
    data_dir: Path | str | None = None,
    *,
    macro_dir: Path | str | None = None,
    with_macro: bool = True,
) -> Path:
    """Read the raw files once and store one row per defaulted loan."""
    path = resolve_freddie_dir(data_dir) / CACHE_FILE
    macro = read_macro(macro_dir) if with_macro else None  # fail before the slow part
    defaults = load_defaults(data_dir)
    if macro is not None:
        defaults = add_macro(defaults, *macro)
    path.parent.mkdir(exist_ok=True)
    defaults.to_parquet(path)
    return path


def read_defaults(data_dir: Path | str | None = None) -> pd.DataFrame:
    """The cached defaults, exactly as they were built."""
    path = resolve_freddie_dir(data_dir) / CACHE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist yet; run `voc data lgd` first")
    return pd.read_parquet(path)


def propose_default_cutoff(
    defaults: pd.DataFrame, *, coverage: float = 0.9, follow_up_months: int = 120
) -> tuple[int, float]:
    """Last default month whose workouts are nearly all finished, and why.

    Only resolved loans have a loss, so recent defaults are represented by
    their fast workouts alone, which have lower LGDs (Gürtler et al., 2023).
    How long a workout takes is measured on defaults that have been followed
    for `follow_up_months`, since recent ones show only short durations.
    Returns the yyyymm cutoff and the `coverage` quantile of the duration.
    """
    known = defaults.dropna(subset=["default_date"])
    data_end = known["resolution_date"].max()
    old_enough = add_months(known["default_date"], follow_up_months) <= data_end
    if not old_enough.any():
        raise ValueError(f"no default was followed for {follow_up_months} months")
    months = float(known.loc[old_enough, "months_to_resolution"].quantile(coverage))
    cutoff = add_months(pd.Series([data_end]), -round(months)).iloc[0]
    return int(cutoff), months
