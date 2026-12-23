"""State house prices and unemployment, read at each loan's default month.

Sources, both US government statistics that may be redistributed:
- FHFA House Price Index, all-transactions, by state, quarterly, not
  seasonally adjusted.
- BLS Local Area Unemployment Statistics, state unemployment rate, monthly,
  seasonally adjusted.

`voc data macro` stores them as two small tidy CSV files in data/macro/.
Everything joined to a loan is dated at or before its default month, never at
its resolution. The published series are today's revised values, not the
first releases a bank would have seen in real time.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from voc.data import project_root
from voc.freddie import add_months

HPI_URL = "https://www.fhfa.gov/hpi/download/quarterly_datasets/hpi_at_state.csv"
UNEMPLOYMENT_URL = "https://download.bls.gov/pub/time.series/la/la.data.3.AllStatesS"
HPI_FILE = "fhfa_hpi_state.csv"
UNEMPLOYMENT_FILE = "bls_unemployment_state.csv"

# The first instalment falls due about two months after the loan is granted.
MONTHS_ORIGINATION_TO_FIRST_PAYMENT = 2

# BLS names states by FIPS code.
_FIPS = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT",
    "10": "DE", "11": "DC", "12": "FL", "13": "GA", "15": "HI", "16": "ID", "17": "IL",
    "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME", "24": "MD",
    "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO", "30": "MT", "31": "NE",
    "32": "NV", "33": "NH", "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND",
    "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD",
    "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV",
    "55": "WI", "56": "WY", "72": "PR",
}  # fmt: skip


def parse_hpi(text: str) -> pd.DataFrame:
    """FHFA's headerless "state, year, quarter, index" file as state, quarter, hpi.

    `quarter` is written as the yyyymm of its first month.
    """
    raw = pd.read_csv(io.StringIO(text), header=None)
    looks_right = raw.shape[1] == 4 and raw[0].astype(str).str.fullmatch("[A-Z]{2}").all()
    if not (looks_right and raw[2].isin([1, 2, 3, 4]).all()):
        raise ValueError("unexpected FHFA file layout; expected state, year, quarter, index")
    return pd.DataFrame(
        {
            "state": raw[0],
            "quarter": raw[1] * 100 + 3 * raw[2] - 2,
            "hpi": pd.to_numeric(raw[3], errors="coerce"),
        }
    )


def parse_unemployment(text: str) -> pd.DataFrame:
    """State unemployment rates from the BLS flat file as state, month, rate.

    Series ids read LAS + ST<fips>00000000000 + 03, where S is seasonally
    adjusted and 03 is the unemployment rate. Period M13 is the annual mean.
    """
    raw = pd.read_csv(io.StringIO(text), sep="\t", dtype=str)
    raw.columns = raw.columns.str.strip()
    series = raw["series_id"].str.strip()
    period = raw["period"].str.strip()
    keep = series.str.fullmatch(r"LASST\d{2}0{11}03") & period.between("M01", "M12")
    raw, series, period = raw[keep], series[keep], period[keep]
    return pd.DataFrame(
        {
            "state": series.str[5:7].map(_FIPS),
            "month": raw["year"].astype(int) * 100 + period.str[1:].astype(int),
            "unemployment": pd.to_numeric(raw["value"].str.strip(), errors="coerce"),
        }
    ).dropna(ignore_index=True)


def resolve_macro_dir(macro_dir: Path | str | None = None) -> Path:
    return Path(macro_dir) if macro_dir is not None else project_root() / "data" / "macro"


def prepare_macro(
    unemployment_file: Path | str,
    *,
    hpi_file: Path | str | None = None,
    macro_dir: Path | str | None = None,
) -> list[Path]:
    """Store both sources as tidy CSV files.

    BLS does not allow scripted downloads, so its file is saved by hand from
    UNEMPLOYMENT_URL. House prices are downloaded unless a file is given.
    """
    # Parse both before writing, so that a wrong file leaves nothing half done.
    unemployment = parse_unemployment(Path(unemployment_file).read_text(encoding="utf-8"))
    hpi = parse_hpi(Path(hpi_file).read_text(encoding="utf-8") if hpi_file else _download(HPI_URL))

    folder = resolve_macro_dir(macro_dir)
    folder.mkdir(parents=True, exist_ok=True)
    hpi.to_csv(folder / HPI_FILE, index=False)
    unemployment.to_csv(folder / UNEMPLOYMENT_FILE, index=False)
    return [folder / HPI_FILE, folder / UNEMPLOYMENT_FILE]


def _download(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "voc-research-script"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read().decode("utf-8")


def read_macro(macro_dir: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(house prices, unemployment) from the stored files."""
    folder = resolve_macro_dir(macro_dir)
    if not (folder / HPI_FILE).exists() or not (folder / UNEMPLOYMENT_FILE).exists():
        raise FileNotFoundError(f"no macro data in {folder}; run `voc data macro` first")
    return pd.read_csv(folder / HPI_FILE), pd.read_csv(folder / UNEMPLOYMENT_FILE)


def add_macro(
    defaults: pd.DataFrame, hpi: pd.DataFrame, unemployment: pd.DataFrame
) -> pd.DataFrame:
    """Defaults with house-price growth, unemployment and current LTV at default.

    hpi_change       % change of the state index from origination to default
    unemployment_at_default   state rate in the default month, %
    current_ltv      balance at default over the indexed house value, %:
                     original LTV x (balance / original balance) / HPI growth
    States without a series (Guam, Virgin Islands) get missing values.
    """
    state = defaults["property_state"].str.strip()
    origination = add_months(defaults["first_payment_date"], -MONTHS_ORIGINATION_TO_FIRST_PAYMENT)
    hpi_by_quarter = hpi.set_index(["state", "quarter"])["hpi"]
    rate_by_month = unemployment.set_index(["state", "month"])["unemployment"]

    growth = _lookup(hpi_by_quarter, state, _quarter_start(defaults["default_date"])) / _lookup(
        hpi_by_quarter, state, _quarter_start(origination)
    )
    remaining = defaults["upb_at_default"] / defaults["orig_upb"]
    return defaults.assign(
        hpi_change=(growth - 1.0) * 100.0,
        unemployment_at_default=_lookup(rate_by_month, state, defaults["default_date"]),
        current_ltv=defaults["orig_ltv"] * remaining / growth,
    )


def _quarter_start(dates: pd.Series) -> pd.Series:
    """yyyymm of the first month of the quarter that contains each date."""
    return dates - (dates % 100 - 1) % 3


def _lookup(series: pd.Series, state: pd.Series, date: pd.Series) -> np.ndarray:
    """Values of a (state, date)-indexed series; NaN where there is none."""
    keys = pd.MultiIndex.from_arrays([state, date.astype("Int64").fillna(0).astype("int64")])
    return series.reindex(keys).to_numpy(dtype=np.float64)
