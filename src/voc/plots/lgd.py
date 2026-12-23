"""Figures of the defaulted loans and of LGD forecasts, one function per figure.

The exploratory ones take the table of `voc.lgd_data.read_defaults`; all return a
matplotlib Figure. "LGD" is the thesis target, clipped to [0, 1], unless a
label says raw.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from voc.plots.complexity import power_label
from voc.plots.style import CATEGORICAL, INK, MUTED, TEXT_WIDTH, THESIS_STYLE, ordinal_colors

BLUE, ORANGE, RED = CATEGORICAL[0], CATEGORICAL[1], "#c9302f"

RESOLUTION_TYPES = {
    "02": "Third-party sale",
    "03": "Short sale or charge-off",
    "09": "REO sale",
    "15": "Whole-loan sale",
}

DRIVERS = {
    # column: (axis label, unit)
    "orig_ltv": ("Original LTV (%)", 1.0),
    "credit_score": ("Credit score", 1.0),
    "loan_age_at_default": ("Loan age at default (months)", 1.0),
    "orig_upb": ("Original balance (thousand USD)", 1e3),
    "mi_pct": ("Mortgage insurance coverage (%)", 1.0),
    "orig_interest_rate": ("Original interest rate (%)", 1.0),
}

MACRO_DRIVERS = {
    "current_ltv": ("Current LTV at default (%)", 1.0),
    "hpi_change": ("House price change (%)", 1.0),
    "unemployment_at_default": ("Unemployment at default (%)", 1.0),
}

# Most loans have no mortgage insurance, so quantiles cannot separate them.
FIXED_BINS = {"mi_pct": [-1.0, 0.0, 15.0, 25.0, 100.0]}

LOSS_STEPS = [
    ("default_upb", "Unpaid\nbalance"),
    ("delinquent_accrued_interest", "Unpaid\ninterest"),
    ("total_expenses", "Costs"),
    ("net_sale_proceeds", "Sale\nproceeds"),
    ("mi_recoveries", "Mortgage\ninsurance"),
    ("non_mi_recoveries", "Other\nrecoveries"),
]


def target(defaults: pd.DataFrame) -> pd.Series:
    """The thesis target: LGD clipped to [0, 1]."""
    return defaults["lgd"].clip(0.0, 1.0)


def binned_mean(values: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Mean, half-width of its 95% confidence interval and count, per group."""
    stats = values.groupby(groups, observed=True).agg(["mean", "std", "count"])
    stats["ci"] = 1.96 * stats["std"].fillna(0.0) / np.sqrt(stats["count"])
    return stats[["mean", "ci", "count"]]


def _quartiles(groups) -> pd.DataFrame:
    """Columns 0.25, 0.5 and 0.75, one row per group."""
    return pd.DataFrame({q: groups.quantile(q) for q in (0.25, 0.5, 0.75)})


def plot_lgd_distribution(defaults: pd.DataFrame) -> Figure:
    """Raw LGD, with the loans that clipping moves to 0 or 1 marked."""
    raw = defaults["lgd"]
    outside = ~raw.between(0, 1)
    bins = np.arange(-0.5, 2.0001, 0.05)
    hidden = int((~raw.between(bins[0], bins[-1])).sum())
    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots()
        ax.hist(raw[~outside], bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
        ax.hist(raw[outside], bins=bins, color=ORANGE, edgecolor="white", linewidth=0.5)
        ax.axvline(raw.median(), color=INK, linestyle="--", linewidth=1.1)
        top = ax.get_ylim()[1]
        ax.text(raw.median() + 0.03, top * 0.97, f"median {raw.median():.2f}", va="top")
        ax.text(-0.5, top * 0.6, f"below 0:\n{(raw < 0).mean():.1%}")
        ax.text(1.3, top * 0.6, f"above 1:\n{(raw > 1).mean():.1%}")
        ax.set_xlabel(f"Raw LGD ({hidden} loans outside the axis)")
        ax.set_ylabel("Number of loans")
        ax.grid(axis="x", visible=False)
    return fig


def plot_lgd_by_year(
    defaults: pd.DataFrame, year: pd.Series, *, label: str, min_loans: int = 30
) -> Figure:
    """Number of loans per year above the median and middle half of their LGD."""
    groups = target(defaults).groupby(year)
    count = groups.size()
    shown = count[count >= min_loans].index  # fewer give no stable median
    quartiles = _quartiles(groups).reindex(shown)
    with plt.rc_context(THESIS_STYLE):
        fig, (top, bottom) = plt.subplots(
            2, 1, sharex=True, figsize=(TEXT_WIDTH, 4.2), height_ratios=[1, 1.6]
        )
        top.bar(count.index, count, color=BLUE, width=0.75)
        top.set_ylabel("Loans")
        bottom.fill_between(
            shown, quartiles[0.25], quartiles[0.75], color=BLUE, alpha=0.2, linewidth=0
        )
        bottom.plot(shown, quartiles[0.5], color=BLUE, marker="o", markersize=4)
        bottom.set_ylim(0, 1)
        bottom.set_ylabel("LGD: median, middle 50%")
        bottom.set_xlabel(label)
        bottom.xaxis.get_major_locator().set_params(integer=True)
    return fig


def plot_lgd_by_resolution_type(defaults: pd.DataFrame) -> Figure:
    """Box plot of LGD by how the loan was closed (zero balance code)."""
    lgd = target(defaults)
    groups = {code: lgd[defaults["zero_balance_code"] == code] for code in RESOLUTION_TYPES}
    groups = {code: values for code, values in groups.items() if len(values)}
    order = sorted(groups, key=lambda code: groups[code].median())
    names = [f"{RESOLUTION_TYPES[code]} ({code})\nn = {len(groups[code]):,}" for code in order]
    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.8))
        boxes = ax.boxplot(
            [groups[code].to_numpy() for code in order],
            orientation="horizontal",
            widths=0.5,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
        )
        plt.setp(boxes["boxes"], facecolor="#cce3fd", edgecolor=BLUE)
        plt.setp(boxes["whiskers"] + boxes["caps"], color=BLUE)
        plt.setp(boxes["medians"], color=INK, linewidth=1.8)
        ax.set_yticks(range(1, len(order) + 1), names)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("LGD (median, middle 50%, whiskers at 5% and 95%)")
    return fig


def plot_lgd_drivers(
    defaults: pd.DataFrame, drivers: dict[str, tuple[str, float]] = DRIVERS, *, bins: int = 10
) -> Figure:
    """Mean LGD across the range of each numeric driver, with 95% intervals."""
    lgd = target(defaults)
    rows = -(-len(drivers) // 3)
    with plt.rc_context(THESIS_STYLE):
        fig, axes = plt.subplots(
            rows, 3, sharey=True, squeeze=False, figsize=(TEXT_WIDTH, 2.2 * rows)
        )
        for ax, (column, (label, unit)) in zip(axes.flat, drivers.items(), strict=False):
            values = defaults[column].astype(float) / unit
            if column in FIXED_BINS:
                group = pd.cut(values, FIXED_BINS[column])
            else:  # about equal-sized groups; ties such as LTV = 80 merge groups
                group = pd.qcut(values, bins, duplicates="drop")
            stats = binned_mean(lgd, group)
            center = values.groupby(group, observed=True).mean()
            ax.errorbar(
                center, stats["mean"], yerr=stats["ci"], color=BLUE, marker="o", markersize=3.5
            )
            ax.axhline(lgd.mean(), color=MUTED, linestyle="--", linewidth=1)
            ax.set_xlabel(label, fontsize=9)
        for ax in axes.flat[len(drivers) :]:
            ax.set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("Mean LGD (95% CI)", fontsize=9)
    return fig


def plot_lgd_by_state(defaults: pd.DataFrame, *, min_loans: int = 200) -> Figure:
    """Mean LGD by state, for states with enough defaults."""
    lgd = target(defaults)
    stats = binned_mean(lgd, defaults["property_state"])
    stats = stats[stats["count"] >= min_loans].sort_values("mean")
    rows = np.arange(len(stats))
    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.19 * len(stats) + 1.0))
        ax.errorbar(stats["mean"], rows, xerr=stats["ci"], fmt="o", color=BLUE, markersize=4)
        ax.axvline(lgd.mean(), color=MUTED, linestyle="--", linewidth=1)
        ax.set_yticks(rows, [f"{s} ({n:,})" for s, n in stats["count"].items()], fontsize=8)
        ax.set_ylim(-0.7, len(stats) - 0.3)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"Mean LGD (95% CI), states with at least {min_loans} defaults")
    return fig


def plot_loss_waterfall(defaults: pd.DataFrame) -> Figure:
    """How the average loss builds up from the debt to the net loss."""
    amounts = [defaults[column].fillna(0.0).mean() / 1e3 for column, _ in LOSS_STEPS]
    ends = np.cumsum(amounts)
    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots()
        for i, (amount, end) in enumerate(zip(amounts, ends, strict=True)):
            color = ORANGE if amount > 0 else BLUE
            ax.bar(i, amount, bottom=end - amount, width=0.6, color=color)
            ax.annotate(
                f"{amount:+,.1f}",
                (i, max(end, end - amount)),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
            )
            ax.plot([i + 0.3, i + 0.7], [end, end], color=MUTED, linewidth=0.8)
        ax.bar(len(amounts), ends[-1], width=0.6, color=INK)
        ax.annotate(
            f"{ends[-1]:,.1f}",
            (len(amounts), ends[-1]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
        )
        ax.set_xticks(
            range(len(amounts) + 1), [*(name for _, name in LOSS_STEPS), "Actual\nloss"], fontsize=9
        )
        ax.margins(y=0.08)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Average per loan (thousand USD)")
    return fig


def plot_time_to_resolution(defaults: pd.DataFrame, *, cutoff: int | None = None) -> Figure:
    """Workout length: its distribution, and its quartiles by default year.

    Quartiles fall mechanically for the latest default years, because only
    their finished workouts are observed; `cutoff` (yyyymm) marks where the
    proposed sample ends.
    """
    known = defaults.dropna(subset=["default_date"])
    months = known["months_to_resolution"].astype(float)
    by_year = months.groupby((known["default_date"] // 100).astype(int))
    quartiles = _quartiles(by_year)
    with plt.rc_context(THESIS_STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.9))
        left.hist(months.clip(upper=120), bins=np.arange(0, 121, 6), color=BLUE, edgecolor="white")
        left.set_xlabel("Months from default to resolution\n(last bar: 114 or more)")
        left.set_ylabel("Number of loans")
        left.grid(axis="x", visible=False)
        right.fill_between(
            quartiles.index, quartiles[0.25], quartiles[0.75], color=BLUE, alpha=0.2, linewidth=0
        )
        right.plot(quartiles.index, quartiles[0.5], color=BLUE, marker="o", markersize=3.5)
        if cutoff is not None:
            position = cutoff // 100 + (cutoff % 100) / 12 - 0.5
            right.axvline(position, color=INK, linestyle="--", linewidth=1.1)
            right.set_title(f"dashed: proposed cutoff {cutoff // 100}-{cutoff % 100:02d}")
        right.set_xlabel("Default year")
        right.set_ylabel("Months: median, middle 50%")
        right.xaxis.get_major_locator().set_params(integer=True, nbins=6)
    return fig


def plot_correlations(features: pd.DataFrame, lgd: pd.Series) -> Figure:
    """Spearman rank correlations between LGD and the numeric features."""
    table = features.assign(LGD=lgd)
    table = table[["LGD", *features.columns]]
    corr = table.loc[:, table.std() > 0].corr("spearman")
    diverging = LinearSegmentedColormap.from_list("blue_red", [BLUE, "#efefef", RED])
    names = [_readable(name) for name in corr.columns]
    with plt.rc_context(THESIS_STYLE | {"axes.grid": False}):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 5.4))
        image = ax.imshow(corr, cmap=diverging, vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        for (i, j), value in np.ndenumerate(corr.to_numpy()):
            if i != j:
                color = "white" if abs(value) > 0.6 else INK
                label = f"{value:.1f}".replace("-0.0", "0.0")
                ax.text(j, i, label, ha="center", va="center", fontsize=6, color=color)
        fig.colorbar(image, ax=ax, shrink=0.7, label="Spearman correlation")
    return fig


def plot_missingness(features: pd.DataFrame) -> Figure:
    """Share of loans without a value, for every feature that has gaps."""
    share = features.isna().mean().mul(100)
    share = share[share > 0].sort_values()
    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.28 * max(len(share), 1) + 0.9))
        bars = ax.barh([_readable(name) for name in share.index], share, color=BLUE, height=0.6)
        ax.bar_label(bars, labels=[f"{value:.2g}%" for value in share], padding=3, fontsize=8.5)
        ax.margins(x=0.12)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Loans with a missing value (%)")
    return fig


def _readable(column: str) -> str:
    """Column name as a short label: orig_upb becomes "Original balance"."""
    words = {
        "orig": "original",
        "upb": "balance",
        "pct": "%",
        "num": "number of",
        "hpi": "house price",
    }
    acronyms = {"ltv": "LTV", "cltv": "CLTV", "dti": "DTI", "mi": "MI", "lgd": "LGD"}
    text = " ".join(acronyms.get(w, words.get(w, w)) for w in column.lower().split("_"))
    return text[0].upper() + text[1:]


def plot_calibration(calibration: pd.DataFrame, *, n_train: int, p: int) -> Figure:
    """Mean realized LGD against mean forecast per forecast bin, one line per lambda.

    A calibrated model lies on the diagonal.
    """
    frame = calibration[calibration["p"] == p]
    colors = ordinal_colors(frame["lam"])
    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 4.2))
        ax.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1)
        for lam, group in frame.groupby("lam"):
            ax.plot(
                group["forecast"],
                group["realized"],
                color=colors[lam],
                marker="o",
                markersize=4,
                label=power_label(lam),
            )
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.set_xlabel(f"Mean forecast (clipped), $N = {n_train}$, $P = {p}$")
        ax.set_ylabel("Mean realized LGD")
        fig.legend(title=r"Ridge penalty $\lambda$", loc="outside right center")
    return fig


def plot_bucket_bias(metrics: pd.DataFrame, buckets: list[str], *, n_train: int, p: int) -> Figure:
    """Mean forecast error within groups of realized LGD, one line per lambda.

    Above zero the model overstates the loss. Falling lines mean that
    forecasts are pulled towards the average.
    """
    frame = metrics[metrics["p"] == p].sort_values("lam")
    colors = ordinal_colors(frame["lam"])
    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots()
        for _, row in frame.iterrows():
            values = [row[f"bias_{name}_mean"] for name in buckets]
            label = power_label(row["lam"])
            ax.plot(
                buckets, values, color=colors[row["lam"]], marker="o", markersize=4, label=label
            )
        ax.axhline(0.0, color=MUTED, linestyle=":", linewidth=1)
        ax.set_xlabel(f"Realized LGD, $N = {n_train}$, $P = {p}$")
        ax.set_ylabel("Mean forecast minus realized")
        fig.legend(title=r"Ridge penalty $\lambda$", loc="outside right center")
    return fig


def plot_against_benchmarks(
    curves: pd.DataFrame,
    benchmarks: pd.Series,
    metric: str,
    *,
    n_train: int,
    lambdas: list[float],
    label: str,
    ylim: tuple[float | None, float | None] = (None, None),
) -> Figure:
    """RFF-ridge across complexity, with every benchmark as a horizontal line.

    `curves` has columns p, lam and <metric>_mean; `benchmarks` maps a model
    name to its value of the same metric.
    """
    shades = ordinal_colors(lambdas)
    # Blue belongs to RFF-ridge; dash patterns separate the lines in print.
    others = [MUTED, *CATEGORICAL[1:]]
    dashes = ["--", "-.", (0, (1, 1)), (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (8, 3))]
    with plt.rc_context(THESIS_STYLE):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 4.0))
        for lam in lambdas:
            curve = curves[curves["lam"] == lam].sort_values("p")
            name = rf"RFF-ridge, $\lambda =$ {power_label(lam)}"
            ax.plot(curve["p"] / n_train, curve[f"{metric}_mean"], color=shades[lam], label=name)
        for (name, value), color, dash in zip(benchmarks.items(), others, dashes, strict=False):
            ax.axhline(value, color=color, linestyle=dash, linewidth=1.2, label=name)
        ax.axvline(1.0, color=MUTED, linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"Complexity $c = P/N$" + f"  ($N = {n_train}$)")
        ax.set_ylabel(label)
        fig.legend(loc="outside upper center", ncols=3)
    return fig
