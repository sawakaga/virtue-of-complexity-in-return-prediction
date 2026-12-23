# The Virtue of Complexity in Return Prediction — Python Reproduction

Reproduction of Kelly, Malamud, Zhou, *"The Virtue of Complexity in Return
Prediction"* (The Journal of Finance, 2023): out-of-sample US market timing
with Random Fourier Features + rolling ridge regression, swept across model
complexity c = P/T.

The implementation is verified against the authors' MATLAB code (held
outside this repo) at three levels: the constructed predictors match
`GYdata.mat` column-by-column, a float64 NumPy oracle transliterates the
MATLAB fit loop, and the fast torch solver is parity-tested against that
oracle.

## Method (matching the MATLAB reference)

1. **Data** — 14 constructed Goyal-Welch predictors (dfy, infl, svar, de,
   lty, tms, tbl, dfr, dp, dy, ltr, ep, bm, ntis) + the lagged market
   excess return (CRSP_SPvw − Rfree), all lagged one month.
2. **Standardization** — predictors divided by an expanding std (no
   demeaning); target divided by the RMS of the previous 12 monthly
   returns (strictly lagged — no look-ahead); first 36 months dropped.
   Usable sample: 1930-01 to 2024-12.
3. **Features** — `Z = [cos(γ·W·x); sin(γ·W·x)]`, `W ~ N(0, I)`, γ=2,
   drawn once at maxP=12000 and prefix-sliced over the paper's non-uniform
   P grid (dense near the interpolation threshold P = T).
4. **Fit** — rolling window T ∈ {12, 60, 120}: train on months
   [k, k+T), re-standardize features by the training window's std, ridge
   with effective penalty λ·T for λ ∈ 10^{−3..3}, predict month k+T.
5. **Evaluation** — per seed: R² = 1 − var(err)/var(y), timing strategy
   return = forecast × realized, monthly Sharpe, OLS alpha / IR vs the
   market; then mean + percentile bands across seeds.

## Usage

```bash
uv sync --extra dev

# Full run: all three windows, 10 seeds, auto device (CUDA > MPS > CPU)
uv run voc run kmz

# Custom: one window, more seeds, raw prediction dump
uv run voc run kmz --windows 120 --seeds 100 --save-predictions

# With an unpenalized intercept (KMZ fit without one)
uv run voc run kmz --intercept

# Smoke run (seconds)
uv run voc run kmz --windows 12 --seeds 2 --max-p 120
```

Each run gets its own folder, `artifacts/kmz/<date and time>/` (or
`--run-name`), holding `config.json` (settings and git commit),
`metrics_T<window>.parquet` (one row per subsample × P × λ, columns
`<metric>_mean` and percentile bands) and `forecasts_T<window>.parquet`
(forecasts averaged over seeds). Stored values are **monthly**; figures
and tables annualize. On a CPU, `--workers 4` fits four seeds at a time.

Figures and tables are drawn from stored runs, without refitting:

```bash
# Complexity curves, cumulative returns, comparison with KMZ's Table I
uv run voc figures kmz

# Buncic's critique: intercept vs none, linear benchmark, seed ensemble.
# Needs two runs that differ only in --intercept.
uv run voc figures kmz-intercept
```

They land in the run's `figures/` (PDF) and `tables/` (CSV and LaTeX); the
intercept comparison goes to `vs_no_intercept/` inside the intercept run.

Development: `make test`, `make lint`, `make bench` (cross-device solver
benchmark).

## Freddie Mac loan-level data (LGD)

`voc.freddie` loads the Freddie Mac Single-Family Loan-Level Dataset
(SFLLD) **sample** files, computes realized loss given default for loans
that ended in a credit event, and returns one row per defaulted loan.

**Getting the files.** Download needs a free Clarity Data Intelligence
login (Freddie Mac's [SFLLD page](https://freddiemac.com/research/datasets/sf-loanlevel-dataset)
→ Access Historical Data). The terms forbid redistribution, so the files
are never committed: `data/freddie-mac/` is gitignored.

**Where to put them.** Unzip each `sample_YYYY.zip` under
`data/freddie-mac/`; the loader searches recursively, so the unzipped
folders can stay as they are:

```
data/freddie-mac/
  sample_2006/sample_orig_2006.txt
  sample_2006/sample_perf_2006.txt   # older downloads: sample_svcg_2006.txt
  sample_2007/...
```

The Full Standard Dataset files (`historical_data_YYYYQn.txt` with
`historical_data_time_YYYYQn.txt`) are found the same way; each
performance file is read in chunks, keeping only loans that end in a
credit event, so memory scales with defaults rather than file size.

Both the current layout (User Guide Release 48: origination 31 fields,
performance 35) and the older one (32 and 32) are read; the layout is
detected from the field count, and an unknown count fails loudly.

**LGD definition.** Credit events are Zero Balance Codes 02 (third-party
sale), 03 (short sale / charge-off), 09 (REO disposition) and 15 (whole
loan sale). LGD = Actual Loss / Zero Balance Removal UPB. The disclosed
Actual Loss is used when present; otherwise it is recomputed from its
components with the layout's sign convention. Loans with a defect
settlement, or disposed too recently to have proceeds disclosed, are
dropped, as are the few with a default UPB under $1,000 (their LGD
explodes). LGD is otherwise left uncapped.

On the Release 48 samples (1999–2026 vintages) this gives 19,669
defaults with LGD, median 0.45, and the recomputed loss matches the
disclosed Actual Loss on every loan.

**Default date.** A loan defaults when three instalments are unpaid: three
months after its last paid instalment (DDLPI), or at resolution if that
comes first. Loan age, balance, rate and modification status are read at
that month. Nothing that happens during the workout is a feature.

```python
from voc.freddie import design_matrix, load_defaults

defaults = load_defaults(years=range(2005, 2010))  # one row per defaulted loan
features = design_matrix(defaults)                 # numeric features, gaps left as NaN
```

## LGD experiments

```bash
# State house prices (FHFA, downloaded) and unemployment. BLS refuses scripts, so save
# https://download.bls.gov/pub/time.series/la/la.data.3.AllStatesS in a browser first.
uv run voc data macro --unemployment-file ~/Downloads/la.data.3.AllStatesS
uv run voc data lgd              # raw files -> one cached table of defaults
uv run voc figures lgd-eda       # exploratory figures; prints a cutoff for --last-default

uv run voc run lgd --seeds 100 --workers 4                  # main result
uv run voc run lgd --seeds 100 --workers 4 --no-intercept   # KMZ's model, then:
uv run voc figures lgd-intercept
uv run voc run lgd-robustness --seeds 100 --workers 4       # out of time, logit target
uv run voc run lgd-benchmarks --seeds 100 --workers 4       # six standard models, then:
uv run voc figures lgd-benchmarks
```

Pass the same `--last-default` to all four runs. `voc data lgd --without-macro`
works without the macro files.

- **Design.** Random 5-fold cross-validation. For each fold, N loans
  (default 250 and 1000) are drawn from the other folds and c = P/N. Folds
  never change; a seed draws the training loans and the random features.
- **Target.** LGD clipped to [0, 1]. Forecasts are scored raw and clipped.
  R² compares with the training mean.
- **Bandwidth.** γ = `--bandwidth` / √(number of features). KMZ's γ = 2 is
  meant for 15 predictors; with standardized loan features it makes every
  loan look unrelated to every other, and the model can only predict the mean.
- **Current LTV** is original LTV × (balance at default / original balance) /
  house price growth since origination.
- **Benchmarks** are trained and scored on the same loans as RFF-ridge and
  tuned by 5-fold cross-validation inside the training loans. RFF-ridge
  enters the leaderboard at the largest P with λ tuned the same way.

## Thesis figures

`make figures` redraws everything from the latest finished run of each
experiment into `artifacts/report/`, as `fig_<section>_<topic>_<name>.pdf`
and `tab_<section>_<topic>_<name>.tex`, each with a JSON holding the config
and commit behind it. Runs that do not exist yet are listed and left out.
Section numbers are set in `voc/reports/thesis.py`.

## Final runs on a GPU

Same commands with `--seeds 1000 --device cuda --workers 1`. Each run folder
records its settings and commit (`config.json`) and its runtime and device
(`finished.json`).

## Engineering notes

- The solver takes a list of (training rows, test rows) splits
  (`voc/splits.py`). KMZ's rolling window is one generator of such splits;
  cross-validation folds are another. All training sets have equal size so
  they can be factorized in one batch.
- The optional intercept is unpenalized: target and features are centered by
  their training means and the target mean is added back to the forecast.
- The solver works entirely in T-space (dual/representer form): the
  within-window standardized Gram is block-additive over features, so the
  P grid is swept incrementally — each feature's matmul happens exactly
  once. One batched `eigh` per grid point serves all 7 λ values
  (`K + λT·I` shares eigenvectors). β is never materialized; ‖β‖² comes
  from the eigen-coefficients.
- fp64 on CPU/CUDA by default. MPS runs fp32 (no fp64 hardware) with
  `eigh` falling back to CPU (Metal lacks it).
- A slow float64 oracle (`voc/reference.py`) exists only for tests.

## Known deviations from the paper

| Deviation | Reason |
|---|---|
| RNG stream differs from MATLAB `rng(s); randn` | Not bit-reproducible from NumPy/torch; parity is established by injecting identical W in tests. Cross-seed averages are the comparable object. |
| `bm` differs after 2009-03, `ntis` slightly | Goyal-Welch restated values between data vintages (we use the 2024 vintage; GYdata.mat is ~2021). Pre-revision parity is exact. |
| Sample extends to 2024-12 | GYdata stops 2020-12; subsample metrics (1926–2020 etc.) remain comparable. |
| Default 10 seeds vs the paper's 1000 | Compute budget; `--seeds 1000` reproduces the protocol on a bigger machine. |

## Layout

```
src/voc/core/         shared engine: rff, P grid, solver, compute settings
src/voc/splits.py     train/test splits (rolling window, folds, out of time)
src/voc/experiments/  one module per experiment (kmz, lgd, robustness, benchmarks)
src/voc/plots/        figure functions and the thesis style
src/voc/reports/      figures and tables from a stored run
src/voc/              data, preprocess, metrics, run folders, cli
tests/                pytest suite incl. GYdata.mat parity fixtures
data/                 Goyal-Welch raw data (decimal-comma CSV) + Fama-French factors
data/freddie-mac/     SFLLD sample files (download yourself; gitignored)
scripts/bench.py      cross-device benchmark
archive/              earlier exploratory implementations
```
