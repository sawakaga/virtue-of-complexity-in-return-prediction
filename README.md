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
src/voc/splits.py     train/test splits (rolling window)
src/voc/experiments/  one module per experiment (kmz)
src/voc/plots/        figure functions and the thesis style
src/voc/reports/      figures and tables from a stored run
src/voc/              data, preprocess, metrics, run folders, cli
tests/                pytest suite incl. GYdata.mat parity fixtures
data/                 Goyal-Welch raw data (decimal-comma CSV) + Fama-French factors
scripts/bench.py      cross-device benchmark
archive/              earlier exploratory implementations
```
