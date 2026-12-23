"""The KMZ engine on Freddie Mac LGD.

Main design: random 5-fold cross-validation. For each fold, N loans are drawn
from the other folds, the RFF-ridge model is fitted on them, and complexity is
c = P / N. Every loan is predicted exactly once per seed. A seed draws both
the random features and the N training loans; the folds never change.

What differs from KMZ, and why:
- An unpenalized intercept is on: mean LGD is far from zero.
- Features are centered and scaled on the training loans only.
- gamma = bandwidth / sqrt(number of features). The kernel behind the random
  features is exp(-gamma^2 ||x - x'||^2 / 2), and for two unrelated loans
  ||x - x'||^2 is about twice the number of features. KMZ's gamma = 2 would
  make every loan look unrelated to every other one (kernel near 0), so the
  model could only predict the mean.

Robustness runs change one setting: `out_of_time` replaces the folds by one
date split, `logit_eps` fits the logit of LGD instead of LGD.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from voc.constants import LAMBDA_GRID, MAX_P
from voc.core.compute import ComputeConfig
from voc.core.grids import plist
from voc.core.parallel import map_seeds
from voc.core.rff import draw_weights
from voc.core.solver import fit_splits
from voc.freddie import design_matrix
from voc.lgd_data import read_defaults
from voc.lgd_metrics import CALIBRATION_BINS, calibration_sums, lgd_metrics
from voc.metrics import aggregate_seed_metrics
from voc.splits import Splits, kfold_splits, out_of_time_split

N_FOLDS = 5
FOLD_SEED = 123


@dataclass(frozen=True, slots=True)
class LGDConfig:
    """One LGD run."""

    train_sizes: tuple[int, ...] = (250, 1000)
    n_seeds: int = 10
    first_seed: int = 1
    max_p: int = MAX_P
    lambdas: tuple[float, ...] = tuple(LAMBDA_GRID)
    bandwidth: float = 1.0
    intercept: bool = True
    last_default: int | None = None  # yyyymm; later defaults are left out
    out_of_time: int | None = None  # yyyymm; replaces cross-validation
    logit_eps: float | None = None  # fit logit(LGD clipped to [eps, 1 - eps])
    data_dir: str | None = None
    compute: ComputeConfig = field(default_factory=ComputeConfig)

    @property
    def seeds(self) -> range:
        return range(self.first_seed, self.first_seed + self.n_seeds)


@dataclass(frozen=True, slots=True)
class LGDSample:
    """The loans of one run, as arrays with one row per loan."""

    x: np.ndarray  # [n, d] features, NaN where unknown
    y: np.ndarray  # [n] LGD clipped to [0, 1]
    default_date: np.ndarray  # yyyymm
    resolution_date: np.ndarray  # yyyymm


def load_sample(config: LGDConfig) -> LGDSample:
    """The cached defaults, cut at `last_default`, as model arrays."""
    return _load_sample(config.data_dir, config.last_default)


@lru_cache(maxsize=1)
def _load_sample(data_dir: str | None, last_default: int | None) -> LGDSample:
    """Cached so that each worker process reads the data once."""
    defaults = read_defaults(data_dir).dropna(subset=["default_date"])
    if last_default is not None:
        defaults = defaults[defaults["default_date"] <= last_default]
    features = design_matrix(defaults)
    features = features.loc[:, features.std() > 0]
    return LGDSample(
        x=features.to_numpy(),
        y=defaults["lgd"].clip(0.0, 1.0).to_numpy(dtype=np.float64),
        default_date=defaults["default_date"].to_numpy(dtype=np.int64),
        resolution_date=defaults["resolution_date"].to_numpy(dtype=np.int64),
    )


def make_splits(config: LGDConfig, sample: LGDSample, *, n_train: int, seed: int) -> Splits:
    """Training and test loans of one seed. Benchmarks call this too."""
    if config.out_of_time is not None:
        return out_of_time_split(
            sample.resolution_date,
            sample.default_date,
            cutoff=config.out_of_time,
            n_train=n_train,
            seed=seed,
        )
    return kfold_splits(
        len(sample.y), n_folds=N_FOLDS, n_train=n_train, fold_seed=FOLD_SEED, seed=seed
    )


def standardize(x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill gaps with the training median, then center and scale by the training loans.

    A feature that is constant among the training loans says nothing there
    and is set to zero everywhere.
    """
    known = np.isfinite(x_train).any(axis=0)
    median = np.zeros(x_train.shape[1])
    median[known] = np.nanmedian(x_train[:, known], axis=0)
    x_train = np.where(np.isfinite(x_train), x_train, median)
    x_test = np.where(np.isfinite(x_test), x_test, median)

    mean, std = x_train.mean(axis=0), x_train.std(axis=0, ddof=1)
    varies = std > 1e-12 * np.maximum(np.abs(mean), 1.0)
    scale = np.divide(1.0, std, out=np.zeros_like(std), where=varies)
    return (x_train - mean) * scale, (x_test - mean) * scale


def split_data(
    sample: LGDSample, splits: Splits
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(standardized x_train, y_train, standardized x_test) of every split."""
    for train, test in zip(splits.train, splits.test, strict=True):
        x_train, x_test = standardize(sample.x[train], sample.x[test])
        yield x_train, sample.y[train], x_test


def logit(y: np.ndarray, eps: float) -> np.ndarray:
    """Log-odds of y after moving it into [eps, 1 - eps]."""
    y = np.clip(y, eps, 1.0 - eps)
    return np.log(y / (1.0 - y))


def inverse_logit(z: np.ndarray) -> np.ndarray:
    # Written with tanh so that large |z| cannot overflow.
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def run_lgd(config: LGDConfig, run_dir: Path) -> list[Path]:
    """Run every training size; returns the files written."""
    written = []
    for n_train in config.train_sizes:
        grid = plist(n_train, max_p=config.max_p)
        fits = map_seeds(
            partial(_score_seed, config, n_train), config.seeds, workers=config.compute.workers
        )
        per_seed, calibration = [], 0.0
        for metrics, sums in tqdm(fits, desc=f"N={n_train}", unit="seed", total=config.n_seeds):
            per_seed.append(metrics)
            calibration = calibration + sums

        frames = {
            "metrics": aggregate_seed_metrics(per_seed, p_grid=grid, lambdas=list(config.lambdas)),
            "calibration": _calibration_frame(calibration, grid, config.lambdas),
        }
        for name, frame in frames.items():
            frame.insert(0, "n_train", n_train)
            path = run_dir / f"{name}_N{n_train}.parquet"
            frame.to_parquet(path, index=False)
            written.append(path)
    return written


def _score_seed(
    config: LGDConfig, n_train: int, seed: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fit all splits for one seed; return its metrics and calibration sums."""
    sample = load_sample(config)
    splits = make_splits(config, sample, n_train=n_train, seed=seed)
    grid = plist(n_train, max_p=config.max_p)
    n_features = sample.x.shape[1]
    weights = draw_weights(seed=seed, n_inputs=n_features, max_half=max(grid) // 2)

    forecasts, norms = [], []
    for x_train, y_train, x_test in split_data(sample, splits):
        if config.logit_eps is not None:
            y_train = logit(y_train, config.logit_eps)
        n_test = len(x_test)
        fit = fit_splits(
            np.concatenate([x_train, x_test]),
            np.concatenate([y_train, np.zeros(n_test)]),  # test targets are never read
            Splits(train=np.arange(n_train)[None, :], test=(n_train + np.arange(n_test),)),
            p_grid=grid,
            lambdas=list(config.lambdas),
            weights=weights,
            gamma=config.bandwidth / math.sqrt(n_features),
            intercept=config.intercept,
            **config.compute.solver_kwargs(),
        )
        forecasts.append(fit.yprd)
        norms.append(fit.bnrm)

    forecast = np.concatenate(forecasts)
    if config.logit_eps is not None:
        forecast = inverse_logit(forecast)
    realized = sample.y[splits.test_rows]
    benchmark = sample.y[splits.train].mean(axis=1)[splits.test_split]
    metrics = lgd_metrics(forecast, realized, benchmark)
    metrics["bnrm"] = np.concatenate(norms).mean(axis=0)
    return metrics, calibration_sums(forecast, realized)


def _calibration_frame(
    sums: np.ndarray, grid: list[int], lambdas: tuple[float, ...]
) -> pd.DataFrame:
    """Mean forecast and mean realized LGD per forecast bin, for every P x lambda."""
    keys = pd.MultiIndex.from_product(
        [range(CALIBRATION_BINS), grid, lambdas], names=["bin", "p", "lam"]
    )
    count, forecast, realized = (part.ravel() for part in sums)
    frame = pd.DataFrame({"count": count}, index=keys)
    with np.errstate(invalid="ignore"):
        frame["forecast"], frame["realized"] = forecast / count, realized / count
    return frame[frame["count"] > 0].reset_index()
