"""KMZ market timing: the Python equivalent of predictions_main.m.

Seeds are 1..n_seeds like MATLAB's iSim. Per (window, seed) the solver
produces the full prediction cube; metrics are computed per seed (the
paper's protocol: metrics first, averaging after, so nonlinear ratios
like Sharpe are means of per-seed values, not metrics of averaged
forecasts) and aggregated into mean + percentile bands.

Output is parquet, two files per training window: `metrics_T<window>` and
`forecasts_T<window>` (the forecast of every month and config, averaged over
seeds). The averaged forecast is enough for cumulative returns, because the
timing return is linear in the forecast. Raw per-seed predictions are written only on request, sharded per (window, seed) like MATLAB's
iSim*.mat. All metric columns are MONTHLY; annualization (sqrt(12) for
Sharpe, x12 for means) is applied at plotting/reporting time only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from voc.constants import GAMMA, LAMBDA_GRID, MAX_P, SUBSAMPLES, TRAINING_WINDOWS
from voc.core.compute import ComputeConfig
from voc.core.grids import plist
from voc.core.parallel import map_seeds
from voc.core.rff import draw_weights
from voc.core.solver import FitResult, fit_splits
from voc.metrics import aggregate_seed_metrics, seed_config_metrics
from voc.preprocess import PreparedData, prepare_dataset
from voc.splits import rolling_splits

_SUBSAMPLE_BOUNDS: dict[str, tuple[int, int] | None] = {
    "full": None,
    **{f"{first}-{last}": (first, last) for first, last in SUBSAMPLES},
}


@dataclass(frozen=True, slots=True)
class KMZConfig:
    """One KMZ run. The defaults are the paper's protocol, except for the seed count."""

    windows: tuple[int, ...] = tuple(TRAINING_WINDOWS)
    n_seeds: int = 10
    first_seed: int = 1
    max_p: int = MAX_P
    lambdas: tuple[float, ...] = tuple(LAMBDA_GRID)
    gamma: float = GAMMA
    intercept: bool = False  # KMZ fit without one
    save_predictions: bool = False
    compute: ComputeConfig = field(default_factory=ComputeConfig)

    @property
    def seeds(self) -> range:
        return range(self.first_seed, self.first_seed + self.n_seeds)


def run_kmz(config: KMZConfig, run_dir: Path) -> list[Path]:
    """Run every training window; returns the files written."""
    prep = _prepared_data()
    written = []
    for window in config.windows:
        grid = plist(window, max_p=config.max_p)
        per_seed: dict[str, list[dict[str, np.ndarray]]] = {name: [] for name in _SUBSAMPLE_BOUNDS}
        forecast_sum = 0.0

        fits = map_seeds(
            partial(_fit_seed, config, window), config.seeds, workers=config.compute.workers
        )
        progress = tqdm(fits, desc=f"T={window}", unit="seed", total=config.n_seeds)
        for seed, result in zip(config.seeds, progress, strict=True):
            forecast_sum = forecast_sum + result.yprd
            for name, bounds in _SUBSAMPLE_BOUNDS.items():
                metrics = seed_config_metrics(
                    result.yprd,
                    prep.y[window:],
                    prep.dates[window:],
                    bnrm=result.bnrm,
                    subsample=bounds,
                )
                per_seed[name].append(metrics)
            if config.save_predictions:
                path = run_dir / "predictions" / f"T{window}_seed{seed}.parquet"
                path.parent.mkdir(exist_ok=True)
                frame = _long_frame(prep, config, window, grid, yprd=result.yprd, bnrm=result.bnrm)
                frame.to_parquet(path, index=False)

        frames = {
            "metrics": _metrics_frame(per_seed, config, window=window, grid=grid),
            "forecasts": _long_frame(
                prep, config, window, grid, yprd_mean=forecast_sum / config.n_seeds
            ),
        }
        for name, frame in frames.items():
            path = run_dir / f"{name}_T{window}.parquet"
            frame.to_parquet(path, index=False)
            written.append(path)
    return written


@lru_cache(maxsize=1)
def _prepared_data() -> PreparedData:
    """Cached so that each worker process reads the data once."""
    return prepare_dataset()


def _fit_seed(config: KMZConfig, window: int, seed: int) -> FitResult:
    """Fit the whole (P, lambda) grid for one weight draw."""
    prep = _prepared_data()
    grid = plist(window, max_p=config.max_p)
    return fit_splits(
        prep.x,
        prep.y,
        rolling_splits(len(prep.y), window),
        p_grid=grid,
        lambdas=list(config.lambdas),
        weights=draw_weights(seed=seed, n_inputs=prep.x.shape[1], max_half=max(grid) // 2),
        gamma=config.gamma,
        intercept=config.intercept,
        **config.compute.solver_kwargs(),
    )


def _metrics_frame(
    per_seed: dict[str, list[dict[str, np.ndarray]]],
    config: KMZConfig,
    *,
    window: int,
    grid: list[int],
) -> pd.DataFrame:
    """Cross-seed summary of every subsample, one row per subsample x P x lambda."""
    frames = []
    for name, metrics in per_seed.items():
        frame = aggregate_seed_metrics(metrics, p_grid=grid, lambdas=list(config.lambdas))
        frame.insert(0, "subsample", name)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    combined.insert(0, "window", window)
    return combined


def _long_frame(
    prep: PreparedData, config: KMZConfig, window: int, grid: list[int], **cubes: np.ndarray
) -> pd.DataFrame:
    """[months, nP, nL] cubes as columns, one row per month x P x lambda."""
    n_months, n_p, n_l = len(prep.y) - window, len(grid), len(config.lambdas)
    return pd.DataFrame(
        {
            "date": np.repeat(prep.dates[window:], n_p * n_l),
            "p": np.tile(np.repeat(grid, n_l), n_months),
            "lam": np.tile(config.lambdas, n_months * n_p),
            "y_true": np.repeat(prep.y[window:], n_p * n_l),
            **{name: cube.ravel() for name, cube in cubes.items()},
        }
    )
