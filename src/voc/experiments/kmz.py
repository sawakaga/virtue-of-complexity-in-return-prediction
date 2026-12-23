"""KMZ market timing: the Python equivalent of predictions_main.m.

Seeds are 1..n_seeds like MATLAB's iSim. Per (window, seed) the solver
produces the full prediction cube; metrics are computed per seed (the
paper's protocol: metrics first, averaging after, so nonlinear ratios
like Sharpe are means of per-seed values, not metrics of averaged
forecasts) and aggregated into mean + percentile bands.

Output is parquet, one file per training window. Raw per-seed predictions
are written only on request, sharded per (window, seed) like MATLAB's
iSim*.mat. All metric columns are MONTHLY; annualization (sqrt(12) for
Sharpe, x12 for means) is applied at plotting/reporting time only.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from voc.constants import GAMMA, LAMBDA_GRID, MAX_P, SUBSAMPLES, TRAINING_WINDOWS
from voc.core.compute import ComputeConfig
from voc.core.grids import plist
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
    """Run every training window; returns the metrics files written."""
    prep = prepare_dataset()
    written = []
    for window in config.windows:
        grid = plist(window, max_p=config.max_p)
        per_seed: dict[str, list[dict[str, np.ndarray]]] = {name: [] for name in _SUBSAMPLE_BOUNDS}

        for seed, result in _fit_seeds(config, prep, window=window, grid=grid):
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
                frame = _long_predictions(result, prep, config, window=window, grid=grid)
                path = run_dir / "predictions" / f"T{window}_seed{seed}.parquet"
                path.parent.mkdir(exist_ok=True)
                frame.to_parquet(path, index=False)

        path = run_dir / f"metrics_T{window}.parquet"
        _metrics_frame(per_seed, config, window=window, grid=grid).to_parquet(path, index=False)
        written.append(path)
    return written


def _fit_seeds(
    config: KMZConfig, prep: PreparedData, *, window: int, grid: list[int]
) -> Iterator[tuple[int, FitResult]]:
    """Fit the whole (P, lambda) grid for one weight draw at a time."""
    splits = rolling_splits(len(prep.y), window)
    solver_kwargs = config.compute.solver_kwargs()
    for seed in tqdm(config.seeds, desc=f"T={window}", unit="seed"):
        weights = draw_weights(seed=seed, n_inputs=prep.x.shape[1], max_half=max(grid) // 2)
        yield (
            seed,
            fit_splits(
                prep.x,
                prep.y,
                splits,
                p_grid=grid,
                lambdas=list(config.lambdas),
                weights=weights,
                gamma=config.gamma,
                intercept=config.intercept,
                **solver_kwargs,
            ),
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


def _long_predictions(
    result: FitResult,
    prep: PreparedData,
    config: KMZConfig,
    *,
    window: int,
    grid: list[int],
) -> pd.DataFrame:
    """One row per month x P x lambda."""
    n_months, n_p, n_l = result.yprd.shape
    return pd.DataFrame(
        {
            "date": np.repeat(prep.dates[window:], n_p * n_l),
            "p": np.tile(np.repeat(grid, n_l), n_months),
            "lam": np.tile(config.lambdas, n_months * n_p),
            "yprd": result.yprd.ravel(),
            "bnrm": result.bnrm.ravel(),
            "y_true": np.repeat(prep.y[window:], n_p * n_l),
        }
    )
