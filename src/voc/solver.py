"""Rolling-window front end to the shared solver (voc.core.solver)."""

from __future__ import annotations

import numpy as np
import torch

from voc.core.solver import FitResult, fit_splits
from voc.splits import rolling_splits

__all__ = ["FitResult", "fit_one_seed"]


def fit_one_seed(
    x: np.ndarray,
    y: np.ndarray,
    *,
    window: int,
    p_grid: list[int],
    lambdas: list[float],
    weights: np.ndarray,
    gamma: float,
    intercept: bool = False,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
    chunk_windows: int = 128,
    chunk_half_features: int = 1024,
) -> FitResult:
    """Rolling ridge over all grid points and lambdas for one weight draw.

    Window k trains on rows [k, k+window) and predicts y[k+window] from
    z[k+window], so output row k belongs to target index window + k.
    """
    return fit_splits(
        x,
        y,
        rolling_splits(len(y), window),
        p_grid=p_grid,
        lambdas=lambdas,
        weights=weights,
        gamma=gamma,
        intercept=intercept,
        device=device,
        dtype=dtype,
        chunk_splits=chunk_windows,
        chunk_half_features=chunk_half_features,
    )
