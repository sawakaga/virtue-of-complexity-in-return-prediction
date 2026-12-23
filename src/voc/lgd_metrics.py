"""How LGD forecasts are scored.

Every number is computed for one seed over all test loans at once, per
(P, lambda) configuration. Forecasts are scored twice: as the model gives
them ("raw") and clipped to [0, 1], since an LGD outside that range is not a
usable forecast. The realized LGD is always the clipped one.
"""

from __future__ import annotations

import numpy as np

# Realized LGD groups for the error breakdown; the two ends hold the loans
# with no loss and with a total loss.
BUCKETS = {
    "0": (-np.inf, 0.0),
    "0-0.25": (0.0, 0.25),
    "0.25-0.5": (0.25, 0.5),
    "0.5-0.75": (0.5, 0.75),
    "0.75-1": (0.75, np.nextafter(1.0, 0.0)),
    "1": (np.nextafter(1.0, 0.0), np.inf),
}

CALIBRATION_BINS = 10


def lgd_metrics(
    forecast: np.ndarray, realized: np.ndarray, benchmark: np.ndarray
) -> dict[str, np.ndarray]:
    """Metrics of a [loans, nP, nL] forecast cube, one [nP, nL] array each.

    benchmark: the training-sample mean LGD behind each loan's forecast.
        R2 compares squared errors with it, so predicting that mean gives 0.
    bias: mean forecast minus mean realized LGD.
    out_of_bounds: share of raw forecasts below 0 or above 1.
    bias_<bucket>: the same bias within a group of realized LGD.
    """
    y = realized[:, None, None]
    benchmark_mse = np.mean((realized - benchmark) ** 2)
    clipped = np.clip(forecast, 0.0, 1.0)

    out = {}
    for suffix, values in (("", forecast), ("_clipped", clipped)):
        error = values - y
        mse = np.mean(error**2, axis=0)
        out[f"mse{suffix}"] = mse
        out[f"mae{suffix}"] = np.mean(np.abs(error), axis=0)
        out[f"r2{suffix}"] = 1.0 - mse / benchmark_mse
        out[f"bias{suffix}"] = np.mean(error, axis=0)
    out["out_of_bounds"] = np.mean((forecast < 0.0) | (forecast > 1.0), axis=0)

    for name, (low, high) in BUCKETS.items():
        inside = (realized > low) & (realized <= high)
        error = clipped[inside] - y[inside]
        empty = np.full(forecast.shape[1:], np.nan)
        out[f"bias_{name}"] = error.mean(axis=0) if inside.any() else empty
    return out


def calibration_sums(forecast: np.ndarray, realized: np.ndarray) -> np.ndarray:
    """Per forecast bin: number of loans, sum of forecasts, sum of realized LGDs.

    Shape [3, bins, nP, nL]. Bins split [0, 1] evenly by the clipped
    forecast. Sums add up across seeds, means would not.
    """
    n_loans, n_p, n_l = forecast.shape
    clipped = np.clip(forecast, 0.0, 1.0).reshape(n_loans, -1)
    n_configs = clipped.shape[1]
    bins = np.minimum((clipped * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    cell = (bins * n_configs + np.arange(n_configs)).ravel()

    def add_up(weights: np.ndarray | None) -> np.ndarray:
        total = np.bincount(cell, weights, minlength=CALIBRATION_BINS * n_configs)
        return total.reshape(CALIBRATION_BINS, n_p, n_l)

    repeated = np.repeat(realized, n_configs)
    return np.stack([add_up(None).astype(float), add_up(clipped.ravel()), add_up(repeated)])
