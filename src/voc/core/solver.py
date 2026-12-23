"""Fast RFF-ridge fit core (torch, device-agnostic).

Works on arbitrary train/test splits (voc.splits): KMZ's rolling window and
cross-validation folds go through the same code. Mathematically identical to
reference.py (proven by the parity tests); engineered around three
observations, with N the training size:

1.  The within-split standardized Gram K = Z diag(1/S^2) Z' is a SUM of
    per-feature outer products, so when the grid moves from P1 to P2 only
    the new features' contribution needs computing. Summed over the whole
    grid the matmul cost drops from N^2*sum(P) to N^2*max(P) per split:
    each feature enters exactly once (~12x fewer flops for N=120).

2.  K + lam*N*I shares eigenvectors for every lam; only the eigenvalues
    shift. One batched eigh per (split-chunk, grid point) followed by a
    diagonal rescale per lambda replaces seven factorizations. eigh is the
    right factorization here: symmetric PSD input, cheaper than SVD, and
    it does not fail outright when an eigenvalue underflows near the
    interpolation threshold P ~ N (Cholesky would).

3.  Everything stays in N-space via the dual/representer form: beta = Z'a
    never needs materializing. Predictions need only
    K_tst = Ztst diag(1/S^2) Ztrn' and the squared norm comes free from the
    eigen-coefficients:
        ||beta||^2 = a'Ka = sum_i d_i * (u_i'y / (d_i + lam*N))^2.

Unpenalized intercept: minimizing over the intercept first gives
b0 = mean(y) - mean(z)'beta, so centering y and every feature by their
TRAINING means and adding mean(y) back to the forecast is exactly ridge with
an unpenalized constant. It is off by default because KMZ fit without one.

Outputs accumulate on-device and transfer once per call: per-element
.item() reads would force a host-device sync each time on CUDA/MPS.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from voc.core.rff import project
from voc.splits import Splits


@dataclass(slots=True)
class FitResult:
    """Out-of-sample predictions and squared beta norms for one weight draw.

    yprd rows follow `splits.test_rows`; bnrm has one row per split. For the
    rolling window (one test row per split) the two line up row by row.
    """

    yprd: np.ndarray  # [sum of test sizes, nP, nL]
    bnrm: np.ndarray  # [S, nP, nL], intercept excluded


def fit_splits(
    x: np.ndarray,
    y: np.ndarray,
    splits: Splits,
    *,
    p_grid: list[int],
    lambdas: list[float],
    weights: np.ndarray,
    gamma: float,
    intercept: bool = False,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
    chunk_splits: int = 128,
    chunk_half_features: int = 1024,
) -> FitResult:
    """RFF-ridge on every split, for all grid points and lambdas, one weight draw.

    chunk_splits bounds the [C, N, N] Gram batch; chunk_half_features bounds
    the materialized feature block [C, N, 2*B].
    """
    halves = [p // 2 for p in p_grid]
    if halves != sorted(halves):
        raise ValueError("p_grid must be non-decreasing for incremental updates")

    device = device or torch.device("cpu")
    max_half = halves[-1]
    # The projection is the only O(rows*d*H) op; everything downstream uses
    # cos/sin of column slices of g.
    g = torch.as_tensor(project(x, weights[:max_half], gamma=gamma), dtype=dtype, device=device)
    y_t = torch.as_tensor(np.asarray(y, dtype=np.float64), dtype=dtype, device=device)

    n_train = splits.train_size
    # Effective ridge penalty lam * N (MATLAB lamlist*trnwin semantics).
    lam_t = torch.as_tensor(lambdas, dtype=dtype, device=device) * n_train

    n_p, n_l = len(p_grid), len(lambdas)
    test_ends = np.cumsum([len(rows) for rows in splits.test])
    yprd = torch.empty((int(test_ends[-1]), n_p, n_l), dtype=dtype, device=device)
    bnrm = torch.empty((len(splits), n_p, n_l), dtype=dtype, device=device)

    for c0 in range(0, len(splits), chunk_splits):
        c1 = min(c0 + chunk_splits, len(splits))
        out = slice(int(test_ends[c0 - 1]) if c0 else 0, int(test_ends[c1 - 1]))
        train = torch.as_tensor(splits.train[c0:c1], device=device)  # [C, N]
        test, is_real = _pad_test_rows(splits.test[c0:c1], device=device)  # [C, M]

        y_train = y_t[train]
        y_mean = y_train.mean(dim=1) if intercept else y_t.new_zeros(c1 - c0)
        y_train = y_train - y_mean.unsqueeze(1)

        k_train = y_t.new_zeros((c1 - c0, n_train, n_train))
        k_test = y_t.new_zeros((c1 - c0, test.shape[1], n_train))

        prev_half = 0
        for pi, half in enumerate(halves):
            # Accumulate only the NEW features' contribution (block-additive
            # because the per-split std weights features independently).
            for b0 in range(prev_half, half, chunk_half_features):
                b1 = min(b0 + chunk_half_features, half)
                _accumulate_block(g[:, b0:b1], train, test, k_train, k_test, intercept=intercept)
            prev_half = half

            evals, u = _eigh_anywhere(k_train)
            # u'y once; every lambda is then a diagonal rescale.
            uty = (u.transpose(1, 2) @ y_train.unsqueeze(-1)).squeeze(-1)  # [C, N]
            coef = uty.unsqueeze(-1) / (evals.unsqueeze(-1) + lam_t.view(1, 1, n_l))
            dual = u @ coef  # [C, N, L] solutions for all lambdas
            forecast = k_test @ dual + y_mean.view(-1, 1, 1)  # [C, M, L]
            yprd[out, pi, :] = forecast[is_real]
            bnrm[c0:c1, pi, :] = (evals.unsqueeze(-1) * coef * coef).sum(dim=1)

    return FitResult(yprd=yprd.cpu().numpy(), bnrm=bnrm.cpu().numpy())


def _pad_test_rows(
    test: tuple[np.ndarray, ...], *, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack test index arrays into [C, M], with a mask marking the real entries.

    Folds can differ in size by a row; short ones are padded with row 0 and
    the padded forecasts are dropped through the mask.
    """
    sizes = np.array([len(rows) for rows in test])
    is_real = np.arange(sizes.max()) < sizes[:, None]
    padded = np.zeros(is_real.shape, dtype=np.int64)
    padded[is_real] = np.concatenate(test)
    return torch.as_tensor(padded, device=device), torch.as_tensor(is_real, device=device)


def _eigh_anywhere(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched eigh with two fallbacks: device support and LAPACK driver.

    MPS raises NotImplementedError for linalg.eigh (as of torch 2.x); the
    Gram chunks are small ([C, T, T], T <= 120), so a CPU round-trip on
    unified memory is cheap relative to the GEMM work that stays on the
    GPU. EAFP keeps this future-proof: when the backend gains eigh, the
    fallback stops being exercised without a code change.

    Separately, torch's syevd (divide-and-conquer) can fail to converge
    (LAPACK error 151) on high-P Grams whose spectrum has thousands of
    near-identical eigenvalues — observed intermittently in real T=120
    runs. Escalate to scipy's QR-iteration driver ("ev"): slower but
    convergence-robust, applied per batch element only when needed.
    """
    try:
        return torch.linalg.eigh(matrix)
    except NotImplementedError:
        evals, vecs = _eigh_cpu(matrix.cpu())
        return evals.to(matrix.device), vecs.to(matrix.device)
    except torch._C._LinAlgError:
        return _eigh_qr_iteration(matrix)


def _eigh_cpu(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        return torch.linalg.eigh(matrix)
    except torch._C._LinAlgError:
        return _eigh_qr_iteration(matrix)


def _eigh_qr_iteration(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-element scipy eigh with the syev (QR iteration) driver."""
    import scipy.linalg

    host = matrix.detach().cpu().numpy()
    evals = np.empty(host.shape[:-1], dtype=host.dtype)
    vecs = np.empty_like(host)
    for i in range(host.shape[0]):
        evals[i], vecs[i] = scipy.linalg.eigh(host[i], driver="ev")
    return (
        torch.as_tensor(evals, dtype=matrix.dtype, device=matrix.device),
        torch.as_tensor(vecs, dtype=matrix.dtype, device=matrix.device),
    )


def _accumulate_block(
    g_cols: torch.Tensor,
    train: torch.Tensor,
    test: torch.Tensor,
    k_train: torch.Tensor,
    k_test: torch.Tensor,
    *,
    intercept: bool,
) -> None:
    """Add one cos/sin feature block to the train and test Gram accumulators.

    For each split, scale the block's train and test rows by the TRAIN rows'
    ddof=1 std (per feature), and with an intercept also center both by the
    train mean. Then add Ztrn Ztrn' to k_train and Ztst Ztrn' to k_test.
    """
    z_block = torch.cat([torch.cos(g_cols), torch.sin(g_cols)], dim=1)  # [rows, 2B]
    z_train = z_block[train]  # [C, N, 2B]
    z_test = z_block[test]  # [C, M, 2B]

    mean = z_train.mean(dim=1, keepdim=True)
    centered = z_train - mean
    std = (centered.square().sum(dim=1, keepdim=True) / (train.shape[1] - 1)).sqrt()
    if intercept:
        z_train, z_test = centered, z_test - mean
    z_train = z_train / std
    z_test = z_test / std

    k_train += z_train @ z_train.transpose(1, 2)
    k_test += z_test @ z_train.transpose(1, 2)
