"""How to run the solver (device, precision, batch sizes), shared by all experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from voc.device import default_dtype, resolve_device

_DTYPES = {"float64": torch.float64, "float32": torch.float32}


@dataclass(frozen=True, slots=True)
class ComputeConfig:
    """Settings that change speed and memory, not the model being estimated."""

    device: str = "auto"  # auto | cpu | mps | cuda
    dtype: str = "auto"  # auto | float64 | float32
    chunk_splits: int = 128
    chunk_half_features: int = 1024
    workers: int = 1  # seeds fitted at the same time, each in its own process

    def solver_kwargs(self) -> dict:
        """Resolved keyword arguments for `fit_splits`."""
        device = resolve_device(self.device)
        dtype = default_dtype(device) if self.dtype == "auto" else _DTYPES[self.dtype]
        return {
            "device": device,
            "dtype": dtype,
            "chunk_splits": self.chunk_splits,
            "chunk_half_features": self.chunk_half_features,
        }
