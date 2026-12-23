"""Run independent seeds in parallel processes.

On a CPU the solver's many small eigendecompositions do not speed up with
more BLAS threads, but separate seeds do: four single-threaded processes
finish about three times as many seeds per minute as one process with four
threads. On a GPU keep one worker.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from typing import TypeVar

import torch

Result = TypeVar("Result")


def map_seeds(
    fit: Callable[[int], Result], seeds: Iterable[int], *, workers: int
) -> Iterator[Result]:
    """Yield fit(seed) in seed order. With workers > 1, `fit` must be picklable."""
    if workers <= 1:
        yield from map(fit, seeds)
        return
    threads = max(1, (os.cpu_count() or 1) // workers)
    with ProcessPoolExecutor(
        max_workers=workers,
        # fork is unsafe once torch has started its thread pool.
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_limit_threads,
        initargs=(threads,),
    ) as pool:
        yield from pool.map(fit, seeds)


def _limit_threads(threads: int) -> None:
    """Keep the workers together at one thread per core."""
    torch.set_num_threads(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)  # for libraries not loaded yet (scikit-learn)
